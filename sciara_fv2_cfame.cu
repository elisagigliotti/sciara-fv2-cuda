// ============================================================================
// sciara_fv2_cfame.cu
//
// "CfAMe" (Conflict-free, Memory-Equivalent) CUDA implementation of the
// Sciara-fv2 lava-flow simulation model. See reference [1] of the project text
// (D'Ambrosio et al., "Efficient Execution of Flow-Based Low-Order Stencil
// Algorithms on GPUs").
//
// Compared to the Global version (sciara_fv2_global.cu) the two kernels that
// work on the flows between neighbouring cells, outflows_kernel and
// massBalance_kernel, are FUSED into a single kernel,
// cfame_outflows_massBalance_kernel, in which the 8 flows of every cell live in
// SHARED memory instead of in the global array Sf. This removes all the
// global-memory traffic on Sf (written by one kernel and read back by the other
// in the Global version) and one kernel launch per simulation step.
// The explanation of the algorithm is in the comments of that kernel.
//
// The other kernels (emit_lava, temperatureDrop, boundaryConditions, reduction)
// are identical to the Global version. For the explanation of the model, of the
// neighbour labels and of how a 2D grid is stored in a 1D array, read the header
// of sciara_fv2_global.cu.
//
// Recap of the neighbour labels (k = 0 is the cell itself; the flow towards the
// neighbour with label k is stored in layer k - 1):
//
//     cell labels            relative (row,col)          flow layers
//        | 5 | 1 | 8 |       | -1,-1 | -1,0 | -1,1 |      | 4 | 0 | 7 |
//        | 2 | 0 | 3 |       |  0,-1 |  0,0 |  0,1 |      | 1 | - | 2 |
//        | 6 | 4 | 7 |       |  1,-1 |  1,0 |  1,1 |      | 5 | 3 | 6 |
//
// The simulation step is now:
//   1. emit_lava_kernel                         lava is poured into the vents
//   2. cfame_outflows_massBalance_kernel        outflows + mass balance (fused)
//   3. temperatureDrop_kernel                   cooling and solidification
//   4. boundaryConditions_kernel                the border cells are emptied
//   5. reduceSum_kernel                         (every REDUCE_INTERVAL steps)
// ============================================================================

#include "Sciara.h"
#include "io.h"
#include "util.hpp"
#include <stdint.h>
#include <stdio.h>

// ----------------------------------------------------------------------------
// Positions of the command-line arguments in argv[]
// ----------------------------------------------------------------------------
#define INPUT_PATH_ID          1  // input .cfg file (parameters + paths of the maps)
#define OUTPUT_PATH_ID         2  // prefix of the output files
#define MAX_STEPS_ID           3  // maximum number of steps (see the loop in main)
#define REDUCE_INTERVL_ID      4  // the reduction is done every this many steps
#define THICKNESS_THRESHOLD_ID 5  // stop when the total lava drops below this
#define BLOCK_SIZE_D0_ID       6  // CUDA block size along x (columns)
#define BLOCK_SIZE_D1_ID       7  // CUDA block size along y (rows)

// ----------------------------------------------------------------------------
// Configuration of the reduction (see reduceSum_kernel)
// ----------------------------------------------------------------------------
#define REDUCE_BLOCK_SIZE 256  // threads per block: must be a power of two
#define REDUCE_NUM_BLOCKS 128  // number of blocks (= number of partial sums)

// ----------------------------------------------------------------------------
// Small helper: abort with a readable message if a CUDA call fails.
// ----------------------------------------------------------------------------
static void checkCuda(cudaError_t err, const char *what)
{
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}

// ============================================================================
// HOST FUNCTION (runs on the CPU)
// ============================================================================

// Fills the array 'host_device_emissions' (which lives in unified memory, so
// the GPU can read it) with, for every vent, its position (x = column,
// y = row) and the lava thickness h_vent that it emits at the current
// simulation time. The thickness is computed on the CPU because it depends on
// the emission-rate table, which is stored in CPU-only C++ containers.
void set_host_device_emission(host_device_localized_emission *host_device_emissions, Sciara *sciara)
{
  for (size_t k = 0; k < sciara->simulation->vent.size(); k++) {
    host_device_emissions[k].x = sciara->simulation->vent[k].x();
    host_device_emissions[k].y = sciara->simulation->vent[k].y();
    host_device_emissions[k].h_vent = sciara->simulation->vent[k].thickness(
        sciara->simulation->elapsed_time,
        sciara->parameters->Pclock,
        sciara->simulation->emission_time,
        sciara->parameters->Pac);
  }
}

// ============================================================================
// KERNEL 1 - emit_lava_kernel
// ============================================================================
// Pours the lava emitted during this clock tick into the vent cells.
// Launched with ONE block of 64 threads (the 2006 dataset has 2 vents).
//
//   Sh, ST     : lava thickness / temperature arrays (read and written)
//   emissions  : position and emitted thickness of every vent
//   num_vents  : number of vents
//   PTvent     : temperature of the lava at the vent (K)
//   cols       : number of columns of the grid (to linearise 2D indices)
__global__
void emit_lava_kernel(
    double *Sh,
    double *ST,
    host_device_localized_emission *emissions,
    int num_vents,
    double PTvent, int cols)
{
  // Grid-stride loop: with up to 64 vents each thread handles at most one; with
  // more vents the threads take several each.
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < num_vents; k += blockDim.x * gridDim.x)
  {
    // Position of vent k: i = row, j = column.
    int i = emissions[k].y;
    int j = emissions[k].x;

    // Position of that cell inside the 1D (row-major) array.
    int idx = i * cols + j;

    // Add the emitted lava on top of what is already there and set the
    // temperature of the cell to the vent temperature.
    // No race conditions: two vents are never on the same cell.
    Sh[idx] = Sh[idx] + emissions[k].h_vent;
    ST[idx] = PTvent;
  }
}

// ============================================================================
// DEVICE FUNCTION - computeOutflows
// ============================================================================
// Computes the 8 outflows of the cell (i, j): this is the body of
// outflows_kernel of the Global version (see sciara_fv2_global.cu for the
// detailed explanation of the "minimisation of the differences" algorithm), but
// the 8 results are RETURNED in the array flows[0..7] (layer k-1 = flow towards
// the neighbour with label k) instead of being written to the global array Sf.
//
// The caller must have set flows[] to 0 before calling: a cell with no lava
// returns immediately and leaves all its flows at 0.
//
//   Sh, Sz, ST     : lava thickness, ground altitude, lava temperature
//                    (read from global memory)
//   Xi, Xj         : relative coordinates of the neighbours, by cell label
//   a, b, c, d, Pc : constants of the model
__device__ __forceinline__
void computeOutflows(
    int i, int j, int rows, int cols,
    const double *Sh, const double *Sz, const double *ST,
    const int *Xi, const int *Xj,
    double a, double b, double c, double d, double Pc,
    double *flows)
{
  // A cell with no lava has nothing to send.
  double h0 = Sh[i * cols + j];       // lava thickness of the central cell
  if (h0 <= 0.0)
    return;

  double sz0 = Sz[i * cols + j];      // ground altitude of the central cell
  double T   = ST[i * cols + j];      // lava temperature of the central cell

  // Temperature-dependent relaxation rate and critical height of the lava.
  double rr = pow(10.0, a + b * T);
  double hc = pow(10.0, c + d * T);
  double w  = Pc;                     // cell side, used to compute the slope

  // H[k]         : "level" (altitude + thickness) of the cell with label k;
  // eliminated[k]: 1 if the cell k is excluded from receiving lava.
  double H[MOORE_NEIGHBORS];
  unsigned char eliminated[MOORE_NEIGHBORS];

  H[0] = sz0;                         // the centre always takes part
  eliminated[0] = 0;

  double central_level = sz0 + h0;    // total level of the central cell

  // ---- Step A: decide which neighbours can receive lava --------------------
  for (int k = 1; k < MOORE_NEIGHBORS; k++)
  {
    int ni = i + Xi[k];
    int nj = j + Xj[k];

    // A neighbour outside the grid cannot receive lava.
    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
    {
      eliminated[k] = 1;
      continue;
    }

    double sz = Sz[ni * cols + nj];   // altitude of the neighbour
    double hk = Sh[ni * cols + nj];   // lava thickness of the neighbour

    // Diagonal neighbours (k >= 5) are sqrt(2) farther: the height difference
    // is divided by sqrt(2) (1/sqrt(2) = 0.7071067811865475).
    double z = (k < VON_NEUMANN_NEIGHBORS)
                   ? sz
                   : sz0 - (sz0 - sz) * 0.7071067811865475;

    double neighbor_level = z + hk;

    // Lava only flows downhill.
    if (central_level > neighbor_level)
    {
      H[k] = neighbor_level;
      eliminated[k] = 0;
    }
    else
      eliminated[k] = 1;
  }

  // ---- Step B: find the common level 'avg' ---------------------------------
  double avg;
  int counter;
  unsigned char loop;

  do {
    loop = 0;
    avg = h0;
    counter = 0;

    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k])
      {
        avg += H[k];
        counter++;
      }

    if (counter)
      avg /= (double)counter;

    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k] && avg <= H[k])
      {
        eliminated[k] = 1;
        loop = 1;
      }

  } while (loop);

  // ---- Step C: the outflows -------------------------------------------------
  for (int k = 1; k < MOORE_NEIGHBORS; k++)
  {
    int ni = i + Xi[k];
    int nj = j + Xj[k];

    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
      continue;

    double sz = Sz[ni * cols + nj];
    double hk = Sh[ni * cols + nj];

    double z = (k < VON_NEUMANN_NEIGHBORS)
                   ? sz
                   : sz0 - (sz0 - sz) * 0.7071067811865475;

    // Slope between the two cells: cos(theta) = w / sqrt(w^2 + delta^2).
    double delta = central_level - (z + hk);
    double cos_theta = w / sqrt(w * w + delta * delta);

    // Lava flows towards neighbour k only if it was not eliminated and the
    // thickness exceeds the critical height corrected by the slope.
    flows[k - 1] = (!eliminated[k] && h0 > hc * cos_theta)
                       ? rr * (avg - H[k])
                       : 0.0;
  }
}

// ============================================================================
// KERNEL 2 - cfame_outflows_massBalance_kernel  (outflows + mass balance FUSED)
// ============================================================================
// CfAMe = "Conflict-free, Memory-Equivalent" algorithm.
//
// In the Global version, outflows_kernel writes the 8 flows of every cell into
// the global array Sf, and a second kernel (massBalance_kernel) reads them back.
// Here the two kernels are FUSED into one, and the flows never reach global
// memory: they are kept in SHARED memory, in a "tile" of flows that has exactly
// the same layout as Sf (8 layers, one per direction) - hence "memory
// equivalent": the same amount of memory as the original model, only on-chip.
//
// WHY "CONFLICT-FREE"? Every cell WRITES only its own 8 flows (in its own slots)
// and then READS the flows of the neighbours: no two threads ever write the same
// memory location, so no atomic operations are needed (gather instead of
// scatter).
//
// Block geometry (same as in the plain tiling version, see
// sciara_fv2_tiled.cu): the block is the INPUT tile = output tile + 1 cell of
// halo per side; the output tile is (blockDim - 2) cells per direction, so
//     grid = ceil(cols / (blockDim.x - 2)) x ceil(rows / (blockDim.y - 2)).
//
//   Phase 1: EVERY thread of the block, halo ones included, computes the 8
//            outflows of its cell and stores them in shared memory. (The halo
//            threads must do it too, because the flows that the cells on the
//            border of the output tile receive come from the halo cells.)
//   __syncthreads()
//   Phase 2: only the INNER threads compute the mass balance of their cell,
//            reading from shared memory the flows they send (own slots) and the
//            flows they receive (slots of the neighbours).
//
// Shared memory: 8 layers x blockDim.x x blockDim.y doubles
// (16 KB for a 16x16 block).
//
// Results: exactly the same as the Global version (same operations, in the same
// order), so the md5 of the output is the same.
//
//   Sh, Sz, ST          : lava thickness, ground altitude, lava temperature
//   Sh_next, ST_next    : output, new lava thickness and temperature
//   Xi, Xj              : relative coordinates of the neighbours, by cell label
//   a, b, c, d, Pc      : constants of the model
__global__
void cfame_outflows_massBalance_kernel(
    int rows,
    int cols,
    const double *Sh,
    const double *Sz,
    const double *ST,
    double *Sh_next,
    double *ST_next,
    const int *Xi,
    const int *Xj,
    double a, double b,
    double c, double d,
    double Pc)
{
  // Shared memory tile of the flows: Sf_s[layer][ty][tx], stored as
  //   Sf_s[layer * (blockDim.x * blockDim.y) + ty * blockDim.x + tx].
  extern __shared__ double Sf_s[];
  const int area = blockDim.x * blockDim.y;

  const int ty = threadIdx.y;
  const int tx = threadIdx.x;

  // Cell of the domain associated with this thread (see the geometry above; the
  // "- 1" puts the halo threads before the output tile).
  const int i = blockIdx.y * (blockDim.y - 2) + ty - 1;   // row
  const int j = blockIdx.x * (blockDim.x - 2) + tx - 1;   // column

  const bool in_domain = (i >= 0 && i < rows && j >= 0 && j < cols);

  // ---- Phase 1: the 8 outflows of this thread's cell -> shared memory --------
  // flows[] starts at 0: threads outside the domain, and cells without lava,
  // leave all their flows at 0. (Every thread writes ALL its 8 slots, so the
  // shared memory is fully initialised: it is never read uninitialised.)
  double flows[NUMBER_OF_OUTFLOWS];
#pragma unroll
  for (int n = 0; n < NUMBER_OF_OUTFLOWS; n++)
    flows[n] = 0.0;

  if (in_domain)
    computeOutflows(i, j, rows, cols, Sh, Sz, ST, Xi, Xj, a, b, c, d, Pc, flows);

#pragma unroll
  for (int n = 0; n < NUMBER_OF_OUTFLOWS; n++)
    Sf_s[n * area + ty * blockDim.x + tx] = flows[n];

  // All the flows of the tile (halo included) must be in shared memory before
  // anybody reads them. No thread has left the kernel before this barrier.
  __syncthreads();

  // ---- Phase 2: mass balance, only for the INNER threads ---------------------
  const bool inner = (tx >= 1 && tx < blockDim.x - 1 && ty >= 1 && ty < blockDim.y - 1);
  if (!in_domain || !inner)
    return;

  // inflowsIndices[n - 1] = layer of the flows, in the NEIGHBOUR n, that
  // contains the lava that the neighbour sends TOWARDS US (opposite directions:
  // up(0)<->down(3), left(1)<->right(2), up-left(4)<->down-right(6),
  // down-left(5)<->up-right(7)).
  const uint8_t inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};

  double h = Sh[i * cols + j];   // our current thickness
  double T = ST[i * cols + j];   // our current temperature

  double h_next = h;
  double T_next = h * T;         // heat content: thickness * temperature

  for (int n = 1; n < MOORE_NEIGHBORS; n++) {
    int ni = i + Xi[n];
    int nj = j + Xj[n];

    // Neighbours outside the grid do not exist: no inflow, no outflow.
    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
      continue;

    double T_in = ST[ni * cols + nj];        // temperature of neighbour n (global)

    // Position of the neighbour inside the tile: always valid, because this
    // thread is an inner one.
    int ts = (ty + Xi[n]) * blockDim.x + (tx + Xj[n]);

    // Lava that neighbour n sends to us, and lava that we send to neighbour n,
    // both read from the shared-memory tile of flows.
    double h_in  = Sf_s[inflowsIndices[n - 1] * area + ts];
    double h_out = Sf_s[(n - 1) * area + ty * blockDim.x + tx];

    h_next += h_in - h_out;
    T_next += (h_in * T_in - h_out * T);     // heat arriving minus heat leaving
  }

  // Cells that end up with lava; the others are copied by the else branch below.
  if (h_next > 0.0) {
    T_next /= h_next;                        // heat content -> temperature
    ST_next[i * cols + j] = T_next;
    Sh_next[i * cols + j] = h_next;
  }
#ifndef NO_MASS_FIX
  // Without this branch the *_next arrays keep the value of TWO steps ago (the
  // pointers are swapped, not copied): a cell that has just solidified gets its
  // lava back and solidifies twice. The provided serial code has the same defect
  // (its commit d9787af removed this branch). Build with EXTRA=-DNO_MASS_FIX to
  // get the behaviour and the MD5 of the provided code.
  else {
    ST_next[i * cols + j] = T;
    Sh_next[i * cols + j] = h;
  }
#endif
}

// ============================================================================
// KERNEL 3 - temperatureDrop_kernel
// ============================================================================
// The lava cools down by thermal radiation (Stefan-Boltzmann law). If the new
// temperature falls below the solidification temperature PTsol, the lava
// solidifies: its thickness is added to the ground altitude and the lava layer
// disappears.
// This kernel only touches the cell it belongs to, so it updates the arrays
// IN PLACE (no *_next arrays needed): no thread reads another cell.
__global__
void temperatureDrop_kernel(
    int rows,
    int cols,
    double *Sz,
    double *Sh,
    double *ST,
    const uint8_t *Mb,
    double *Mh_solid,
    double Pepsilon,   // emissivity
    double Psigma,     // Stefan-Boltzmann constant
    double Pclock,     // simulated seconds per step
    double Pcool,      // cooling correction factor
    double Prho,       // lava density
    double Pcv,        // specific heat
    double Pac,        // area of a cell
    double PTsol)      // solidification temperature
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int i = blockIdx.y * blockDim.y + threadIdx.y;

  if (i >= rows || j >= cols)
    return;

  double z = Sz[i * cols + j];   // ground altitude
  double h = Sh[i * cols + j];   // lava thickness
  double T = ST[i * cols + j];   // lava temperature

  // Only cells that contain lava and are not on the border are processed.
  if (h > 0.0 && Mb[i * cols + j] == 0)
  {
    // Radiative cooling. Solving dT/dt = -k T^4 over one tick gives
    //     T_new = T / cbrt(aus),
    //     aus = 1 + 3 T^3 * eps * sigma * dt * Pcool / (rho * cv * h * area)
    double T3 = T * T * T;
    double aus = 1.0 +
                 (3.0 * T3 * Pepsilon * Psigma * Pclock * Pcool) /
                     (Prho * Pcv * h * Pac);

    // cbrt() is the cube root: faster than pow(aus, 1.0 / 3.0).
    double nT = T / cbrt(aus);

    if (nT > PTsol)
    {
      // Still liquid: just store the new temperature.
      ST[i * cols + j] = nT;
    }
    else
    {
      // Solidification: the lava becomes part of the ground...
      Sz[i * cols + j] = z + h;
      Sh[i * cols + j] = 0.0;
      ST[i * cols + j] = PTsol;
      // ...and we keep track of the total solidified thickness (an output map).
      Mh_solid[i * cols + j] = Mh_solid[i * cols + j] + h;
    }
  }
}

// ============================================================================
// KERNEL 4 - boundaryConditions_kernel
// ============================================================================
// Boundary conditions are very simple: the cells on the border of the domain
// (marked by Mb != 0) are emptied, so no lava stays on or leaves through the
// edge of the map. One thread per cell, in-place update.
__global__
void boundaryConditions_kernel(
    int rows,
    int cols,
    double *Sh,
    double *ST,
    const uint8_t *Mb)
{
  // 2D thread organisation: .x runs along the columns, .y along the rows.
  int j = blockIdx.x * blockDim.x + threadIdx.x;   // column of this thread's cell
  int i = blockIdx.y * blockDim.y + threadIdx.y;   // row of this thread's cell

  // The grid of blocks covers a rectangle slightly larger than the domain.
  if (i >= rows || j >= cols)
    return;

  int idx = i * cols + j;

  // Mb is the border map: non-zero means "this cell is on the border".
  if (Mb[idx] != 0)
  {
    Sh[idx] = 0.0;   // no lava
    ST[idx] = 0.0;   // temperature reset
  }
}

// ============================================================================
// KERNEL 5 - reduceSum_kernel
// ============================================================================
// Global reduction (sum) of an array: used to compute the total amount of lava
// on the domain, which is the stopping criterion of the simulation.
//
// Strategy (two phases):
//   Phase 1 (this kernel): REDUCE_NUM_BLOCKS blocks, each one produces ONE
//     partial sum in partial[blockIdx.x].
//       a) each thread sums many elements with a grid-stride loop: in every
//          iteration the threads of a warp read CONSECUTIVE addresses
//          (idx = base + threadIdx.x), so the global-memory accesses are
//          COALESCED;
//       b) the per-thread sums are combined in shared memory with a tree
//          reduction using SEQUENTIAL addressing (stride s halves each step:
//          thread tid adds element tid + s). Active threads are always the
//          first ones, so whole warps stay active/inactive together (little
//          divergence) and there are no shared-memory bank conflicts.
//   Phase 2 (done on the CPU in main): the REDUCE_NUM_BLOCKS partial sums are
//     added together. Doing a second kernel launch or using atomicAdd on
//     double would be possible, but atomicAdd(double) does not exist on the
//     GTX 980 (compute capability 5.2), so the final sum is done on the host.
//
//   in      : array to sum (Sh)
//   partial : output, one partial sum per block
//   n       : number of elements
// Must be launched with REDUCE_BLOCK_SIZE threads and
// REDUCE_BLOCK_SIZE * sizeof(double) bytes of dynamic shared memory.
__global__
void reduceSum_kernel(const double *in, double *partial, int n)
{
  extern __shared__ double sdata[];   // one slot per thread of the block

  unsigned int tid = threadIdx.x;

  // (a) grid-stride loop: thread t of block b starts at b*blockDim + t and
  //     jumps by (total number of threads) at every iteration.
  double sum = 0.0;
  for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += blockDim.x * gridDim.x)
    sum += in[idx];

  sdata[tid] = sum;
  __syncthreads();                    // all the slots must be written before use

  // (b) tree reduction in shared memory.
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
  {
    if (tid < s)
      sdata[tid] += sdata[tid + s];
    __syncthreads();                  // wait before the next, smaller, level
  }

  // Thread 0 holds the sum of the whole block: save it.
  if (tid == 0)
    partial[blockIdx.x] = sdata[0];
}

// ============================================================================
// main
// ============================================================================

// Exchanges two pointers (cheap: no data is copied). Used to make the
// *_next arrays become the current state after a kernel.
void swap(double *&ptr1, double *&ptr2) {
  double *tmp = ptr1;
  ptr1 = ptr2;
  ptr2 = tmp;
}

int main(int argc, char **argv)
{
  if (argc <= BLOCK_SIZE_D1_ID) {
    fprintf(stderr, "Usage: %s input.cfg output_prefix max_steps reduce_interval threshold %s\n", argv[0],
            "block_x block_y");
    return EXIT_FAILURE;
  }

  // ---- Initialisation (host) -----------------------------------------------
  Sciara *sciara;
  init(sciara);                                   // creates the data structures

  int max_steps = atoi(argv[MAX_STEPS_ID]);
  loadConfiguration(argv[INPUT_PATH_ID], sciara); // reads parameters and maps

  // Array (in unified memory) with the emission data of every vent: filled by
  // the CPU at each step, read by emit_lava_kernel.
  host_device_localized_emission *host_device_emissions;
  checkCuda(cudaMallocManaged(&host_device_emissions,
                              sciara->simulation->vent.size() * sizeof(struct host_device_localized_emission)),
            "cudaMallocManaged(emissions)");
  cudaDeviceSynchronize();

  // Partial sums of the reduction (one per block): unified memory as well.
  double *partial_sums;
  checkCuda(cudaMallocManaged(&partial_sums, REDUCE_NUM_BLOCKS * sizeof(double)),
            "cudaMallocManaged(partial_sums)");

  double total_current_lava = -1;                 // -1 = "not computed yet"
  simulationInitialize(sciara);

  // ---- CUDA launch configuration -------------------------------------------
  // Block of threads (2D): block_size.x columns x block_size.y rows.
  int block_size_d0 = atoi(argv[BLOCK_SIZE_D0_ID]);
  int block_size_d1 = atoi(argv[BLOCK_SIZE_D1_ID]);
  if (block_size_d0 < 3 || block_size_d1 < 3) {   // halo on both sides + 1 cell
    fprintf(stderr, "Invalid block size: at least 3 x 3 (the block includes the halo)\n");
    return EXIT_FAILURE;
  }
  dim3 block_size(block_size_d0, block_size_d1, 1);

  // Grid of blocks: enough blocks to cover ALL the cells, one thread per cell.
  // ceil() because the domain size is generally not a multiple of the block
  // size (the kernels discard the extra threads with "if (i >= rows ...)").
  dim3 grid_size(ceil(sciara->domain->cols / (float)block_size.x),
                 ceil(sciara->domain->rows / (float)block_size.y), 1);

  // Grid of the fused kernel: the block is the input tile (output tile + halo),
  // so each block produces only (block - 2) cells per direction.
  dim3 grid_size_tiled(ceil(sciara->domain->cols / (float)(block_size.x - 2)),
                       ceil(sciara->domain->rows / (float)(block_size.y - 2)), 1);

  // Dynamic shared memory per block (bytes): the tile of the 8 flows,
  // 8 layers of blockDim.x * blockDim.y doubles (16 KB for a 16x16 block;
  // the limit is 48 KB, i.e. at most 768 threads per block).
  size_t shmem_cfame = NUMBER_OF_OUTFLOWS * block_size.x * block_size.y * sizeof(double);

  int n_cells = sciara->domain->rows * sciara->domain->cols;

#ifdef ALL_DEVICE_MEMORY
  toDeviceMemory(sciara);    // experiment (see Sciara.cu): off by default
#endif

  util::Timer cl_timer;
  int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
  double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);

  // ---- Simulation loop ------------------------------------------------------
  // The loop continues while ANY of these conditions holds:
  //   - a maximum number of steps was requested and not yet reached;
  //   - the volcano is still erupting (elapsed time <= effusion duration);
  //   - the reduction has never been done yet, or there is still more lava on
  //     the domain than the threshold.
  while (
      (max_steps > 0 && sciara->simulation->step < max_steps)
      || (sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration)
      || (total_current_lava == -1 || total_current_lava > thickness_threshold))
  {
    sciara->simulation->elapsed_time += sciara->parameters->Pclock;
    sciara->simulation->step++;

    // 1) Emission. The CPU first computes how much each vent emits now, then
    //    one block of 64 threads (one per vent) adds the lava on the GPU.
    set_host_device_emission(host_device_emissions, sciara);
    emit_lava_kernel<<<1, 64>>>(
        sciara->substates->Sh, sciara->substates->ST,
        host_device_emissions, sciara->simulation->vent.size(),
        sciara->parameters->PTvent, sciara->domain->cols);

    // 2) Outflows + mass balance, FUSED: reads Sh/Sz/ST, writes Sh_next/ST_next.
    //    The flows between the cells never leave the shared memory.
    //    Kernels launched on the same (default) stream execute in order, so no
    //    explicit synchronisation is needed between consecutive kernels.
    cfame_outflows_massBalance_kernel<<<grid_size_tiled, block_size, shmem_cfame>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sh,
        sciara->substates->Sz,
        sciara->substates->ST,
        sciara->substates->Sh_next,
        sciara->substates->ST_next,
        sciara->X->Xi,
        sciara->X->Xj,
        sciara->parameters->a, sciara->parameters->b,
        sciara->parameters->c, sciara->parameters->d,
        sciara->parameters->Pc);

    // The new state is in *_next: swap the pointers so that Sh/ST point to it
    // (a pointer swap is free; copying 195k doubles would not be).
    swap(sciara->substates->Sh, sciara->substates->Sh_next);
    swap(sciara->substates->ST, sciara->substates->ST_next);

    // 3) Cooling and solidification (in place).
    temperatureDrop_kernel<<<grid_size, block_size>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sz,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Mb,
        sciara->substates->Mh_solid,
        sciara->parameters->Pepsilon,
        sciara->parameters->Psigma,
        sciara->parameters->Pclock,
        sciara->parameters->Pcool,
        sciara->parameters->Prho,
        sciara->parameters->Pcv,
        sciara->parameters->Pac,
        sciara->parameters->PTsol);

    // 4) Boundary conditions (in place).
    boundaryConditions_kernel<<<grid_size, block_size>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Mb);

    // Wait for the GPU to finish this step: the CPU is going to write the
    // unified-memory arrays again (set_host_device_emission) at the next step,
    // and also reads Sh below.
    // A kernel that cannot be launched (e.g. too many threads per block for the
    // registers it needs) is silently skipped unless we ask for the error: without
    // this check the simulation would go on and produce wrong results.
    checkCuda(cudaGetLastError(), "kernel launch (block configuration too large?)");
    checkCuda(cudaDeviceSynchronize(), "simulation step");

    // 5) Global reduction, only every 'reduceInterval' steps (it is expensive
    //    and only needed for the stopping criterion).
    if (sciara->simulation->step % reduceInterval == 0) {
      // Phase 1 (GPU): one partial sum per block.
      reduceSum_kernel<<<REDUCE_NUM_BLOCKS, REDUCE_BLOCK_SIZE, REDUCE_BLOCK_SIZE * sizeof(double)>>>(
          sciara->substates->Sh, partial_sums, n_cells);
      checkCuda(cudaDeviceSynchronize(), "reduceSum_kernel");

      // Phase 2 (CPU): add the partial sums.
      total_current_lava = 0.0;
      for (int b = 0; b < REDUCE_NUM_BLOCKS; b++)
        total_current_lava += partial_sums[b];
    }
  }

  // ---- Output ---------------------------------------------------------------
  double cl_time = static_cast<double>(cl_timer.getTimeMilliseconds()) / 1000.0;
  // Printed as "block_x; block_y; elapsed seconds" (CSV-friendly).
  printf(" %2d; %2d; %7.3f\n", block_size_d0, block_size_d1, cl_time);

#ifdef ALL_DEVICE_MEMORY
  toUnifiedMemory(sciara);   // the CPU needs the results to write the files
#endif
  saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

  finalize(sciara);
  cudaFree(host_device_emissions);
  cudaFree(partial_sums);

  return 0;
}
