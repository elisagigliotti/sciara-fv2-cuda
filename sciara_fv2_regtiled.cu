// ============================================================================
// sciara_fv2_regtiled.cu
//
// "Register Tiling" CUDA implementation of the Sciara-fv2 lava-flow simulation
// model: shared-memory tiling + thread coarsening + register tiling, with 1D
// thread blocks (course slides, "Thread coarsening" and "Register tiling",
// pp. 170-177, adapted from the 3D 7-point stencil of the slides to our 2D
// 9-point (Moore) stencil).
//
// Only the two kernels that read the neighbouring cells (outflows_kernel and
// massBalance_kernel) are different from the Global version
// (sciara_fv2_global.cu); the other kernels are identical. Read the comments of
// the Global version first for the model and for the meaning of the kernels.
//
// ---------------------------------------------------------------------------
// THE IDEA
// ---------------------------------------------------------------------------
// In the plain tiling version (sciara_fv2_tiled.cu) a 2D block loads a whole 2D
// tile (output tile + halo) into shared memory.
//
// Here the block is 1D: blockDim.x = T threads, laid out along the COLUMNS.
// The block SWEEPS the domain from the top to the bottom: it processes
// ROWS_PER_BLOCK consecutive rows, one after the other (this is the "thread
// coarsening": each thread computes a whole column segment of the output tile,
// i.e. ROWS_PER_BLOCK cells, instead of one cell).
//
// While sweeping, the 3 rows involved in the computation of row i are:
//        row i-1  (previous)   <- kept in REGISTERS of each thread
//        row i    (current)    <- kept in SHARED memory
//        row i+1  (next)       <- kept in REGISTERS of each thread
//
//   * Why is only the CURRENT row in shared memory? The cell (i, j) needs the
//     cells (i, j-1) and (i, j+1) of its row, which belong to OTHER threads
//     (the neighbouring columns): they must be exchanged through shared memory.
//   * The previous and next rows are only read, so each thread can load them
//     into its own registers (registers are faster than shared memory).
//     Because the stencil is 9-point (it includes the diagonals), a thread needs
//     THREE cells of the previous row (columns j-1, j, j+1) and THREE cells of
//     the next row: so, instead of the 2 scalar variables inPrev / inNext of
//     the 3D 7-point stencil in the slides, each thread keeps two buffers of
//     three doubles (prev[3] and next[3]) for every array it needs.
//
// When the sweep moves from row i to row i+1:
//        prev  <- the 3 cells of the current row (read from shared memory)
//        shared (current row) <- the central cell of the old "next" row
//        next  <- loaded from global memory (row i+2)
// so each row is loaded from global memory only once per block sweep (apart
// from the 3x loads of the triples, which hit the L1/L2 cache).
//
// Block geometry (like in the plain tiling version, 1 cell of halo per side):
//   - T = blockDim.x threads; the first and the last one are HALO threads that
//     only load data; the T - 2 INNER threads also compute;
//   - the output tile of a block is (T - 2) columns x ROWS_PER_BLOCK rows:
//         grid = ceil(cols / (T - 2))  x  ceil(rows / ROWS_PER_BLOCK) blocks.
//
// Benefits wrt plain tiling: little shared memory (2 rows instead of a tile, see
// shmem size in main), bigger blocks possible, and the previous/next rows live
// in registers. The cost is more registers per thread.
//
// ---------------------------------------------------------------------------
// HOW A 2D GRID IS STORED, NEIGHBOUR LABELS (same as the Global version)
// ---------------------------------------------------------------------------
// The cell in row i, column j is at position i * cols + j of a 1D array.
// The Moore neighbours are identified by a label k in {0..8}:
//
//     cell labels            relative (row,col)
//        | 5 | 1 | 8 |       | -1,-1 | -1,0 | -1,1 |      0 = the cell itself
//        | 2 | 0 | 3 |       |  0,-1 |  0,0 |  0,1 |      1..4 orthogonal
//        | 6 | 4 | 7 |       |  1,-1 |  1,0 |  1,1 |      5..8 diagonal
//
// i.e. row offset XI[k] = {0,-1, 0, 0, 1,-1, 1, 1,-1}
//      col offset XJ[k] = {0, 0,-1, 1, 0,-1,-1, 1, 1}.
// In THIS file these tables are hard-coded constants (instead of being read
// from global memory as in the other versions): the loops over the neighbours
// are fully unrolled, so every "which register / which shared-memory slot"
// decision is resolved at COMPILE time. This is essential: registers cannot be
// indexed with a value known only at run time (the compiler would move the
// arrays to slow "local" memory).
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
#define BLOCK_SIZE_D0_ID       6  // T: number of threads of the 1D block (columns)
#define BLOCK_SIZE_D1_ID       7  // ROWS_PER_BLOCK: rows swept by one block

// ----------------------------------------------------------------------------
// Block shape used by the kernels that are NOT tiled (temperatureDrop and
// boundaryConditions): ordinary 2D blocks, one thread per cell.
// ----------------------------------------------------------------------------
#define BLOCK2D_X 32
#define BLOCK2D_Y 8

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
// simulation time (computed on the CPU, where the emission-rate table lives).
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
// DEVICE HELPER - loadTriple
// ============================================================================
// Loads into out[0..2] the three consecutive cells (row i, columns j-1, j, j+1)
// of the array A. Cells that fall outside the domain are set to 0.0: they are
// never used by the kernels (the neighbours outside the domain are discarded
// before their value is looked at), 0.0 only avoids reading invalid memory.
// This is how each thread fills its prev[3] / next[3] register buffers.
__device__ __forceinline__
void loadTriple(const double *A, int i, int j, int rows, int cols, double *out)
{
  bool row_ok = (i >= 0 && i < rows);
#pragma unroll
  for (int d = 0; d < 3; d++) {
    int jj = j - 1 + d;
    out[d] = (row_ok && jj >= 0 && jj < cols) ? A[i * cols + jj] : 0.0;
  }
}

// ============================================================================
// KERNEL 1 - emit_lava_kernel (identical to the Global version)
// ============================================================================
// Pours the lava emitted during this clock tick into the vent cells.
// Launched with ONE block of 64 threads: each thread handles ONE vent.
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
    // Position of vent k: i = row, j = column, and of its cell in the 1D array.
    int i = emissions[k].y;
    int j = emissions[k].x;
    int idx = i * cols + j;

    // Add the emitted lava and set the temperature of the cell to the vent one.
    Sh[idx] = Sh[idx] + emissions[k].h_vent;
    ST[idx] = PTvent;
  }
}

// ============================================================================
// DEVICE FUNCTION - outflowsCell
// ============================================================================
// The computation of the outflows of ONE cell: exactly the body of
// outflows_kernel of the Global version, but the values of the neighbours are
// received in two small arrays instead of being read from global memory:
//   zn[k] : ground altitude of the cell with label k (k = 0: the cell itself)
//   hn[k] : lava thickness  of the cell with label k
// These arrays are filled by the kernel from registers and shared memory.
// See sciara_fv2_global.cu for the detailed explanation of the algorithm
// ("minimisation of the differences"); the main points are repeated here.
__device__ __forceinline__
void outflowsCell(
    int i, int j, int rows, int cols,
    const double *zn, const double *hn,
    double T,                // lava temperature of the central cell
    double *Sf,              // output: the 8 outflow layers
    double a, double b, double c, double d, double Pc)
{
  // Relative coordinates of the neighbours, by label (hard-coded: see header).
  const int XI[MOORE_NEIGHBORS] = {0, -1, 0, 0, 1, -1, 1, 1, -1};
  const int XJ[MOORE_NEIGHBORS] = {0, 0, -1, 1, 0, -1, -1, 1, 1};

  // A cell with no lava has nothing to send: leave Sf untouched and exit.
  double h0 = hn[0];            // lava thickness of the central cell
  if (h0 <= 0.0)
    return;

  double sz0 = zn[0];           // ground altitude of the central cell

  // Temperature-dependent parameters of the lava: relaxation rate and critical
  // height (see the Global version).
  double rr = pow(10.0, a + b * T);
  double hc = pow(10.0, c + d * T);
  double w  = Pc;               // cell side, used to compute the slope

  // H[k]         : "level" (altitude + thickness) of cell k;
  // eliminated[k]: 1 if cell k is excluded from receiving lava.
  double H[MOORE_NEIGHBORS];
  unsigned char eliminated[MOORE_NEIGHBORS];

  H[0] = sz0;                   // the centre always takes part: its thickness h0
  eliminated[0] = 0;            // is added separately in the average below

  double central_level = sz0 + h0;   // total level of the central cell

  // ---- Step A: decide which neighbours can receive lava --------------------
#pragma unroll
  for (int k = 1; k < MOORE_NEIGHBORS; k++)
  {
    int ni = i + XI[k];
    int nj = j + XJ[k];

    // A neighbour outside the grid cannot receive lava.
    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
    {
      eliminated[k] = 1;
      continue;
    }

    double sz = zn[k];          // altitude of the neighbour
    double hk = hn[k];          // lava thickness of the neighbour

    // Effective altitude: diagonal neighbours (k >= 5) are sqrt(2) farther, so
    // the height difference with the centre is divided by sqrt(2)
    // (1/sqrt(2) = 0.7071067811865475).
    double z = (k < VON_NEUMANN_NEIGHBORS)
                   ? sz
                   : sz0 - (sz0 - sz) * 0.7071067811865475;

    double neighbor_level = z + hk;

    // Lava flows only downhill.
    if (central_level > neighbor_level)
    {
      H[k] = neighbor_level;
      eliminated[k] = 0;
    }
    else
      eliminated[k] = 1;
  }

  // ---- Step B: find the common level 'avg' ---------------------------------
  // Repeat until no neighbour is discarded:
  //   avg = (h0 + sum of H[k] of the non-eliminated cells) / (their number);
  //   discard the neighbours whose level is >= avg.
  double avg;
  int counter;
  unsigned char loop;

  do {
    loop = 0;
    avg = h0;
    counter = 0;

#pragma unroll
    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k])
      {
        avg += H[k];
        counter++;
      }

    if (counter)
      avg /= (double)counter;

#pragma unroll
    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k] && avg <= H[k])
      {
        eliminated[k] = 1;
        loop = 1;
      }

  } while (loop);

  // ---- Step C: write the outflows ------------------------------------------
#pragma unroll
  for (int k = 1; k < MOORE_NEIGHBORS; k++)
  {
    int ni = i + XI[k];
    int nj = j + XJ[k];

    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
      continue;

    double sz = zn[k];
    double hk = hn[k];

    double z = (k < VON_NEUMANN_NEIGHBORS)
                   ? sz
                   : sz0 - (sz0 - sz) * 0.7071067811865475;

    // Slope between the two cells: cos(theta) = w / sqrt(w^2 + delta^2).
    double delta = central_level - (z + hk);
    double cos_theta = w / sqrt(w * w + delta * delta);

    // Lava flows towards neighbour k only if it was not eliminated and the
    // thickness exceeds the critical height corrected by the slope.
    double out = (!eliminated[k] && h0 > hc * cos_theta)
                     ? rr * (avg - H[k])
                     : 0.0;

    Sf[(k - 1) * rows * cols + i * cols + j] = out;
  }
}

// ============================================================================
// KERNEL 2 - outflows_kernel (register tiling)
// ============================================================================
// Launch configuration (see main):
//     <<< dim3(ceil(cols / (T - 2)), ceil(rows / rows_per_block)),
//         T,                                   // 1D block of T threads
//         4 * T * sizeof(double) >>>           // dynamic shared memory
//
// Parameters (all read-only except Sf):
//   Sh, Sz, ST     : lava thickness, ground altitude, lava temperature
//   Sf             : output, the 8 outflow layers
//   a, b, c, d, Pc : constants of the model (see the Global version)
//   rows_per_block : number of rows swept by each block (thread coarsening)
__global__
void outflows_kernel(
    int rows,
    int cols,
    const double *Sh,
    const double *Sz,
    const double *ST,
    double *Sf,
    double a, double b,
    double c, double d,
    double Pc,
    int rows_per_block)
{
  // ---- Shared memory: the CURRENT row of Sz and of Sh, DOUBLE-BUFFERED ------
  // Layout (each slice has T doubles, one per thread/column):
  //   Sz_s[0..T-1]   Sz_s[T..2T-1]   Sh_s[0..T-1]   Sh_s[T..2T-1]
  //   (buffer 0)     (buffer 1)      (buffer 0)     (buffer 1)
  // At every moment one buffer ("cur") holds the current row and the other one
  // is being filled with the next row. Using two buffers allows ONE barrier per
  // row instead of two (see the end of the loop).
  extern __shared__ double S[];
  const int T = blockDim.x;
  double *Sz_s = S;
  double *Sh_s = S + 2 * T;

  const int tx = threadIdx.x;

  // Column of the domain handled by this thread. The "- 1" puts the HALO thread
  // (tx = 0) on the column just before the output tile of the block, and the
  // block origin advances by (T - 2) columns from one block to the next.
  const int j = blockIdx.x * (T - 2) + tx - 1;
  const bool in_col = (j >= 0 && j < cols);

  // Inner threads (not halo) compute; halo threads only load.
  const bool inner = (tx >= 1 && tx < T - 1);

  // Rows swept by this block: [iStart, iEnd). Same for all the threads of the
  // block, so every thread executes the same number of loop iterations (needed
  // because there is a __syncthreads() inside the loop).
  const int iStart = blockIdx.y * rows_per_block;
  const int iEnd   = min(iStart + rows_per_block, rows);

  // ---- Register buffers: three cells (columns j-1, j, j+1) of the previous and
  //      of the next row, for each of the two arrays ---------------------------
  double Sz_prev[3], Sh_prev[3];   // row i-1
  double Sz_nxt[3],  Sh_nxt[3];    // row i+1

  // ---- Initialisation (before the first row) --------------------------------
  // previous row = row iStart - 1 (0.0 if outside the domain)
  loadTriple(Sz, iStart - 1, j, rows, cols, Sz_prev);
  loadTriple(Sh, iStart - 1, j, rows, cols, Sh_prev);

  // current row = row iStart, into shared buffer 0 (one cell per thread)
  int cur = 0;
  if (in_col) {
    Sz_s[tx] = Sz[iStart * cols + j];
    Sh_s[tx] = Sh[iStart * cols + j];
  }
  __syncthreads();   // the whole current row is in shared memory from here on

  // ---- Sweep: one iteration per row -----------------------------------------
  for (int i = iStart; i < iEnd; i++)
  {
    // (1) Load the NEXT row (i + 1) into the registers.
    loadTriple(Sz, i + 1, j, rows, cols, Sz_nxt);
    loadTriple(Sh, i + 1, j, rows, cols, Sh_nxt);

    const double *zc = Sz_s + cur * T;    // current row of Sz in shared memory
    const double *hcur = Sh_s + cur * T;  // current row of Sh in shared memory

    // (2) Compute the outflows of the cell (i, j): only inner threads that are
    //     inside the domain.
    if (inner && in_col)
    {
      // Gather the 9 values of the neighbourhood, indexed by cell label.
      //   prev[0],prev[1],prev[2] = row i-1, columns j-1, j, j+1
      //   next[0],next[1],next[2] = row i+1, columns j-1, j, j+1
      //   current row: from shared memory, at columns tx-1, tx, tx+1
      double zn[MOORE_NEIGHBORS], hn[MOORE_NEIGHBORS];
      zn[0] = zc[tx];        hn[0] = hcur[tx];        // label 0: centre
      zn[1] = Sz_prev[1];    hn[1] = Sh_prev[1];      // label 1: ( -1,  0)
      zn[2] = zc[tx - 1];    hn[2] = hcur[tx - 1];    // label 2: (  0, -1)
      zn[3] = zc[tx + 1];    hn[3] = hcur[tx + 1];    // label 3: (  0, +1)
      zn[4] = Sz_nxt[1];     hn[4] = Sh_nxt[1];       // label 4: ( +1,  0)
      zn[5] = Sz_prev[0];    hn[5] = Sh_prev[0];      // label 5: ( -1, -1)
      zn[6] = Sz_nxt[0];     hn[6] = Sh_nxt[0];       // label 6: ( +1, -1)
      zn[7] = Sz_nxt[2];     hn[7] = Sh_nxt[2];       // label 7: ( +1, +1)
      zn[8] = Sz_prev[2];    hn[8] = Sh_prev[2];      // label 8: ( -1, +1)

      outflowsCell(i, j, rows, cols, zn, hn, ST[i * cols + j], Sf, a, b, c, d, Pc);
    }

    // (3) Slide the window one row down.
    //   - previous row <- current row (3 cells read from the shared buffer);
    //   - the other shared buffer <- central cell of the next row.
    // The reads of step 3 are on buffer 'cur', the writes on buffer '1 - cur',
    // that nobody reads during this iteration: no race condition.
    if (inner) {
      Sz_prev[0] = zc[tx - 1];  Sz_prev[1] = zc[tx];  Sz_prev[2] = zc[tx + 1];
      Sh_prev[0] = hcur[tx - 1]; Sh_prev[1] = hcur[tx]; Sh_prev[2] = hcur[tx + 1];
    }
    if (in_col) {
      Sz_s[(1 - cur) * T + tx] = Sz_nxt[1];
      Sh_s[(1 - cur) * T + tx] = Sh_nxt[1];
    }

    // ONE barrier per row: the new current row must be completely written
    // before anybody reads it, and everybody must have finished reading the old
    // one before the buffers are swapped and overwritten in the next iteration.
    __syncthreads();
    cur = 1 - cur;
  }
}

// ============================================================================
// KERNEL 3 - massBalance_kernel (register tiling)
// ============================================================================
// Computes the new lava thickness and temperature of every cell:
//   new thickness   = old thickness + lava received - lava sent
//   new temperature = average of the temperatures weighted by the thicknesses.
// Results go into the *_next arrays (other threads still read the old values;
// main() swaps the pointers afterwards).
//
// Same sweep as in outflows_kernel but on ONE array: the temperatures ST of the
// 9 cells (previous / next rows in registers, current row in shared memory).
// Sh and Sf are not tiled: each cell reads its own thickness once, and every
// value of Sf is read only twice in total (by its owner and by the neighbour
// that receives it), so there is no reuse worth a shared-memory copy.
//
// Launch: <<< dim3(ceil(cols / (T - 2)), ceil(rows / rows_per_block)), T,
//             2 * T * sizeof(double) >>>
__global__
void massBalance_kernel(
    int rows,
    int cols,
    const double *Sh,
    const double *ST,
    const double *Sf,
    double *Sh_next,
    double *ST_next,
    int rows_per_block)
{
  extern __shared__ double S[];       // 2 buffers (cur / next) of T doubles
  const int T = blockDim.x;
  double *ST_s = S;

  const int tx = threadIdx.x;
  const int j = blockIdx.x * (T - 2) + tx - 1;
  const bool in_col = (j >= 0 && j < cols);
  const bool inner = (tx >= 1 && tx < T - 1);

  const int iStart = blockIdx.y * rows_per_block;
  const int iEnd   = min(iStart + rows_per_block, rows);

  // Relative coordinates of the neighbours, by label (hard-coded, see header).
  const int XI[MOORE_NEIGHBORS] = {0, -1, 0, 0, 1, -1, 1, 1, -1};
  const int XJ[MOORE_NEIGHBORS] = {0, 0, -1, 1, 0, -1, -1, 1, 1};

  // inflowsIndices[n - 1] = layer of Sf, in the NEIGHBOUR n, that contains the
  // lava that the neighbour sends TOWARDS US (opposite direction pairs:
  // up(0)<->down(3), left(1)<->right(2), up-left(4)<->down-right(6),
  // down-left(5)<->up-right(7)).
  const uint8_t inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};

  double ST_prev[3];                  // temperatures of row i-1, columns j-1,j,j+1
  double ST_nxt[3];                   // temperatures of row i+1, columns j-1,j,j+1

  // Initialisation: previous row in registers, current row in shared buffer 0.
  loadTriple(ST, iStart - 1, j, rows, cols, ST_prev);
  int cur = 0;
  if (in_col)
    ST_s[tx] = ST[iStart * cols + j];
  __syncthreads();

  for (int i = iStart; i < iEnd; i++)
  {
    // (1) Load the next row into registers.
    loadTriple(ST, i + 1, j, rows, cols, ST_nxt);

    const double *Tc = ST_s + cur * T;   // current row of ST in shared memory

    // (2) Mass balance of the cell (i, j).
    if (inner && in_col)
    {
      // Temperatures of the 9 cells of the neighbourhood, indexed by label.
      double Tn[MOORE_NEIGHBORS];
      Tn[0] = Tc[tx];                    // centre
      Tn[1] = ST_prev[1];                // ( -1,  0)
      Tn[2] = Tc[tx - 1];                // (  0, -1)
      Tn[3] = Tc[tx + 1];                // (  0, +1)
      Tn[4] = ST_nxt[1];                 // ( +1,  0)
      Tn[5] = ST_prev[0];                // ( -1, -1)
      Tn[6] = ST_nxt[0];                 // ( +1, -1)
      Tn[7] = ST_nxt[2];                 // ( +1, +1)
      Tn[8] = ST_prev[2];                // ( -1, +1)

      double h = Sh[i * cols + j];       // our current thickness
      double T0 = Tn[0];                 // our current temperature

      double h_next = h;
      double T_next = h * T0;            // heat content: thickness * temperature

#pragma unroll
      for (int n = 1; n < MOORE_NEIGHBORS; n++) {
        int ni = i + XI[n];
        int nj = j + XJ[n];

        // Neighbours outside the grid do not exist: no inflow, no outflow.
        if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
          continue;

        double T_in = Tn[n];             // temperature of neighbour n

        // Lava that neighbour n sends to us, and lava that we send to it.
        double h_in  = Sf[inflowsIndices[n - 1] * rows * cols + ni * cols + nj];
        double h_out = Sf[(n - 1) * rows * cols + i * cols + j];

        h_next += h_in - h_out;
        T_next += (h_in * T_in - h_out * T0);   // heat arriving minus leaving
      }

      // Cells that end up with lava; the others are copied by the else branch below.
      if (h_next > 0.0) {
        T_next /= h_next;                // heat content -> temperature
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
        ST_next[i * cols + j] = T0;
        Sh_next[i * cols + j] = h;
      }
#endif
    }

    // (3) Slide the window one row down (see outflows_kernel for the details).
    if (inner) {
      ST_prev[0] = Tc[tx - 1];  ST_prev[1] = Tc[tx];  ST_prev[2] = Tc[tx + 1];
    }
    if (in_col)
      ST_s[(1 - cur) * T + tx] = ST_nxt[1];

    __syncthreads();
    cur = 1 - cur;
  }
}

// ============================================================================
// KERNEL 4 - temperatureDrop_kernel (identical to the Global version)
// ============================================================================
// The lava cools down by thermal radiation (Stefan-Boltzmann law). If the new
// temperature falls below the solidification temperature PTsol, the lava
// solidifies: its thickness is added to the ground altitude and the lava layer
// disappears. Each thread only touches its own cell: no tiling is possible or
// useful, and the arrays are updated IN PLACE.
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
    // Radiative cooling: T_new = T / cbrt(aus),
    //   aus = 1 + 3 T^3 * eps * sigma * dt * Pcool / (rho * cv * h * area)
    double T3 = T * T * T;
    double aus = 1.0 +
                 (3.0 * T3 * Pepsilon * Psigma * Pclock * Pcool) /
                     (Prho * Pcv * h * Pac);

    double nT = T / cbrt(aus);

    if (nT > PTsol)
    {
      ST[i * cols + j] = nT;                        // still liquid
    }
    else
    {
      Sz[i * cols + j] = z + h;                     // the lava becomes ground
      Sh[i * cols + j] = 0.0;
      ST[i * cols + j] = PTsol;
      Mh_solid[i * cols + j] = Mh_solid[i * cols + j] + h;   // output map
    }
  }
}

// ============================================================================
// KERNEL 5 - boundaryConditions_kernel (identical to the Global version)
// ============================================================================
// The cells on the border of the domain (marked by Mb != 0) are emptied. One
// thread per cell, in-place update.
__global__
void boundaryConditions_kernel(
    int rows,
    int cols,
    double *Sh,
    double *ST,
    const uint8_t *Mb)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;   // column of this thread's cell
  int i = blockIdx.y * blockDim.y + threadIdx.y;   // row of this thread's cell

  if (i >= rows || j >= cols)
    return;

  int idx = i * cols + j;

  if (Mb[idx] != 0)
  {
    Sh[idx] = 0.0;   // no lava
    ST[idx] = 0.0;   // temperature reset
  }
}

// ============================================================================
// KERNEL 6 - reduceSum_kernel (identical to the Global version)
// ============================================================================
// Global sum of an array (the total lava on the domain: stopping criterion).
//   Phase 1 (this kernel): each block produces ONE partial sum.
//     a) grid-stride loop: consecutive threads read consecutive addresses
//        (COALESCED accesses);
//     b) tree reduction in shared memory with sequential addressing (active
//        threads are always the first ones: little divergence, no bank
//        conflicts).
//   Phase 2 (CPU, in main): the partial sums are added together. (atomicAdd on
//     double does not exist on the GTX 980, compute capability 5.2.)
// Launch with REDUCE_BLOCK_SIZE threads and REDUCE_BLOCK_SIZE * sizeof(double)
// bytes of dynamic shared memory.
__global__
void reduceSum_kernel(const double *in, double *partial, int n)
{
  extern __shared__ double sdata[];

  unsigned int tid = threadIdx.x;

  double sum = 0.0;
  for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += blockDim.x * gridDim.x)
    sum += in[idx];

  sdata[tid] = sum;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
  {
    if (tid < s)
      sdata[tid] += sdata[tid + s];
    __syncthreads();
  }

  if (tid == 0)
    partial[blockIdx.x] = sdata[0];
}

// ============================================================================
// main
// ============================================================================

// Exchanges two pointers (cheap: no data is copied).
void swap(double *&ptr1, double *&ptr2) {
  double *tmp = ptr1;
  ptr1 = ptr2;
  ptr2 = tmp;
}

int main(int argc, char **argv)
{
  if (argc <= BLOCK_SIZE_D1_ID) {
    fprintf(stderr, "Usage: %s input.cfg output_prefix max_steps reduce_interval threshold %s\n", argv[0],
            "threads rows_per_block");
    return EXIT_FAILURE;
  }

  // ---- Initialisation (host) -----------------------------------------------
  Sciara *sciara;
  init(sciara);

  int max_steps = atoi(argv[MAX_STEPS_ID]);
  loadConfiguration(argv[INPUT_PATH_ID], sciara);

  host_device_localized_emission *host_device_emissions;
  checkCuda(cudaMallocManaged(&host_device_emissions,
                              sciara->simulation->vent.size() * sizeof(struct host_device_localized_emission)),
            "cudaMallocManaged(emissions)");
  cudaDeviceSynchronize();

  double *partial_sums;
  checkCuda(cudaMallocManaged(&partial_sums, REDUCE_NUM_BLOCKS * sizeof(double)),
            "cudaMallocManaged(partial_sums)");

  double total_current_lava = -1;                 // -1 = "not computed yet"
  simulationInitialize(sciara);

  // ---- CUDA launch configuration -------------------------------------------
  // For this version the two block parameters of the command line mean:
  //   T              = threads of the 1D block (T - 2 are inner, 2 are halo)
  //   rows_per_block = rows swept by each block (thread coarsening factor)
  int T              = atoi(argv[BLOCK_SIZE_D0_ID]);
  int rows_per_block = atoi(argv[BLOCK_SIZE_D1_ID]);
  if (T < 3 || T > 1024 || rows_per_block < 1) {
    fprintf(stderr, "Invalid block configuration: need 3 <= T <= 1024 and rows_per_block >= 1\n");
    return EXIT_FAILURE;
  }

  int rows = sciara->domain->rows;
  int cols = sciara->domain->cols;

  // Grid of the register-tiled kernels: each block produces (T - 2) columns and
  // rows_per_block rows of the output.
  dim3 block_reg(T, 1, 1);
  dim3 grid_reg(ceil(cols / (float)(T - 2)),
                ceil(rows / (float)rows_per_block), 1);

  // Dynamic shared memory per block (bytes): the current row, double buffered:
  //   outflows_kernel   : Sz and Sh -> 2 arrays x 2 buffers x T doubles
  //   massBalance_kernel: ST        -> 1 array  x 2 buffers x T doubles
  size_t shmem_outflows    = 4 * (size_t)T * sizeof(double);
  size_t shmem_massBalance = 2 * (size_t)T * sizeof(double);

  // Ordinary 2D grid for the kernels that are not tiled.
  dim3 block_2d(BLOCK2D_X, BLOCK2D_Y, 1);
  dim3 grid_2d(ceil(cols / (float)block_2d.x), ceil(rows / (float)block_2d.y), 1);

  int n_cells = rows * cols;

#ifdef ALL_DEVICE_MEMORY
  toDeviceMemory(sciara);    // experiment (see Sciara.cu): off by default
#endif

  util::Timer cl_timer;
  int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
  double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);

  // ---- Simulation loop ------------------------------------------------------
  // Continues while a maximum number of steps was requested and not reached, or
  // the volcano is still erupting, or there is still more lava than the
  // threshold (or the total has not been computed yet).
  while (
      (max_steps > 0 && sciara->simulation->step < max_steps)
      || (sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration)
      || (total_current_lava == -1 || total_current_lava > thickness_threshold))
  {
    sciara->simulation->elapsed_time += sciara->parameters->Pclock;
    sciara->simulation->step++;

    // 1) Emission: the CPU computes how much each vent emits now, one block of
    //    64 threads (one per vent) adds the lava on the GPU.
    set_host_device_emission(host_device_emissions, sciara);
    emit_lava_kernel<<<1, 64>>>(
        sciara->substates->Sh, sciara->substates->ST,
        host_device_emissions, sciara->simulation->vent.size(),
        sciara->parameters->PTvent, sciara->domain->cols);

    // 2) Outflows (register tiling). Kernels on the same stream run in order.
    outflows_kernel<<<grid_reg, block_reg, shmem_outflows>>>(
        rows, cols,
        sciara->substates->Sh,
        sciara->substates->Sz,
        sciara->substates->ST,
        sciara->substates->Sf,
        sciara->parameters->a, sciara->parameters->b,
        sciara->parameters->c, sciara->parameters->d,
        sciara->parameters->Pc,
        rows_per_block);

    // 3) Mass balance (register tiling): reads Sh/ST/Sf, writes Sh_next/ST_next.
    massBalance_kernel<<<grid_reg, block_reg, shmem_massBalance>>>(
        rows, cols,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Sf,
        sciara->substates->Sh_next,
        sciara->substates->ST_next,
        rows_per_block);

    // The new state is in *_next: swap the pointers (no data is copied).
    swap(sciara->substates->Sh, sciara->substates->Sh_next);
    swap(sciara->substates->ST, sciara->substates->ST_next);

    // 4) Cooling and solidification (in place).
    temperatureDrop_kernel<<<grid_2d, block_2d>>>(
        rows, cols,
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

    // 5) Boundary conditions (in place).
    boundaryConditions_kernel<<<grid_2d, block_2d>>>(
        rows, cols,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Mb);

    // Wait for the GPU: the CPU writes the unified-memory arrays at the next
    // step and reads Sh below.
    // A kernel that cannot be launched (e.g. too many threads per block for the
    // registers it needs) is silently skipped unless we ask for the error: without
    // this check the simulation would go on and produce wrong results.
    checkCuda(cudaGetLastError(), "kernel launch (block configuration too large?)");
    checkCuda(cudaDeviceSynchronize(), "simulation step");

    // 6) Global reduction, only every 'reduceInterval' steps.
    if (sciara->simulation->step % reduceInterval == 0) {
      reduceSum_kernel<<<REDUCE_NUM_BLOCKS, REDUCE_BLOCK_SIZE, REDUCE_BLOCK_SIZE * sizeof(double)>>>(
          sciara->substates->Sh, partial_sums, n_cells);
      checkCuda(cudaDeviceSynchronize(), "reduceSum_kernel");

      total_current_lava = 0.0;
      for (int b = 0; b < REDUCE_NUM_BLOCKS; b++)
        total_current_lava += partial_sums[b];
    }
  }

  // ---- Output ---------------------------------------------------------------
  double cl_time = static_cast<double>(cl_timer.getTimeMilliseconds()) / 1000.0;
  // Printed as "T; rows_per_block; elapsed seconds" (CSV-friendly).
  printf(" %2d; %2d; %7.3f\n", T, rows_per_block, cl_time);

#ifdef ALL_DEVICE_MEMORY
  toUnifiedMemory(sciara);   // the CPU needs the results to write the files
#endif
  saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

  finalize(sciara);
  cudaFree(host_device_emissions);
  cudaFree(partial_sums);

  return 0;
}
