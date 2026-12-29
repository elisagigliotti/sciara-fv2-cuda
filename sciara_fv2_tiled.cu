// ============================================================================
// sciara_fv2_tiled.cu
//
// "Tiling" CUDA implementation of the Sciara-fv2 lava-flow simulation model.
// It is the Global version (sciara_fv2_global.cu) plus SHARED-MEMORY TILING of
// the two kernels that read the neighbouring cells (the two "stencil" kernels):
//   - outflows_kernel     : tiles Sz and Sh   (every cell reads 9 values of each)
//   - massBalance_kernel  : tiles ST          (every cell reads 9 values of it)
// The other three kernels (emit_lava, temperatureDrop, boundaryConditions) are
// NOT tiled on purpose: each thread only touches its own cell, so there is no
// data shared between threads and nothing to gain from shared memory.
//
// WHY TILING?
// In the Global version a value like Sh[c] of a cell c is read from GLOBAL
// memory (slow, hundreds of cycles) by up to 9 different threads: c itself and
// its 8 neighbours. With tiling the threads of a block cooperate: each one
// loads ONE value from global memory into SHARED memory (fast, on-chip) and then
// everybody reads the 9 values it needs from there. Global-memory traffic for
// those arrays drops by a factor close to 9 (minus the halo overhead).
//
// THE ALGORITHM (course slides, "Shared memory tiling for stencil sweep",
// pp. 167-168):
//   - A block of threads has size blockDim.x * blockDim.y = the INPUT tile
//     (IN_TILE_DIM = blockDim): it contains the output tile plus a 1-cell wide
//     border of "halo" cells, that belong to the neighbouring tiles.
//   - The OUTPUT tile (the cells the block really computes) is
//     OUT_TILE_DIM = blockDim - 2 cells per direction. For this reason the grid
//     has ceil(cols / (blockDim.x - 2)) x ceil(rows / (blockDim.y - 2)) blocks.
//   - Phase 1: every thread, halo ones included, copies one cell into shared
//     memory. __syncthreads().
//   - Phase 2: only the INNER threads (not on the border of the block) compute,
//     reading the neighbours from shared memory. The halo threads only loaded.
//   - Consequence: every halo cell is loaded twice (once per adjacent block);
//     the bigger the block, the smaller the relative halo overhead.
//
// All memory is allocated with cudaMallocManaged() (CUDA unified memory), see
// Sciara.cu.
//
// ---------------------------------------------------------------------------
// BIG PICTURE
// ---------------------------------------------------------------------------
// The volcano surface is discretised into a regular grid of rows x cols cells
// (378 x 517 for the 2006 Mt Etna dataset). Each cell stores:
//     Sz : altitude of the ground (m)            "substate" Qz
//     Sh : thickness of the lava on the cell (m) "substate" Qh
//     ST : temperature of the lava (K)           "substate" QT
// plus 8 "outflows" Sf[0..7]: how much lava the cell sends towards each of its
// 8 neighbours during the current step (a thickness, in m).
//
// The simulation is a loop. Every iteration (= one "clock tick", Pclock s of
// simulated time) applies the following steps to the WHOLE grid, in this order:
//
//   1. emit_lava_kernel          lava is poured into the cells that are vents
//   2. outflows_kernel           each cell decides how much lava to send to
//                                each lower neighbour
//   3. massBalance_kernel        each cell sums what it receives and subtracts
//                                what it gives -> new thickness/temperature
//   4. temperatureDrop_kernel    lava cools by radiation; if it gets too cold
//                                it solidifies (becomes ground)
//   5. boundaryConditions_kernel the border cells of the map are emptied
//   6. reduceSum_kernel          (every REDUCE_INTERVAL steps) sum of all the
//                                lava, used by the stopping criterion
//
// The cell neighbourhood (Moore neighbourhood, 8 neighbours + the cell itself)
// is indexed with a "cell label" k in {0..8}; the outflow towards the neighbour
// with label k (k >= 1) is stored in layer (k - 1) of Sf:
//
//     cell labels            relative (row,col)          outflow layers
//        | 5 | 1 | 8 |       | -1,-1 | -1,0 | -1,1 |      | 4 | 0 | 7 |
//        | 2 | 0 | 3 |       |  0,-1 |  0,0 |  0,1 |      | 1 | - | 2 |
//        | 6 | 4 | 7 |       |  1,-1 |  1,0 |  1,1 |      | 5 | 3 | 6 |
//
// Labels 1..4 are the 4 orthogonal neighbours (von Neumann neighbourhood,
// hence "k < VON_NEUMANN_NEIGHBORS"); labels 5..8 are the 4 diagonal ones.
// The relative coordinates of label k are Xi[k] (row offset) and Xj[k]
// (column offset).
//
// ---------------------------------------------------------------------------
// HOW A 2D GRID IS STORED
// ---------------------------------------------------------------------------
// Every substate is a 1D array in row-major order: the cell in row i, column j
// is at position  i * cols + j.
// The 8-layer array Sf stores layer n (n = 0..7) in the n-th block of
// rows * cols doubles:  Sf[n * rows * cols + i * cols + j].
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
// KERNEL 2 - outflows_kernel
// ============================================================================
// For every cell that contains lava, computes how much lava flows towards each
// of its 8 neighbours. The result is written into Sf (layer k-1 = flow towards
// the neighbour with label k). The new Sh / ST are NOT computed here: that is
// the job of the next kernel (massBalance_kernel), which needs ALL the outflows
// to be ready, hence the two separate kernels.
//
// The model uses the "minimisation of the differences" algorithm:
//   - the lava of the central cell can only flow towards neighbours whose
//     "level" (ground altitude + lava thickness) is LOWER than its own;
//   - the central cell and the receiving neighbours would end up at a common
//     level 'avg' (like communicating vessels); the amount sent to neighbour k
//     is proportional to (avg - level of k);
//   - neighbours that would end up ABOVE the common level are discarded and
//     avg is recomputed, until no more neighbours are discarded.
//
// Parameters (all read-only except Sf):
//   Sh, Sz, ST : lava thickness, ground altitude, lava temperature
//   Sf         : output, the 8 outflow layers
//   Xi, Xj     : relative coordinates (row, col) of the 9 cells of the
//                neighbourhood, indexed by cell label (0 = the cell itself)
//   a, b, c, d : constants of the two temperature-dependent laws below
//   Pc         : cell side (m)
__global__
void outflows_kernel(
    int rows,
    int cols,
    const double *Sh,
    const double *Sz,
    const double *ST,
    double *Sf,
    const int *Xi,
    const int *Xj,
    double a, double b,
    double c, double d,
    double Pc)
{
  // ---- Shared-memory tiles --------------------------------------------------
  // Dynamic shared memory, size given at launch: 2 * blockDim.x * blockDim.y
  // doubles. The first half holds the altitudes Sz of the input tile, the second
  // half the lava thicknesses Sh of the input tile (row-major inside the tile).
  extern __shared__ double S[];
  double *Sz_s = S;
  double *Sh_s = S + blockDim.x * blockDim.y;

  // Position of this thread inside the block.
  int ty = threadIdx.y;
  int tx = threadIdx.x;

  // Cell of the domain that this thread is associated with.
  // A block covers (blockDim - 2) cells per direction (the OUTPUT tile), so the
  // origin of the block advances by (blockDim - 2) from one block to the next.
  // The "- 1" moves thread 0 onto the halo cell that lies just before the output
  // tile: thread (0,0) is the top-left halo cell, thread (1,1) the first cell of
  // the output tile.
  int i = blockIdx.y * (blockDim.y - 2) + ty - 1;   // row
  int j = blockIdx.x * (blockDim.x - 2) + tx - 1;   // column

  // Halo cells of the blocks on the border of the domain fall outside the grid.
  bool in_domain = (i >= 0 && i < rows && j >= 0 && j < cols);

  // ---- Phase 1: every thread (halo included) loads ONE cell -----------------
  // IMPORTANT: no thread may leave the kernel before the barrier below, because
  // __syncthreads() must be reached by ALL the threads of the block.
  if (in_domain) {
    Sz_s[ty * blockDim.x + tx] = Sz[i * cols + j];
    Sh_s[ty * blockDim.x + tx] = Sh[i * cols + j];
  }
  __syncthreads();   // the whole tile is in shared memory from here on

  // ---- Phase 2: only the INNER threads compute ------------------------------
  // The threads on the border of the block (halo) only had to load data.
  bool inner = (tx >= 1 && tx < blockDim.x - 1 && ty >= 1 && ty < blockDim.y - 1);
  if (!in_domain || !inner)
    return;     // safe now: the barrier has already been passed

  // A cell with no lava has nothing to send: leave Sf untouched and exit.
  // (WARNING: this is a branch that makes threads of the same warp diverge,
  //  because only a small part of the cells contains lava.)
  double h0 = Sh_s[ty * blockDim.x + tx];   // lava thickness of the central cell
  if (h0 <= 0.0)
    return;

  double sz0 = Sz_s[ty * blockDim.x + tx];  // ground altitude of the central cell
  // The temperature of the neighbours is not needed here, only the one of the
  // central cell, read once: no reason to tile ST in this kernel.
  double T   = ST[i * cols + j];            // lava temperature of the central cell

  // Two quantities that depend on the temperature (lava gets more viscous
  // when it cools):
  //   rr : "relaxation rate", the fraction of the height difference that
  //        actually flows in one tick (higher T => more fluid => larger rr);
  //   hc : "critical height", the minimum thickness of lava needed to start
  //        flowing (higher T => smaller hc).
  double rr = pow(10.0, a + b * T);
  double hc = pow(10.0, c + d * T);
  double w  = Pc;                     // cell side, used to compute the slope

  // H[k]         : "level" of the cell with label k (altitude + thickness).
  // eliminated[k]: 1 if the cell k is excluded from receiving lava.
  // Both are small per-thread arrays (they live in registers / local memory).
  double H[MOORE_NEIGHBORS];
  unsigned char eliminated[MOORE_NEIGHBORS];

  // The central cell (k = 0) always takes part in the computation. Its level
  // in H[0] is only its ground altitude: its lava thickness h0 is added
  // separately when the average is computed below.
  H[0] = sz0;
  eliminated[0] = 0;

  // Total level of the central cell: ground + lava.
  double central_level = sz0 + h0;

  // ---- Step A: decide which neighbours can receive lava --------------------
  for (int k = 1; k < MOORE_NEIGHBORS; k++)
  {
    // Coordinates of neighbour k.
    int ni = i + Xi[k];
    int nj = j + Xj[k];

    // A neighbour outside the grid cannot receive lava.
    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
    {
      eliminated[k] = 1;
      continue;
    }

    // Position of the neighbour inside the shared-memory tile. It is always
    // inside the tile because this thread is an INNER one (it is at least one
    // cell away from the tile border).
    int ts = (ty + Xi[k]) * blockDim.x + (tx + Xj[k]);

    double sz = Sz_s[ts];   // altitude of the neighbour (from shared memory)
    double hk = Sh_s[ts];   // lava thickness of the neighbour (from shared memory)

    // Altitude used for the neighbour:
    //  - orthogonal neighbours (k < 5): their real altitude;
    //  - diagonal neighbours (k >= 5) are sqrt(2) times farther away, so the
    //    height difference with the centre is divided by sqrt(2):
    //        z = sz0 - (sz0 - sz) / sqrt(2),   1/sqrt(2) = 0.7071067811865475
    double z = (k < VON_NEUMANN_NEIGHBORS)
                   ? sz
                   : sz0 - (sz0 - sz) * 0.7071067811865475;

    double neighbor_level = z + hk;

    // Lava only flows downhill: the neighbour is a candidate only if its level
    // is strictly lower than the central one.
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
  //   avg = (h0 + sum of H[k] of the non-eliminated cells) / (their number)
  //   discard the neighbours whose level H[k] is >= avg (they would be above
  //   the common level, so they cannot receive lava).
  // The loop runs at most 8 times; different cells may need a different number
  // of iterations (more thread divergence).
  double avg;
  int counter;
  unsigned char loop;

  do {
    loop = 0;
    avg = h0;       // the lava thickness of the centre counts once...
    counter = 0;

    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k])
      {
        avg += H[k];  // ...plus the level of every cell still in the game
                      // (for k = 0 this is the altitude of the centre, so the
                      //  centre contributes altitude + thickness in total)
        counter++;
      }

    if (counter)
      avg /= (double)counter;

    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k] && avg <= H[k])
      {
        eliminated[k] = 1;
        loop = 1;       // something changed: recompute the average
      }

  } while (loop);

  // ---- Step C: write the outflows ------------------------------------------
  for (int k = 1; k < MOORE_NEIGHBORS; k++)
  {
    int ni = i + Xi[k];
    int nj = j + Xj[k];

    // Outside the grid: nothing to write (this neighbour was eliminated anyway).
    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
      continue;

    // Same neighbour, same shared-memory position as in step A.
    int ts = (ty + Xi[k]) * blockDim.x + (tx + Xj[k]);
    double sz = Sz_s[ts];
    double hk = Sh_s[ts];

    // Same "effective altitude" as in step A.
    double z = (k < VON_NEUMANN_NEIGHBORS)
                   ? sz
                   : sz0 - (sz0 - sz) * 0.7071067811865475;

    // delta = height difference between the centre and the neighbour;
    // cos_theta = cosine of the slope angle between the two cells:
    //   tan(theta) = delta / w   =>   cos(theta) = w / sqrt(w^2 + delta^2)
    double delta = central_level - (z + hk);
    double cos_theta = w / sqrt(w * w + delta * delta);

    // Lava flows towards neighbour k only if
    //   (1) it was not eliminated, and
    //   (2) the lava thickness exceeds the critical height corrected by the
    //       slope: h0 > hc * cos_theta.
    // The amount sent is rr * (avg - H[k]).
    double out = (!eliminated[k] && h0 > hc * cos_theta)
                     ? rr * (avg - H[k])
                     : 0.0;

    // Store in layer (k - 1) of Sf, at this cell's position.
    Sf[(k - 1) * rows * cols + i * cols + j] = out;
  }
}

// ============================================================================
// KERNEL 3 - massBalance_kernel
// ============================================================================
// Computes the new lava thickness and temperature of every cell:
//   new thickness  = old thickness + lava received from the neighbours
//                                  - lava sent to the neighbours
//   new temperature = weighted average of the temperatures, using the lava
//                     thicknesses as weights (hotter lava mixes with colder).
// The results go into the *_next arrays, NOT in place: other threads are
// still reading the old values of Sh and ST of the neighbours.
// (main() swaps the pointers afterwards, so *_next becomes the current state.)
__global__
void massBalance_kernel(
    int rows,
    int cols,
    const double *Sh,
    const double *ST,
    const double *Sf,
    double *Sh_next,
    double *ST_next,
    const int *Xi,
    const int *Xj)
{
  // ---- Shared-memory tile of the temperatures --------------------------------
  // Same tiling scheme as in outflows_kernel (see the comments there): the block
  // is the INPUT tile, the OUTPUT tile is (blockDim - 2) cells per direction.
  // Only ST is tiled: each cell reads the temperature of its 8 neighbours.
  // Sf is NOT tiled: each value of Sf is read only twice in total (by the cell
  // that owns it and by the neighbour that receives it), so shared memory would
  // bring almost no reuse while costing 8 layers per cell.
  extern __shared__ double S[];
  double *ST_s = S;                      // blockDim.x * blockDim.y doubles

  int ty = threadIdx.y;
  int tx = threadIdx.x;
  int i = blockIdx.y * (blockDim.y - 2) + ty - 1;   // row of this thread's cell
  int j = blockIdx.x * (blockDim.x - 2) + tx - 1;   // column of this thread's cell

  bool in_domain = (i >= 0 && i < rows && j >= 0 && j < cols);

  // Phase 1: every thread (halo included) loads one temperature.
  if (in_domain)
    ST_s[ty * blockDim.x + tx] = ST[i * cols + j];
  __syncthreads();     // all the threads must reach this barrier

  // Phase 2: only the inner threads compute.
  bool inner = (tx >= 1 && tx < blockDim.x - 1 && ty >= 1 && ty < blockDim.y - 1);
  if (!in_domain || !inner)
    return;

  // inflowsIndices[n - 1] = layer of Sf, in the NEIGHBOUR n, that contains the
  // lava that the neighbour sends TOWARDS US. If neighbour n is e.g. above us
  // (label 1, up), it sends lava to us using its "down" outflow (layer 3);
  // so the table pairs opposite directions:
  //   up(0)<->down(3), left(1)<->right(2), up-left(4)<->down-right(6),
  //   down-left(5)<->up-right(7).
  const uint8_t inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};

  double h = Sh[i * cols + j];                // our current thickness (read once)
  double T = ST_s[ty * blockDim.x + tx];      // our current temperature (from the tile)

  // Start from what we already have. T_next accumulates "thickness * temperature"
  // (heat content); it is divided by the final thickness at the end.
  double h_next = h;
  double T_next = h * T;

  for (int n = 1; n < MOORE_NEIGHBORS; n++) {
    int ni = i + Xi[n];
    int nj = j + Xj[n];

    // Neighbours outside the grid do not exist: no inflow, no outflow.
    if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
      continue;

    // Temperature of neighbour n, read from the shared-memory tile (the
    // neighbour is always inside the tile because this thread is an inner one).
    double T_in = ST_s[(ty + Xi[n]) * blockDim.x + (tx + Xj[n])];

    // Lava that neighbour n sends to us (read from the neighbour's cell).
    double h_in = Sf[inflowsIndices[n - 1] * rows * cols + ni * cols + nj];

    // Lava that we send to neighbour n (read from our own cell).
    double h_out = Sf[(n - 1) * rows * cols + i * cols + j];

    h_next += h_in - h_out;
    T_next += (h_in * T_in - h_out * T);   // heat arriving minus heat leaving
  }

  // Cells that end up with lava get the new values; the others are copied
  // unchanged by the else branch below.
  if (h_next > 0.0) {
    T_next /= h_next;                       // heat content -> temperature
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
// KERNEL 4 - temperatureDrop_kernel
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
// KERNEL 5 - boundaryConditions_kernel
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
// KERNEL 6 - reduceSum_kernel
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

  // Grid for the TILED kernels (outflows, massBalance): the block is the input
  // tile (output tile + halo), so each block produces only (block - 2) cells per
  // direction and more blocks are needed to cover the domain.
  dim3 grid_size_tiled(ceil(sciara->domain->cols / (float)(block_size.x - 2)),
                       ceil(sciara->domain->rows / (float)(block_size.y - 2)), 1);

  // Dynamic shared memory per block (bytes):
  //   outflows_kernel   : Sz tile + Sh tile  = 2 arrays of blockDim.x*blockDim.y doubles
  //   massBalance_kernel: ST tile            = 1 array  of blockDim.x*blockDim.y doubles
  size_t shmem_outflows    = 2 * block_size.x * block_size.y * sizeof(double);
  size_t shmem_massBalance = 1 * block_size.x * block_size.y * sizeof(double);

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

    // 2) Outflows: one thread per cell. Kernels launched on the same (default)
    //    stream execute in order, so no explicit synchronisation is needed
    //    between consecutive kernels.
    outflows_kernel<<<grid_size_tiled, block_size, shmem_outflows>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sh,
        sciara->substates->Sz,
        sciara->substates->ST,
        sciara->substates->Sf,
        sciara->X->Xi,
        sciara->X->Xj,
        sciara->parameters->a, sciara->parameters->b,
        sciara->parameters->c, sciara->parameters->d,
        sciara->parameters->Pc);

    // 3) Mass balance: reads Sh/ST/Sf and writes Sh_next/ST_next.
    massBalance_kernel<<<grid_size_tiled, block_size, shmem_massBalance>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Sf,
        sciara->substates->Sh_next,
        sciara->substates->ST_next,
        sciara->X->Xi,
        sciara->X->Xj);

    // The new state is in *_next: swap the pointers so that Sh/ST point to it
    // (a pointer swap is free; copying 195k doubles would not be).
    swap(sciara->substates->Sh, sciara->substates->Sh_next);
    swap(sciara->substates->ST, sciara->substates->ST_next);

    // 4) Cooling and solidification (in place).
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

    // 5) Boundary conditions (in place).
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

    // 6) Global reduction, only every 'reduceInterval' steps (it is expensive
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
