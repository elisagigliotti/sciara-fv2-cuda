#include "Sciara.h"
#include "io.h"
#include "util.hpp"

// ----------------------------------------------------------------------------
// I/O parameters used to index argv[]
// ----------------------------------------------------------------------------
#define INPUT_PATH_ID          1
#define OUTPUT_PATH_ID         2
#define MAX_STEPS_ID           3
#define REDUCE_INTERVL_ID      4
#define THICKNESS_THRESHOLD_ID 5

// ----------------------------------------------------------------------------
// Read/Write access macros linearizing single/multy layer buffer 2D indices
// ----------------------------------------------------------------------------
#define SET(M, columns, i, j, value) ((M)[(((i) * (columns)) + (j))] = (value))
#define GET(M, columns, i, j) (M[(((i) * (columns)) + (j))])
#define BUF_SET(M, rows, columns, n, i, j, value) ( (M)[( ((n)*(rows)*(columns)) + ((i)*(columns)) + (j) )] = (value) )
#define BUF_GET(M, rows, columns, n, i, j) ( M[( ((n)*(rows)*(columns)) + ((i)*(columns)) + (j) )] )

// ----------------------------------------------------------------------------
// computing kernels, aka elementary processes in the XCA terminology
// ----------------------------------------------------------------------------
double emitLava(Sciara *sciara) {
  int i, j;
  double thick = 0.0, emitted = 0.0;

  for (size_t k = 0; k < sciara->simulation->vent.size(); k++) {
    i = sciara->simulation->vent[k].y();
    j = sciara->simulation->vent[k].x();
    thick = sciara->simulation->vent[k].thickness(sciara->simulation->elapsed_time, sciara->parameters->Pclock, sciara->simulation->emission_time, sciara->parameters->Pac);
    SET(sciara->substates->Sh_next, sciara->domain->cols, i, j, GET(sciara->substates->Sh, sciara->domain->cols, i, j) + thick);
    SET(sciara->substates->ST_next, sciara->domain->cols, i, j, sciara->parameters->PTvent);
    emitted += thick;
  }
  return emitted;
}

void computeOutflows( int i, int j, Sciara *sciara) {
  bool eliminated[MOORE_NEIGHBORS];
  double z[MOORE_NEIGHBORS];
  double h[MOORE_NEIGHBORS];
  double H[MOORE_NEIGHBORS];
  double theta[MOORE_NEIGHBORS];
  double w[MOORE_NEIGHBORS];  // Distances between central and adjecent cells
  double Pr[MOORE_NEIGHBORS]; // Relaiation rate arraj
  double f[MOORE_NEIGHBORS];
  bool loop;
  int counter;
  double sz0, sz, T, avg, rr, hc;

  if (GET(sciara->substates->Sh, sciara->domain->cols, i, j) <= 0)
    return;

  T = GET(sciara->substates->ST, sciara->domain->cols, i, j);
  rr = pow(10, sciara->parameters->a + sciara->parameters->b * T);
  hc = pow(10, sciara->parameters->c + sciara->parameters->d * T);

  for (int k = 0; k < MOORE_NEIGHBORS; k++)
  {
    sz0 = GET(sciara->substates->Sz, sciara->domain->cols, i, j);
    sz = GET(sciara->substates->Sz, sciara->domain->cols, i + sciara->X->Xi[k], j + sciara->X->Xj[k]);
    h[k] = GET(sciara->substates->Sh, sciara->domain->cols, i + sciara->X->Xi[k], j + sciara->X->Xj[k]);
    w[k] = sciara->parameters->Pc;
    Pr[k] = rr;

    if (k < VON_NEUMANN_NEIGHBORS)
      z[k] = sz;
    else
      z[k] = sz0 - (sz0 - sz) / sqrt(2.0);
  }

  H[0] = z[0];
  theta[0] = 0;
  eliminated[0] = false;
  for (int k = 1; k < MOORE_NEIGHBORS; k++)
    if (z[0] + h[0] > z[k] + h[k])
    {
      H[k] = z[k] + h[k];
      theta[k] = atan(((z[0] + h[0]) - (z[k] + h[k])) / w[k]);
      eliminated[k] = false;
    }
    else
    {
      // H[k] = 0;
      // theta[k] = 0;
      eliminated[k] = true;
    }

  do
  {
    loop = false;
    avg = h[0];
    counter = 0;
    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k])
      {
        avg += H[k];
        counter++;
      }
    if (counter != 0)
      avg = avg / double(counter);
    for (int k = 0; k < MOORE_NEIGHBORS; k++)
      if (!eliminated[k] && avg <= H[k])
      {
        eliminated[k] = true;
        loop = true;
      }
  } while (loop);

  for (int k = 1; k < MOORE_NEIGHBORS; k++)
    if (!eliminated[k] && h[0] > hc * cos(theta[k]))
      BUF_SET(sciara->substates->Mf, sciara->domain->rows, sciara->domain->cols, k - 1, i, j, Pr[k] * (avg - H[k]));
    else
      BUF_SET(sciara->substates->Mf, sciara->domain->rows, sciara->domain->cols, k - 1, i, j, 0.0);
}

void massBalance(int i, int j, Sciara *sciara) {
  const int inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};
  double inFlow;
  double outFlow;
  double neigh_t;
  double initial_h = GET(sciara->substates->Sh, sciara->domain->cols, i, j);
  double initial_t = GET(sciara->substates->ST, sciara->domain->cols, i, j);
  double h_next = initial_h;
  double t_next = initial_h * initial_t;

  for (int n = 1; n < MOORE_NEIGHBORS; n++)
  {
    neigh_t = GET(sciara->substates->ST, sciara->domain->cols, i + sciara->X->Xi[n], j + sciara->X->Xj[n]);
    inFlow = BUF_GET(sciara->substates->Mf, sciara->domain->rows, sciara->domain->cols, inflowsIndices[n - 1], i + sciara->X->Xi[n], j + sciara->X->Xj[n]);

    outFlow = BUF_GET(sciara->substates->Mf, sciara->domain->rows, sciara->domain->cols, n - 1, i, j);

    h_next += inFlow - outFlow;
    t_next += (inFlow * neigh_t - outFlow * initial_t);
  }

  if (h_next > 0)
  {
    t_next /= h_next;
    SET(sciara->substates->ST_next, sciara->domain->cols, i, j, t_next);
    SET(sciara->substates->Sh_next, sciara->domain->cols, i, j, h_next);
  }
}

void computeNewTemperatureAndSolidification(int i, int j, Sciara *sciara) {
  double nT, aus;
  double z = GET(sciara->substates->Sz, sciara->domain->cols, i, j);
  double h = GET(sciara->substates->Sh, sciara->domain->cols, i, j);
  double T = GET(sciara->substates->ST, sciara->domain->cols, i, j);

  if (h > 0 && GET(sciara->substates->Mb, sciara->domain->cols, i, j) == false)
  {
    aus = 1.0 + (3 * pow(T, 3.0) * sciara->parameters->Pepsilon * sciara->parameters->Psigma * sciara->parameters->Pclock * sciara->parameters->Pcool) / (sciara->parameters->Prho * sciara->parameters->Pcv * h * sciara->parameters->Pac);
    nT = T / pow(aus, 1.0 / 3.0);

    if (nT > sciara->parameters->PTsol) // no solidification
      SET(sciara->substates->ST_next, sciara->domain->cols, i, j, nT);
    else // solidification
    {
      SET(sciara->substates->Sz_next, sciara->domain->cols, i, j, z + h);
      SET(sciara->substates->Sh_next, sciara->domain->cols, i, j, 0.0);
      SET(sciara->substates->ST_next, sciara->domain->cols, i, j, sciara->parameters->PTsol);
      SET(sciara->substates->Mhs, sciara->domain->cols, i, j, GET(sciara->substates->Mhs, sciara->domain->cols, i, j) + h);
    }
  }
}

void boundaryConditions(int i, int j, Sciara *sciara) {
  if (GET(sciara->substates->Mb, sciara->domain->cols, i, j)) {
    SET(sciara->substates->Sh_next, sciara->domain->cols, i, j, 0.0);
    SET(sciara->substates->ST_next, sciara->domain->cols, i, j, 0.0);
  }
}

double reduceAdd(int r, int c, double *buffer) {
  double sum = 0.0;
  for (int i = 0; i < r; i++)
    for (int j = 0; j < c; j++)
      sum += GET(buffer, c, i, j);
  return sum;
}

// ----------------------------------------------------------------------------
// Function main()
// ----------------------------------------------------------------------------
int main(int argc, char **argv)
{
  Sciara *sciara;
  init(sciara);

  // Input data
  int max_steps = atoi(argv[MAX_STEPS_ID]);
  loadConfiguration(argv[INPUT_PATH_ID], sciara);

  // Domain boundaries and neighborhood
  int i_start = 0, i_end = sciara->domain->rows; // [i_start,i_end[: kernels application range along the rows
  int j_start = 0, j_end = sciara->domain->cols; // [j_start,j_end[: kernels application range along the cols

  // avoid out-of-bounds neighbor accesses: run kernels on internal cells when possible
  if (sciara->domain->rows > 2 && sciara->domain->cols > 2) {
    i_start = 1;
    i_end = sciara->domain->rows - 1;
    j_start = 1;
    j_end = sciara->domain->cols - 1;
  }

  // simulation initialization and loop
  double total_current_lava = -1;
  simulationInitialize(sciara);

  util::Timer cl_timer;

  int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
  double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);
  while ((max_steps > 0 && sciara->simulation->step < max_steps) || (sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration) || (total_current_lava == -1 || total_current_lava > thickness_threshold))
  {
    sciara->simulation->elapsed_time += sciara->parameters->Pclock;
    sciara->simulation->step++;

    // emitLava function (DO NOT PARALLELIZE IT) and update the Sh and ST state variables
    double emitted_sum = emitLava(sciara);
    memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
    memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

    // Apply the computeOutflows kernel to the whole domain
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        computeOutflows(i, j, sciara);

    // Apply the massBalance mass balance kernel to the whole domain and update the Sh and ST state variables
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        massBalance(i, j, sciara);
    memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
    memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

    // Apply the computeNewTemperatureAndSolidification kernel to the whole domain
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        computeNewTemperatureAndSolidification(i, j, sciara);
    memcpy(sciara->substates->Sz, sciara->substates->Sz_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
    memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
    memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

    // Apply the boundaryConditions kernel to the whole domain and update the Sh and ST state variables
    // NOTE that for the Mt Etna's 2006 simulation you can simply comment it since the flow does not reach the boundary!
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        boundaryConditions(i, j, sciara);
    memcpy(sciara->substates->Sh, sciara->substates->Sh_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);
    memcpy(sciara->substates->ST, sciara->substates->ST_next, sizeof(double) * sciara->domain->rows * sciara->domain->cols);

    // Global reduction
    if (sciara->simulation->step % reduceInterval == 0)
      total_current_lava = reduceAdd(sciara->domain->rows, sciara->domain->cols, sciara->substates->Sh);
  }

  double cl_time = static_cast<double>(cl_timer.getTimeMilliseconds()) / 1000.0;
  printf("Step %d\n", sciara->simulation->step);
  printf("Elapsed time [s]: %lf\n", cl_time);
  printf("Emitted lava [m]: %lf\n", sciara->simulation->total_emitted_lava);
  printf("Current lava [m]: %lf\n", total_current_lava);

  printf("Saving output to %s...\n", argv[OUTPUT_PATH_ID]);
  saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

  printf("Releasing memory...\n");
  finalize(sciara);

  return 0;
}
