// allreduce_latency.c: WHAT ONE GLOBAL SUM COSTS ON THE NODE, WITH NO MODEL AROUND IT (2026-12-26; first used in Agate
// job 11222823). The ranks are lined up by a barrier, then one call is timed, many times over; for each call the
// time of the slowest rank is kept (the call is over for the run when it is over for every rank). Printed: the
// median, mean, 90th and 99th percentile and largest of those times, the share over 100 us, and the mean of the
// same call made back to back without the barrier.
//   mpicc -O2 -o allreduce_latency allreduce_latency.c
//   srun -n <ranks> ./allreduce_latency [calls, default 20000]
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static int cmp(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static void one(const char* name, const int what, const int calls, const int me, const int n) {
  double* t   = malloc(sizeof(double) * calls);
  double* tm  = malloc(sizeof(double) * calls);
  double  in[4] = {me, 1, 2, 3}, out[4];
  for (int i = 0; i < 1000; i++) {   // warm up
    if (what == 0) MPI_Allreduce(in, out, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    else if (what == 1) MPI_Allreduce(in, out, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    else MPI_Barrier(MPI_COMM_WORLD);
  }
  for (int i = 0; i < calls; i++) {
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();
    if (what == 0) MPI_Allreduce(in, out, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    else if (what == 1) MPI_Allreduce(in, out, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    else MPI_Barrier(MPI_COMM_WORLD);
    t[i] = MPI_Wtime() - t0;
  }
  MPI_Reduce(t, tm, calls, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);
  const double b0 = MPI_Wtime();
  for (int i = 0; i < calls; i++) {
    if (what == 0) MPI_Allreduce(in, out, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    else if (what == 1) MPI_Allreduce(in, out, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    else MPI_Barrier(MPI_COMM_WORLD);
  }
  double back = (MPI_Wtime() - b0) / calls, back_max;
  MPI_Reduce(&back, &back_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if (me == 0) {
    double sum = 0.0;
    int    over = 0;
    for (int i = 0; i < calls; i++) { sum += tm[i]; over += tm[i] > 100e-6; }
    qsort(tm, calls, sizeof(double), cmp);
    printf("LATENCY ranks=%d call=%s calls=%d median_us=%.2f mean_us=%.2f p90_us=%.2f p99_us=%.2f max_us=%.1f over_100us=%d "
           "back_to_back_mean_us=%.2f\n",
           n, name, calls, 1e6 * tm[calls / 2], 1e6 * sum / calls, 1e6 * tm[(int)(0.9 * calls)], 1e6 * tm[(int)(0.99 * calls)],
           1e6 * tm[calls - 1], over, 1e6 * back_max);
  }
  free(t);
  free(tm);
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int me, n;
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &n);
  const int calls = argc > 1 ? atoi(argv[1]) : 20000;
  one("allreduce_1_max", 0, calls, me, n);
  one("allreduce_4_sum", 1, calls, me, n);
  one("barrier", 2, calls, me, n);
  MPI_Finalize();
  return 0;
}
