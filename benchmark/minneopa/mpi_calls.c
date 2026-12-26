// mpi_calls.c: EVERY MPI CALL A RUN MAKES, BY WHERE IT IS MADE, WITH ITS CLOCK (2026-12-26; first used in Agate job 11222823).
//
// A PMPI interposer, loaded with LD_PRELOAD in front of MPICH's libmpi.so; it changes nothing the model computes.
// For each call of a collective (Allreduce, Barrier, Bcast, gathers, scatters, ...) it writes one record: the
// clock at entry and at exit (CLOCK_MONOTONIC, one clock for every rank of a node), the communicator, the call's
// number on that communicator, and its call site (the stack, from backtrace()). Records on the same communicator
// with the same number are the same collective on every rank, so mpi_calls_report.py can tell, for each one,
// when the LAST rank arrived: the time a rank spends in the call before that is waiting for the others (load
// imbalance, or a rank the node did not run), the time after it is the collective's own cost.
// Point-to-point calls (Isend, Irecv, Recv, Wait*, Start*) are counted and timed by call site, not one by one.
//
//   mpicc -O2 -shared -fPIC -o libmpi_calls.so mpi_calls.c -ldl
//   MPICALLS_OUT=<dir>/<stem> srun ... env LD_PRELOAD=<path>/libmpi_calls.so wtm.x ...
//     -> <dir>/<stem>.r<rank>.calls (binary records) and <dir>/<stem>.r<rank>.sites (text: one line a call site)
//
// The stack is taken on every call; on the Minneopa run that is some 10^5 calls a rank at a few microseconds each.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum Kind {
  K_ALLREDUCE, K_IALLREDUCE, K_REDUCE, K_BARRIER, K_BCAST, K_GATHER, K_GATHERV, K_SCATTER, K_SCATTERV, K_ALLGATHER,
  K_ALLGATHERV, K_ALLTOALL, K_ALLTOALLV, K_SCAN, K_EXSCAN, K_NEIGHBOR,
  K_COLLECTIVES,   // below: point to point and completion
  K_SEND = K_COLLECTIVES, K_ISEND, K_RECV, K_IRECV, K_WAIT, K_WAITALL, K_WAITANY, K_WAITSOME, K_START, K_STARTALL, K_TEST,
  K_PROBE, K_NKIND
};
static const char* kind_name[K_NKIND] = {
    "Allreduce", "Iallreduce", "Reduce", "Barrier", "Bcast", "Gather", "Gatherv", "Scatter", "Scatterv", "Allgather",
    "Allgatherv", "Alltoall", "Alltoallv", "Scan", "Exscan", "Neighbor",
    "Send", "Isend", "Recv", "Irecv", "Wait", "Waitall", "Waitany", "Waitsome", "Start", "Startall", "Test", "Probe"};

#define DEPTH 14
#define NSITE 8192
typedef struct {
  uint64_t hash;
  int      kind, nframe;
  void*    frame[DEPTH];
  double   count, seconds, bytes;
} Site;
typedef struct {   // 40 bytes; mpi_calls_report.py reads it as <d d q i I i i>
  double   t_in, t_out;
  int64_t  comm;
  int32_t  site;
  uint32_t seq;
  int32_t  bytes, pad;
} Record;

static Site*    sites;
static int      nsite;
static Record*  rec;
static size_t   nrec, caprec;
static int      me = -1, active;
#define NCOMM 256
static int64_t  comm_key[NCOMM];
static uint32_t comm_seq[NCOMM];
static int      ncomm;

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int site_of(const int kind) {
  void* f[DEPTH + 2];
  int   n = backtrace(f, DEPTH + 2);
  // f[0] is site_of, f[1] the wrapper: the stack starts at the caller of MPI_*
  n -= 2;
  if (n < 0) n = 0;
  uint64_t h = 1469598103934665603ull ^ (uint64_t)kind;
  for (int i = 0; i < n; i++) { h ^= (uint64_t)(uintptr_t)f[i + 2]; h *= 1099511628211ull; }
  uint64_t slot = h % NSITE;
  for (int probe = 0; probe < NSITE; probe++, slot = (slot + 1) % NSITE) {
    Site* s = &sites[slot];
    if (s->nframe == 0 && s->hash == 0) {
      s->hash = h; s->kind = kind; s->nframe = n > 0 ? n : 1;
      for (int i = 0; i < n; i++) s->frame[i] = f[i + 2];
      nsite++;
      return (int)slot;
    }
    if (s->hash == h && s->kind == kind) return (int)slot;
  }
  return -1;
}

static int comm_index(const MPI_Comm c) {
  const int64_t key = (int64_t)(intptr_t)c;   // MPICH: an int handle; elsewhere a pointer
  for (int i = 0; i < ncomm; i++) if (comm_key[i] == key) return i;
  if (ncomm < NCOMM) { comm_key[ncomm] = key; comm_seq[ncomm] = 0; return ncomm++; }
  return NCOMM - 1;
}

static int type_bytes(const MPI_Datatype t, const int n) {
  int sz = 0;
  if (t != MPI_DATATYPE_NULL) PMPI_Type_size(t, &sz);
  return sz * n;
}

static void setup(void) {
  sites = calloc(NSITE, sizeof(Site));
  caprec = 1 << 20;
  rec = malloc(caprec * sizeof(Record));
  void* f[4];
  backtrace(f, 4);   // load the unwinder before the first timed call
  PMPI_Comm_rank(MPI_COMM_WORLD, &me);
  active = 1;
}

// A collective: one record, and the site's sums.
#define COLL_BEGIN(KIND, COMM, BYTES)                         \
  const int    k_ = (KIND);                                   \
  const int    s_ = active ? site_of(k_) : -1;                \
  const int    ci_ = active ? comm_index(COMM) : 0;           \
  const int    b_ = (BYTES);                                  \
  const double t0_ = now();
#define COLL_END()                                                                                  \
  const double t1_ = now();                                                                         \
  if (active && s_ >= 0) {                                                                          \
    sites[s_].count += 1.0; sites[s_].seconds += t1_ - t0_; sites[s_].bytes += b_;                  \
    if (nrec == caprec) { caprec *= 2; rec = realloc(rec, caprec * sizeof(Record)); }               \
    rec[nrec++] = (Record){t0_, t1_, comm_key[ci_], s_, comm_seq[ci_]++, b_, 0};                      \
  }
// Point to point: the site's sums only.
#define P2P_BEGIN(KIND, BYTES)                         \
  const int    s_ = active ? site_of(KIND) : -1;       \
  const int    b_ = (BYTES);                           \
  const double t0_ = now();
#define P2P_END()                                                                               \
  if (active && s_ >= 0) { sites[s_].count += 1.0; sites[s_].seconds += now() - t0_; sites[s_].bytes += b_; }

int MPI_Init(int* argc, char*** argv) { int r = PMPI_Init(argc, argv); setup(); return r; }
int MPI_Init_thread(int* argc, char*** argv, int req, int* prov) { int r = PMPI_Init_thread(argc, argv, req, prov); setup(); return r; }

int MPI_Finalize(void) {
  active = 0;
  const char* out = getenv("MPICALLS_OUT");
  if (out && me >= 0) {
    char path[4096];
    snprintf(path, sizeof path, "%s.r%d.calls", out, me);
    FILE* f = fopen(path, "wb");
    if (f) { fwrite(rec, sizeof(Record), nrec, f); fclose(f); }
    snprintf(path, sizeof path, "%s.r%d.sites", out, me);
    f = fopen(path, "w");
    if (f) {
      for (int i = 0; i < NSITE; i++) {
        const Site* s = &sites[i];
        if (s->nframe == 0) continue;
        fprintf(f, "%d %s %.0f %.9f %.0f", i, kind_name[s->kind], s->count, s->seconds, s->bytes);
        for (int j = 0; j < s->nframe; j++) {
          Dl_info d;
          if (s->frame[j] && dladdr(s->frame[j], &d) && d.dli_fname) {
            // file@address@load base; the report takes the address itself for an executable that is not PIE and
            // the address less the base for a library. Less 1: the call, not the return.
            fprintf(f, " %s@0x%lx@0x%lx", d.dli_fname, (unsigned long)((uintptr_t)s->frame[j] - 1),
                    (unsigned long)(uintptr_t)d.dli_fbase);
          } else fprintf(f, " ?@%p", s->frame[j]);
        }
        fprintf(f, "\n");
      }
      fclose(f);
    }
  }
  return PMPI_Finalize();
}

// ---- collectives ----
int MPI_Allreduce(const void* sb, void* rb, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
  COLL_BEGIN(K_ALLREDUCE, c, type_bytes(t, n)); int r = PMPI_Allreduce(sb, rb, n, t, op, c); COLL_END(); return r;
}
#if MPI_VERSION >= 4
int MPI_Allreduce_c(const void* sb, void* rb, MPI_Count n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
  COLL_BEGIN(K_ALLREDUCE, c, type_bytes(t, (int)n)); int r = PMPI_Allreduce_c(sb, rb, n, t, op, c); COLL_END(); return r;
}
#endif
int MPI_Iallreduce(const void* sb, void* rb, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c, MPI_Request* q) {
  COLL_BEGIN(K_IALLREDUCE, c, type_bytes(t, n)); int r = PMPI_Iallreduce(sb, rb, n, t, op, c, q); COLL_END(); return r;
}
int MPI_Reduce(const void* sb, void* rb, int n, MPI_Datatype t, MPI_Op op, int root, MPI_Comm c) {
  COLL_BEGIN(K_REDUCE, c, type_bytes(t, n)); int r = PMPI_Reduce(sb, rb, n, t, op, root, c); COLL_END(); return r;
}
int MPI_Barrier(MPI_Comm c) { COLL_BEGIN(K_BARRIER, c, 0); int r = PMPI_Barrier(c); COLL_END(); return r; }
int MPI_Bcast(void* b, int n, MPI_Datatype t, int root, MPI_Comm c) {
  COLL_BEGIN(K_BCAST, c, type_bytes(t, n)); int r = PMPI_Bcast(b, n, t, root, c); COLL_END(); return r;
}
int MPI_Gather(const void* sb, int sn, MPI_Datatype st, void* rb, int rn, MPI_Datatype rt, int root, MPI_Comm c) {
  COLL_BEGIN(K_GATHER, c, type_bytes(st, sn)); int r = PMPI_Gather(sb, sn, st, rb, rn, rt, root, c); COLL_END(); return r;
}
int MPI_Gatherv(const void* sb, int sn, MPI_Datatype st, void* rb, const int* rn, const int* d, MPI_Datatype rt, int root, MPI_Comm c) {
  COLL_BEGIN(K_GATHERV, c, type_bytes(st, sn)); int r = PMPI_Gatherv(sb, sn, st, rb, rn, d, rt, root, c); COLL_END(); return r;
}
int MPI_Scatter(const void* sb, int sn, MPI_Datatype st, void* rb, int rn, MPI_Datatype rt, int root, MPI_Comm c) {
  COLL_BEGIN(K_SCATTER, c, type_bytes(rt, rn)); int r = PMPI_Scatter(sb, sn, st, rb, rn, rt, root, c); COLL_END(); return r;
}
int MPI_Scatterv(const void* sb, const int* sn, const int* d, MPI_Datatype st, void* rb, int rn, MPI_Datatype rt, int root, MPI_Comm c) {
  COLL_BEGIN(K_SCATTERV, c, type_bytes(rt, rn)); int r = PMPI_Scatterv(sb, sn, d, st, rb, rn, rt, root, c); COLL_END(); return r;
}
int MPI_Allgather(const void* sb, int sn, MPI_Datatype st, void* rb, int rn, MPI_Datatype rt, MPI_Comm c) {
  COLL_BEGIN(K_ALLGATHER, c, type_bytes(st, sn)); int r = PMPI_Allgather(sb, sn, st, rb, rn, rt, c); COLL_END(); return r;
}
int MPI_Allgatherv(const void* sb, int sn, MPI_Datatype st, void* rb, const int* rn, const int* d, MPI_Datatype rt, MPI_Comm c) {
  COLL_BEGIN(K_ALLGATHERV, c, type_bytes(st, sn)); int r = PMPI_Allgatherv(sb, sn, st, rb, rn, d, rt, c); COLL_END(); return r;
}
int MPI_Alltoall(const void* sb, int sn, MPI_Datatype st, void* rb, int rn, MPI_Datatype rt, MPI_Comm c) {
  COLL_BEGIN(K_ALLTOALL, c, type_bytes(st, sn)); int r = PMPI_Alltoall(sb, sn, st, rb, rn, rt, c); COLL_END(); return r;
}
int MPI_Alltoallv(const void* sb, const int* sn, const int* sd, MPI_Datatype st, void* rb, const int* rn, const int* rd, MPI_Datatype rt, MPI_Comm c) {
  COLL_BEGIN(K_ALLTOALLV, c, 0); int r = PMPI_Alltoallv(sb, sn, sd, st, rb, rn, rd, rt, c); COLL_END(); return r;
}
int MPI_Scan(const void* sb, void* rb, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
  COLL_BEGIN(K_SCAN, c, type_bytes(t, n)); int r = PMPI_Scan(sb, rb, n, t, op, c); COLL_END(); return r;
}
int MPI_Exscan(const void* sb, void* rb, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
  COLL_BEGIN(K_EXSCAN, c, type_bytes(t, n)); int r = PMPI_Exscan(sb, rb, n, t, op, c); COLL_END(); return r;
}
int MPI_Neighbor_alltoallv(const void* sb, const int* sn, const int* sd, MPI_Datatype st, void* rb, const int* rn, const int* rd, MPI_Datatype rt, MPI_Comm c) {
  COLL_BEGIN(K_NEIGHBOR, c, 0); int r = PMPI_Neighbor_alltoallv(sb, sn, sd, st, rb, rn, rd, rt, c); COLL_END(); return r;
}
int MPI_Ineighbor_alltoallv(const void* sb, const int* sn, const int* sd, MPI_Datatype st, void* rb, const int* rn, const int* rd, MPI_Datatype rt, MPI_Comm c, MPI_Request* q) {
  COLL_BEGIN(K_NEIGHBOR, c, 0); int r = PMPI_Ineighbor_alltoallv(sb, sn, sd, st, rb, rn, rd, rt, c, q); COLL_END(); return r;
}

// ---- point to point and completion ----
int MPI_Send(const void* b, int n, MPI_Datatype t, int d, int tag, MPI_Comm c) {
  P2P_BEGIN(K_SEND, type_bytes(t, n)); int r = PMPI_Send(b, n, t, d, tag, c); P2P_END(); return r;
}
int MPI_Isend(const void* b, int n, MPI_Datatype t, int d, int tag, MPI_Comm c, MPI_Request* q) {
  P2P_BEGIN(K_ISEND, type_bytes(t, n)); int r = PMPI_Isend(b, n, t, d, tag, c, q); P2P_END(); return r;
}
int MPI_Recv(void* b, int n, MPI_Datatype t, int s, int tag, MPI_Comm c, MPI_Status* st) {
  P2P_BEGIN(K_RECV, type_bytes(t, n)); int r = PMPI_Recv(b, n, t, s, tag, c, st); P2P_END(); return r;
}
int MPI_Irecv(void* b, int n, MPI_Datatype t, int s, int tag, MPI_Comm c, MPI_Request* q) {
  P2P_BEGIN(K_IRECV, type_bytes(t, n)); int r = PMPI_Irecv(b, n, t, s, tag, c, q); P2P_END(); return r;
}
int MPI_Wait(MPI_Request* q, MPI_Status* st) { P2P_BEGIN(K_WAIT, 0); int r = PMPI_Wait(q, st); P2P_END(); return r; }
int MPI_Waitall(int n, MPI_Request q[], MPI_Status st[]) { P2P_BEGIN(K_WAITALL, 0); int r = PMPI_Waitall(n, q, st); P2P_END(); return r; }
int MPI_Waitany(int n, MPI_Request q[], int* i, MPI_Status* st) { P2P_BEGIN(K_WAITANY, 0); int r = PMPI_Waitany(n, q, i, st); P2P_END(); return r; }
int MPI_Waitsome(int n, MPI_Request q[], int* o, int i[], MPI_Status st[]) { P2P_BEGIN(K_WAITSOME, 0); int r = PMPI_Waitsome(n, q, o, i, st); P2P_END(); return r; }
int MPI_Start(MPI_Request* q) { P2P_BEGIN(K_START, 0); int r = PMPI_Start(q); P2P_END(); return r; }
int MPI_Startall(int n, MPI_Request q[]) { P2P_BEGIN(K_STARTALL, 0); int r = PMPI_Startall(n, q); P2P_END(); return r; }
int MPI_Test(MPI_Request* q, int* fl, MPI_Status* st) { P2P_BEGIN(K_TEST, 0); int r = PMPI_Test(q, fl, st); P2P_END(); return r; }
int MPI_Testall(int n, MPI_Request q[], int* fl, MPI_Status st[]) { P2P_BEGIN(K_TEST, 0); int r = PMPI_Testall(n, q, fl, st); P2P_END(); return r; }
int MPI_Iprobe(int s, int tag, MPI_Comm c, int* fl, MPI_Status* st) { P2P_BEGIN(K_PROBE, 0); int r = PMPI_Iprobe(s, tag, c, fl, st); P2P_END(); return r; }
int MPI_Probe(int s, int tag, MPI_Comm c, MPI_Status* st) { P2P_BEGIN(K_PROBE, 0); int r = PMPI_Probe(s, tag, c, st); P2P_END(); return r; }
