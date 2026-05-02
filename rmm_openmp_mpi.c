/*
============================================================================
Filename    : rmm_openmp_mpi.c
Author      : Guillaume Lepin & Neha Chakraborty
SCIPER		: 381189 & 373384
============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include "utility.h"
#include <mpi.h>
#include <omp.h>

#define BLOCK 16
#define BLOCKAB (BLOCK * 2)   /* input-matrix tile size: 2 rows of A per row of C */


int main(int argc, char *argv[]) {

    if(argc != 6) {
        printf("Usage: %s <M> <N> <K> <0|1> <nthreads>\n", argv[0]);
        return 1;
    }

    /* Step 1: Read the values of M, N and K from the command line arguments. */
    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int debug = atoi(argv[4]);
    int nthreads = atoi(argv[5]);

    /* Get the number of processes */
    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if(M % 2 != 0 || N % 2 != 0 || K % 2 != 0) {
        if(rank == 0) printf("M, N and K must be even\n");
        MPI_Finalize();
        return 1;
    }

    omp_set_num_threads(nthreads);

    int rows_min = (M + nprocs - 1) / nprocs;
    int rows_blk = (rows_min + BLOCKAB - 1) / BLOCKAB;
    int n_rows   = rows_blk * BLOCKAB;

    int n_blocks = (N + BLOCK - 1) / BLOCK;
    int N_pad    = n_blocks * BLOCK;

    int k_groups = (K + BLOCKAB - 1) / BLOCKAB;
    int K_pad    = k_groups * BLOCKAB;

    int rowsC = n_rows / 2;
    int colsC = K_pad / 2;
    int slab  = rowsC * colsC;          /* per-rank gather chunk size */

    /* Step 2: Generates and initializes matrices A and B with random values. */
    int *flatA = NULL;
    int *flatB = NULL;
    int *flatC = NULL;

    if (rank == 0) {
        /* Step 2: Generates and initializes matrices A and B with random values. */
        int *matA[M];
        int *matB[N];
        int *matC[M/2];

        init_mat(matA, M, N, 0);
        init_mat(matB, N, K, 1);
        init_mat(matC, M/2, K/2, -1);

        if(debug) {
            display_matrix(matA, M, N, "A");
            display_matrix(matB, N, K, "B");
        }

        flatA = calloc((size_t)nprocs * n_rows * N_pad, sizeof(int));
        #pragma omp parallel for
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                flatA[i * N_pad + j] = matA[i][j];

        flatB = calloc((size_t)N_pad * K_pad, sizeof(int));
        #pragma omp parallel for
        for (int i = 0; i < N; i++)
            for (int j = 0; j < K; j++)
                flatB[i * K_pad + j] = matB[i][j];

        flatC = calloc((size_t)nprocs * slab, sizeof(int));

        /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
        /* Parallelize and optimize this part only! */
        printf("Starting Computation...\n");
        set_clock();
    } else {
        flatB = malloc((size_t)N_pad * K_pad * sizeof(int));
    }

    /* Per-rank slabs — allocated by every rank just before the comms. */
    int *chunk_A = calloc((size_t)n_rows * N_pad, sizeof(int));
    int *chunk_C = calloc((size_t)slab, sizeof(int));

    /* Distribute B (broadcast) and A (scatter rows). */
    MPI_Bcast(flatB, N_pad * K_pad, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(flatA,   n_rows * N_pad, MPI_INT,
                chunk_A, n_rows * N_pad, MPI_INT,
                0, MPI_COMM_WORLD);

    /* Tile counts hoisted out of the kernel for clarity.
       row/col tiles index into BLOCKAB-sized blocks of A and B (the kernel
       processes two A rows and two B cols per output element). */
    int row_tiles = n_rows / BLOCKAB;
    int col_tiles = K_pad / BLOCKAB;
    int inner_tiles = N_pad / BLOCK;

    /* Tiled, register-blocked RMM. The regs[] array lets the compiler hold
       all BLOCK column accumulators in registers and reuse aL/aR across
       BLOCK jj-values. OpenMP parallelizes over (bi, bj): each output tile
       is independent, so threads never collide on chunk_C writes. */
    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < row_tiles; i++) {
            for (int j = 0; j < col_tiles; j++) {
                for (int k = 0; k < inner_tiles; k++) {
                    for (int l = 0; l < BLOCK; l++) {
                        int results[BLOCK] = {0};
                        for (int m = 0; m < BLOCK; m++) {
                            int A0 = chunk_A[(i*BLOCKAB + l*2    )*N_pad + (k*BLOCK + m)];
                            int A1 = chunk_A[(i*BLOCKAB + l*2 + 1)*N_pad + (k*BLOCK + m)];
                            for (int ii = 0; ii < BLOCK; ii++) {
                                int B0 = flatB[(k*BLOCK + m)*K_pad + (j*BLOCKAB + ii*2    )];
                                int B1 = flatB[(k*BLOCK + m)*K_pad + (j*BLOCKAB + ii*2 + 1)];
                                results[ii] += A0*B0 + A0*B1 + A1*B0 + A1*B1;
                            }
                        }
                        for (int jj = 0; jj < BLOCK; jj++)
                            chunk_C[(i*BLOCK + l)*colsC + (j*BLOCK + jj)] += results[jj];
                    }
                }
            }
        }
    }

    /* Every rank's chunk_C is exactly slab ints (rowsC × colsC) thanks to padding,
       so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(chunk_C, slab, MPI_INT,
               flatC,   slab, MPI_INT,
               0, MPI_COMM_WORLD);

    free(chunk_A);
    free(chunk_C);
    free(flatB);

    if (rank == 0) {
        double totaltime = elapsed_time();

        /* Step 4: Write matrix C into a csv file matC.csv and exit. */
        int *matC[M/2];
        init_mat(matC, M/2, K/2, -1);

        for (int i = 0; i < M/2; i++)
            for (int j = 0; j < K/2; j++)
                matC[i][j] = flatC[i * colsC + j];

        printf("Computation Done!\n");
        if(debug)
            display_matrix(matC, M/2, K/2, "C");
        printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, totaltime);
        write_csv(matC, M/2, K/2, "matC.csv");

        free(flatA);
        free(flatC);
    }

    MPI_Finalize();
    return 0;
}
