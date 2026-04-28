/*
============================================================================
Filename    : rmm.c
Author      : Guillaume Lepin & Neha Chakraborty
SCIPER		: 381189 & 373384
============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include "utility.h"
#include <mpi.h>

#define BLOCK 16


int main(int argc, char *argv[]) {

    if(argc != 5) {
        printf("Usage: %s <M> <N> <K> <0|1>\n", argv[0]);
        return 1;
    }

    /* Step 1: Read the values of M, N and K from the command line arguments. */
    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int debug = atoi(argv[4]);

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

    int rows_min = (M + nprocs - 1) / nprocs;
    int rows_blk = (rows_min + BLOCK - 1) / BLOCK;
    int n_rows   = rows_blk * BLOCK;

    int n_blocks = (N + BLOCK - 1) / BLOCK;
    int N_pad    = n_blocks * BLOCK;

    int k_groups = (K + BLOCK - 1) / BLOCK;
    int K_pad    = k_groups * BLOCK;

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
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                flatA[i * N_pad + j] = matA[i][j];

        flatB = calloc((size_t)N_pad * K_pad, sizeof(int));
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
    MPI_Bcast(bigB, N_pad * K_pad, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(bigA, n_rows * N_pad, MPI_INT,
                myA,  n_rows * N_pad, MPI_INT,
                0, MPI_COMM_WORLD);

    /* Tile counts hoisted out of the kernel for clarity. */
    int row_tiles = n_rows / BLOCK;
    int col_tiles = K_pad / BLOCK;
    int inner_tiles = N_pad / BLOCK;

    /* Tiled, register-blocked RMM (inlined — no helper). The regs[] array
       lets the compiler hold all BLOCK column accumulators in registers and
       reuse aL/aR across BLOCK jj-values, which vectorizes very well under
       -O3 -march=native -funroll-loops. */
    for (int bi = 0; bi < row_tiles; bi++) {
        for (int bj = 0; bj < col_tiles; bj++) {
            for (int bk = 0; bk < inner_tiles; bk++) {
                for (int ii = 0; ii < BLOCK; ii++) {
                    int regs[BLOCK] = {0};
                    for (int kk = 0; kk < BLOCK; kk++) {
                        int aL = myA[(bi*BLOCK + ii*2    )*N_pad + (bk*BLOCK + kk)];
                        int aR = myA[(bi*BLOCK + ii*2 + 1)*N_pad + (bk*BLOCK + kk)];
                        for (int jj = 0; jj < BLOCK; jj++) {
                            int bL = flatB[(bk*BLOCK + kk)*K_pad + (bj*BLOCK + jj*2    )];
                            int bR = flatB[(bk*BLOCK + kk)*K_pad + (bj*BLOCK + jj*2 + 1)];
                            regs[jj] += aL*bL + aL*bR + aR*bL + aR*bR;
                        }
                    }
                    for (int jj = 0; jj < BLOCK; jj++)
                        myC[(bi*BLOCK + ii)*colsC + (bj*BLOCK + jj)] += regs[jj];
                }
            }
        }
    }

    /* Every rank's myC is exactly slab ints (rowsC × colsC) thanks to padding,
       so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(myC,  slab, MPI_INT,
               bigC, slab, MPI_INT,
               0, MPI_COMM_WORLD);

    free(myA);
    free(myC);
    free(bigB);

    if (rank == 0) {
        double totaltime = elapsed_time();

        /* Step 4: Write matrix C into a csv file matC.csv and exit. */
        int *matC[M/2];
        init_mat(matC, M/2, K/2, -1);

        for (int i = 0; i < M/2; i++)
            for (int j = 0; j < K/2; j++)
                matC[i][j] = bigC[i * colsC + j];

        printf("Computation Done!\n");
        if(debug)
            display_matrix(matC, M/2, K/2, "C");
        printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, totaltime);
        write_csv(matC, M/2, K/2, "matC.csv");

        free(bigA);
        free(bigC);
    }

    MPI_Finalize();
    return 0;
}
