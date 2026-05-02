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

#define TILE_SIZE 16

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

    /* Padded sizes — every rank computes the same values from M, N, K, nprocs.
       Padded entries are zero (calloc) and contribute nothing to the sum. */
    int rows_base = (M + nprocs - 1) / nprocs;
    int rows_per_proc_A = (rows_base + TILE_SIZE * 2 - 1);
    int N_pad = (N + TILE_SIZE * 2 - 1);
    int K_pad = (K + TILE_SIZE * 2 - 1);
    int pad = N_pad * K_pad;


    /* flatB_pad is allocated by every rank: rank 0 fills it from matB,
       non-rank-0 use it as the receive buffer for MPI_Bcast. */
    int *flatA = NULL;
    int *flatB = calloc((size_t)pad, sizeof(int));
    int *flatC = NULL;

    //Only process 0 initializes the matrices and starts the clock for memory improvement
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

        
        flatA = calloc((size_t)nprocs * rows_per_proc_A * N_pad, sizeof(int));
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                flatA[i * N_pad + j] = matA[i][j];
        
        flatC = calloc((size_t)nprocs * (rows_per_proc_A/2) * (K_pad/2), sizeof(int));
        for (int i = 0; i < N; i++)
            for (int j = 0; j < K; j++)
                flatB[i * K_pad + j] = matB[i][j];
        

        /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
        /* Parallelize and optimize this part only! */
        printf("Starting Computation...\n");
        set_clock();
    }

    int sizeN = rows_per_proc_A * N_pad;
    int sizeK = (rows_per_proc_A/2) * (K_pad/2);
    /* Local buffers (every rank). */
    int *buffA = calloc((size_t)sizeN, sizeof(int));
    int *buffC = calloc((size_t)sizeK, sizeof(int));

    /* Distribute B (broadcast) and A (scatter rows). */
    
    MPI_Bcast(flatB, pad, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(flatA, sizeN, MPI_INT,
                buffA, sizeN, MPI_INT,
                0, MPI_COMM_WORLD);

    /* Tiled, register-blocked RMM (inlined — no helper). The acc[] array
       lets the compiler hold all 32 column accumulators in registers and
       reuse a0/a1 across 32 J-values, which vectorizes very well under
       -O3 -march=native -funroll-loops. */
    for (int tile_row = 0; tile_row < rows_per_proc_A / TILE_SIZE * 2; tile_row++) {

        for (int tile_col = 0; tile_col < K_pad / TILE_SIZE * 2; tile_col++) {

            for (int k = 0; k < N_pad / TILE_SIZE * 2; k++) {

                for (int I = 0; I < TILE_SIZE; I++) {

                    int acc[TILE_SIZE] = {0};

                    for (int n = 0; n < TILE_SIZE * 2; n++) {

                        int A0 = buffA[(tile_row * TILE_SIZE * 2 + I*2)* N_pad + (k * TILE_SIZE * 2 + n)];
                        int A1 = buffA[(tile_row * TILE_SIZE * 2 + I*2 + 1)* N_pad + (k * TILE_SIZE * 2 + n)];

                        for (int J = 0; J < TILE_SIZE; J++) {

                            int B0 = flatB[(k*TILE_SIZE * 2 + n)*K_pad + (tile_col*TILE_SIZE * 2 + J*2    )];
                            int B1 = flatB[(k*TILE_SIZE * 2 + n)*K_pad + (tile_col*TILE_SIZE * 2 + J*2 + 1)];
                            acc[J] += A0*B0 + A0*B1 + A1*B0 + A1*B1;
                        }
                    }
                    for (int J = 0; J < TILE_SIZE; J++)
                        buffC[(tile_row*TILE_SIZE + I)*(K_pad/2) + (tile_col*TILE_SIZE + J)] += acc[J];
                }
            }
        }
    }

    /* Every rank's localC slice is the same size (rows_per_proc_A/2 × K_pad/2)
       thanks to padding, so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(buffC, sizeK, MPI_INT,
               flatC, sizeK, MPI_INT,
               0, MPI_COMM_WORLD);

    free(buffA);
    free(buffC);
    free(flatB);

    if (rank == 0) {
        double totaltime = elapsed_time();

        /* Step 4: Write matrix C into a csv file matC.csv and exit. */
        int *matC[M/2];
        init_mat(matC, M/2, K/2, -1);

        for (int i = 0; i < M/2; i++)
            for (int j = 0; j < K/2; j++)
                matC[i][j] = flatC_pad[i * (K_pad/2) + j];

        printf("Computation Done!\n");
        if(debug)
            display_matrix(matC, M/2, K/2, "C");
        printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, totaltime);
        write_csv(matC, M/2, K/2, "matC.csv");

        free(flatA_pad);
        free(flatC_pad);
    }

    MPI_Finalize();
    return 0;
}
