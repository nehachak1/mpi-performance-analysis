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

#define TILE_SIZE 16
#define TILE_AB   (TILE_SIZE * 2)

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

    /* Padded sizes — every rank computes the same values from M, N, K, nprocs.
       Padded entries are zero (calloc) and contribute nothing to the sum. */
    int rows_base = (M + nprocs - 1) / nprocs;
    int rows_n = ((rows_base + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int N_pad = ((N + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int K_pad = ((K + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int pad = N_pad * K_pad;


    /* flatB_pad is allocated by every rank: rank 0 fills it from matB,
       non-rank-0 use it as the receive buffer for MPI_Bcast. */
    int *A_flattened = NULL;
    int *B_flattened = calloc((size_t)pad, sizeof(int));
    int *C_flattened = NULL;

    //Only process 0 initializes the matrices and starts the clock for memory improvement
    if (rank == 0) {
        /* Step 2: Generates and initializes matrices A and B with random values. */
        int *matA[M];
        int *matB[N];

        init_mat(matA, M, N, 0);
        init_mat(matB, N, K, 1);

        if(debug) {
            display_matrix(matA, M, N, "A");
            display_matrix(matB, N, K, "B");
        }

        
        A_flattened = calloc((size_t)nprocs * rows_n * N_pad, sizeof(int));
        #pragma omp parallel for
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                A_flattened[i * N_pad + j] = matA[i][j];
        
        C_flattened = calloc((size_t)nprocs * (rows_n/2) * (K_pad/2), sizeof(int));
        #pragma omp parallel for
        for (int i = 0; i < N; i++)
            for (int j = 0; j < K; j++)
                B_flattened[i * K_pad + j] = matB[i][j];

        for (int i = 0; i < M; i++)
            free(matA[i]);
        for (int i = 0; i < N; i++)
            free(matB[i]);
        

        /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
        /* Parallelize and optimize this part only! */
        printf("Starting Computation...\n");
        set_clock();
    }

    int sizeN = rows_n * N_pad;
    int sizeK = (rows_n/2) * (K_pad/2);
    /* Local buffers (every rank). */
    int *buffA = calloc((size_t)sizeN, sizeof(int));
    int *buffC = calloc((size_t)sizeK, sizeof(int));

    /* Distribute B (broadcast) and A (scatter rows). */
    
    MPI_Bcast(B_flattened, pad, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(A_flattened, sizeN, MPI_INT,
                buffA, sizeN, MPI_INT,
                0, MPI_COMM_WORLD);

    /* Tiled, register-blocked RMM . The acc[] array
       lets the compiler hold all 32 column accumulators in registers and
       reuse a0/a1 across 32 J-values, which vectorizes very well under
       -O3 -march=native -funroll-loops. */
    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for schedule(static)
        for (int tile_row = 0; tile_row < rows_n / TILE_AB; tile_row++) {

            for (int tile_col = 0; tile_col < K_pad / TILE_AB; tile_col++) {

                for (int k = 0; k < N_pad / TILE_AB; k++) {

                    for (int I = 0; I < TILE_SIZE; I++) {

                        int tile[TILE_SIZE] = {0};

                        for (int n = 0; n < TILE_AB; n++) {
                            int indexA = (tile_row * TILE_AB + I*2) * N_pad + (k * TILE_AB + n);

                            int A0 = buffA[indexA];
                            int A1 = buffA[indexA + N_pad];

                            for (int J = 0; J < TILE_SIZE; J++) {
                                int indexB = (k * TILE_AB + n) * K_pad + (tile_col * TILE_AB + J * 2);

                                int B0 = B_flattened[indexB];
                                int B1 = B_flattened[indexB + 1];
                                tile[J] += A0*B0 + A0*B1 + A1*B0 + A1*B1;
                            }
                        }
                        for (int J = 0; J < TILE_SIZE; J++)
                            buffC[(tile_row*TILE_SIZE + I)*(K_pad/2) + (tile_col*TILE_SIZE + J)] += tile[J];
                    }
                }
            }
        }
    }
    

    /* Every rank's localC slice is the same size (rows_per_proc_A/2 × K_pad/2)
       thanks to padding, so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(buffC, sizeK, MPI_INT,
               C_flattened, sizeK, MPI_INT,
               0, MPI_COMM_WORLD);

    free(buffA);
    free(buffC);
    free(B_flattened);

    if (rank == 0) {
        double totaltime = elapsed_time();

        /* Step 4: Write matrix C into a csv file matC.csv and exit. */
        int *matC[M/2];
        init_mat(matC, M/2, K/2, -1);

        for (int i = 0; i < M/2; i++)
            for (int j = 0; j < K/2; j++)
                matC[i][j] = C_flattened[i * (K_pad/2) + j];

        printf("Computation Done!\n");
        if(debug)
            display_matrix(matC, M/2, K/2, "C");
        printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, totaltime);
        write_csv(matC, M/2, K/2, "matC.csv");

        free(A_flattened);
        free(C_flattened);
    }

    MPI_Finalize();
    return 0;
}
