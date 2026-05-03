/*
============================================================================
Filename    : rmm_openmp_mpi.c
Author      : Guillaume Lepin & Neha Chakraborty
SCIPER		: 381189 & 373384
============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "utility.h"
#include <mpi.h>
#include <omp.h>

int main(int argc, char *argv[]) {

    if(argc != 6) {
        printf("Usage: %s <M> <N> <K> <0|1> <nthreads>\n", argv[0]);
        return 1;
    }

    int M        = atoi(argv[1]);
    int N        = atoi(argv[2]);
    int K        = atoi(argv[3]);
    int debug    = atoi(argv[4]);
    int nthreads = atoi(argv[5]);

    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if(M % 2 || N % 2 || K % 2) {
        if(rank == 0) printf("M, N and K must be even\n");
        MPI_Finalize();
        return 1;
    }

    omp_set_num_threads(nthreads);

    /* Step 2: Generates and initializes matrices A and B with random values. */
    int *matA[M];
    int *matB[N];
    int *matC[M/2];

    init_mat(matA, M, N, 0);
    init_mat(matB, N, K, 1);
    init_mat(matC, M/2, K/2, -1);

    if(debug && rank == 0) {
        display_matrix(matA, M, N, "A");
        display_matrix(matB, N, K, "B");
    }

    int BLOCK_SIZE = 16;
    int BLOCK_AB   = BLOCK_SIZE * 2;

    int upper_bound_row = (M + nprocs - 1) / nprocs;
    int rounded_row = ((upper_bound_row + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int bsizeN = ((N + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int bsizeK = ((K + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int pad_size = bsizeN * bsizeK;

    int buffA_size = rounded_row * bsizeN;
    int buffC_size = (rounded_row / 2) * (bsizeK / 2);

    int *A_flattened = NULL;
    int *B_flattened = calloc((size_t)pad_size, sizeof(int));
    int *C_flattened = NULL;

    if (rank == 0) {
        A_flattened = calloc((size_t)nprocs * buffA_size, sizeof(int));
        for (int i = 0; i < M; i++)
            memcpy(&A_flattened[i * bsizeN], matA[i], N * sizeof(int));

        C_flattened = calloc((size_t)nprocs * buffC_size, sizeof(int));

        for (int i = 0; i < N; i++)
            memcpy(&B_flattened[i * bsizeK], matB[i], K * sizeof(int));

        for (int i = 0; i < M; i++)
            free(matA[i]);
        for (int i = 0; i < N; i++)
            free(matB[i]);

        /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
        printf("Starting Computation...\n");
        set_clock();
    }

    /* Local buffers for every process. */
    int *buffA = calloc((size_t)buffA_size, sizeof(int));
    int *buffC = calloc((size_t)buffC_size, sizeof(int));

    /* Communication: broadcast B to all ranks, scatter A row-slabs. */
    MPI_Bcast(B_flattened, pad_size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(A_flattened, buffA_size, MPI_INT,
                buffA, buffA_size, MPI_INT,
                0, MPI_COMM_WORLD);

    int half_K = bsizeK / 2;

    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < rounded_row / 2; i += BLOCK_SIZE) {
            for (int j = 0; j < half_K; j += BLOCK_SIZE) {

                int i_end = (i + BLOCK_SIZE < rounded_row / 2) ? i + BLOCK_SIZE : rounded_row / 2;
                int j_end = (j + BLOCK_SIZE < half_K)          ? j + BLOCK_SIZE : half_K;

                for (int k = i; k < i_end; k++) {
                    for (int l = j; l < j_end; l++) {
                        int index1 = k * 2 * bsizeN;

                        int *A0 = &buffA[index1];
                        int *A1 = &buffA[index1 + bsizeN];

                        int col0 = l*2;
                        int col1 = l*2 + 1;

                        int sum = 0;
                        for (int kk = 0; kk < N; kk++) {
                            int index2 = kk * bsizeK;
                            sum += A0[kk] * B_flattened[index2 + col0];
                            sum += A0[kk] * B_flattened[index2 + col1];
                            sum += A1[kk] * B_flattened[index2 + col0];
                            sum += A1[kk] * B_flattened[index2 + col1];
                        }
                        buffC[k * half_K + l] = sum;
                    }
                }
            }
        }
    }

    free(buffA);
    free(B_flattened);

    /* Every rank's buffC slice is the same size thanks to padding,
       so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(buffC, buffC_size, MPI_INT,
               C_flattened, buffC_size, MPI_INT,
               0, MPI_COMM_WORLD);

    free(buffC);

    if (rank == 0) {
        double t = elapsed_time();

        init_mat(matC, M/2, K/2, -1);

        for (int i = 0; i < M/2; i++)
            memcpy(matC[i], &C_flattened[i * (bsizeK/2)], (K/2) * sizeof(int));

        printf("Computation Done!\n");
        if(debug)
            display_matrix(matC, M/2, K/2, "C");

        printf("- Using %d procs and %d threads: matC computed in %.4gs.\n", nprocs, nthreads, t);
        write_csv(matC, M/2, K/2, "matC.csv");

        for (int i = 0; i < M/2; i++)
            free(matC[i]);

        free(A_flattened);
        free(C_flattened);
    }

    MPI_Finalize();
    return 0;
}
