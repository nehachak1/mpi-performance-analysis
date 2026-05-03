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

    int BLOCK_SIZE = 16;
    int BLOCK_AB   = BLOCK_SIZE * 2;

    int upper_bound_row = (M + nprocs - 1) / nprocs;
    int rounded_row = ((upper_bound_row + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int psizeN = ((N + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int psizeK = ((K + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int pad_size = psizeN * psizeK;

    int buffA_size = rounded_row * psizeN;
    int buffC_size = (rounded_row / 2) * (psizeK / 2);

    int *A_flattened = NULL;
    int *B_flattened = calloc((size_t)pad_size, sizeof(int));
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

        A_flattened = calloc((size_t)nprocs * buffA_size, sizeof(int));
        #pragma omp parallel for
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                A_flattened[i * psizeN + j] = matA[i][j];

        C_flattened = calloc((size_t)nprocs * buffC_size, sizeof(int));
        #pragma omp parallel for
        for (int i = 0; i < N; i++)
            for (int j = 0; j < K; j++)
                B_flattened[i * psizeK + j] = matB[i][j];

        for (int i = 0; i < M; i++)
            free(matA[i]);
        for (int i = 0; i < N; i++)
            free(matB[i]);

        /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
        printf("Starting Computation...\n");
        set_clock();
    }

    //local buffers for every process
    int *buffA = calloc((size_t)buffA_size, sizeof(int));
    int *buffC = calloc((size_t)buffC_size, sizeof(int));

    //communication
    MPI_Bcast(B_flattened, pad_size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(A_flattened, buffA_size, MPI_INT,
                buffA, buffA_size, MPI_INT,
                0, MPI_COMM_WORLD);

    int half_K = psizeK / 2;

    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for schedule(static) collapse(2)
        for (int i = 0; i < rounded_row / 2; i += BLOCK_SIZE) {
            for (int j = 0; j < half_K; j += BLOCK_SIZE) {

                int i_end = (i + BLOCK_SIZE < rounded_row / 2) ? i + BLOCK_SIZE : rounded_row / 2;
                int j_end = (j + BLOCK_SIZE < half_K)          ? j + BLOCK_SIZE : half_K;

                for (int i1 = i; i1 < i_end; i1++) {
                    for (int j1 = j; j1 < j_end; j1++) {

                        int *A0 = &buffA[(i1*2)     * psizeN];
                        int *A1 = &buffA[(i1*2 + 1) * psizeN];

                        int col0 = j1*2;
                        int col1 = j1*2 + 1;

                        int sum = 0;
                        for (int n = 0; n < N; n++) {
                            sum += A0[n] * B_flattened[n * psizeK + col0];
                            sum += A0[n] * B_flattened[n * psizeK + col1];
                            sum += A1[n] * B_flattened[n * psizeK + col0];
                            sum += A1[n] * B_flattened[n * psizeK + col1];
                        }
                        buffC[i1 * half_K + j1] = sum;
                    }
                }
            }
        }
    }

    /* Every rank's buffC slice is the same size thanks to padding,
       so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(buffC, buffC_size, MPI_INT,
               C_flattened, buffC_size, MPI_INT,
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
                matC[i][j] = C_flattened[i * (psizeK/2) + j];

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
