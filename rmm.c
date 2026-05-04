/*
============================================================================
Filename    : rmm.c
Author      : Guillaume Lepin & Neha Chakraborty
SCIPER		: 381189 & 373384
============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "utility.h"
#include <mpi.h>

#define BLOCK_SIZE 16
#define BLOCK_AB (BLOCK_SIZE * 2)

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if(argc != 5) {
        printf("Usage: %s <M> <N> <K> <0|1>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int debug = atoi(argv[4]);

    if(M % 2 || N % 2 || K % 2) {
        if(rank == 0) printf("M, N and K must be even\n");
        MPI_Finalize();
        return 1;
    }



    int upper_bound_row = (M + nprocs - 1) / nprocs;
    int rounded_row = ((upper_bound_row + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int bsizeN = ((N + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int bsizeK = ((K + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int block_size = bsizeN * bsizeK;

    int buffA_size = rounded_row * bsizeN;
    int buffC_size = (rounded_row / 2) * (bsizeK / 2);

    int *A_flattened = NULL;
    int *B_flattened = calloc((size_t)block_size, sizeof(int));
    int *C_flattened = NULL;

    /* Step 2: Only rank 0 initializes matrices. */
    if (rank == 0) {
        int *matA[M];
        int *matB[N];

        init_mat(matA, M, N, 0);
        init_mat(matB, N, K, 1);

        if(debug) {
            display_matrix(matA, M, N, "A");
            display_matrix(matB, N, K, "B");
        }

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
    MPI_Bcast(B_flattened, block_size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(A_flattened, buffA_size, MPI_INT,
                buffA, buffA_size, MPI_INT,
                0, MPI_COMM_WORLD);

    int half_K  = bsizeK / 2;
    int my_rows = rounded_row / 2;

    /* Hoist the row-pair / column-pair sums out of the hot loop.
       A_sum[r][kk] = A[2r][kk] + A[2r+1][kk] is otherwise recomputed once per j-tile.
       B_sum[kk][c] = B[kk][2c] + B[kk][2c+1] is otherwise recomputed once per i-tile.
       After this, the hot loop reduces to plain "buff[ll] += av * Brow[ll]". */
    int *A_sum = malloc((size_t)my_rows * bsizeN * sizeof(int));
    int *B_sum = malloc((size_t)bsizeN * half_K * sizeof(int));

    for (int r = 0; r < my_rows; r++) {
        int *A0  = &buffA[r * 2 * bsizeN];
        int *A1  = &buffA[(r * 2 + 1) * bsizeN];
        int *out = &A_sum[r * bsizeN];
        for (int kk = 0; kk < bsizeN; kk++)
            out[kk] = A0[kk] + A1[kk];
    }

    for (int kk = 0; kk < bsizeN; kk++) {
        int *Bin  = &B_flattened[kk * bsizeK];
        int *Bout = &B_sum[kk * half_K];
        for (int c = 0; c < half_K; c++)
            Bout[c] = Bin[c * 2] + Bin[c * 2 + 1];
    }

    free(buffA);
    free(B_flattened);

    /* Same register-blocked tile structure, but the inner step is now
       a single mul/add against pre-summed values — vectorizes cleanly. */
    for (int i = 0; i < my_rows; i += BLOCK_SIZE) {
        for (int j = 0; j < half_K; j += BLOCK_SIZE) {
            for (int k = i; k < i + BLOCK_SIZE; k++) {
                int *Arow = &A_sum[k * bsizeN];
                int buff[BLOCK_SIZE] = {0};

                for (int kk = 0; kk < N; kk++) {
                    int av    = Arow[kk];
                    int *Brow = &B_sum[kk * half_K + j];
                    for (int ll = 0; ll < BLOCK_SIZE; ll++)
                        buff[ll] += av * Brow[ll];
                }

                for (int ll = 0; ll < BLOCK_SIZE; ll++)
                    buffC[k * half_K + j + ll] = buff[ll];
            }
        }
    }

    free(A_sum);
    free(B_sum);

    /* Every rank's buffC slice is the same size thanks to padding,
       so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(buffC, buffC_size, MPI_INT,
               C_flattened, buffC_size, MPI_INT,
               0, MPI_COMM_WORLD);

    free(buffC);

    if(rank == 0){
        double t = elapsed_time(); 
        int *matC[M/2]; 

        init_mat(matC, M/2, K/2, -1);

        for (int i = 0; i < M/2; i++)
            memcpy(matC[i], &C_flattened[i * (bsizeK/2)], (K/2) * sizeof(int));

        printf("Computation Done!\n");
        if(debug)
            display_matrix(matC, M/2, K/2, "C");

        printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, t);
        write_csv(matC, M/2, K/2, "matC.csv");

        for (int i = 0; i < M/2; i++)
            free(matC[i]);

        free(A_flattened);
        free(C_flattened);
    }

    MPI_Finalize();
    return 0;
}