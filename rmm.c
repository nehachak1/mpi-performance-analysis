/*
============================================================================
Filename    : rmm.c
Author      : Guillaume Lepin & Neha Chakraborty
SCIPER		: 381189 & 373384
============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "utility.h"

#define BLOCK_SIZE 64  // Tune based on L1 cache size

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc != 5) {
        if (rank == 0) printf("Usage: %s <M> <N> <K> <0|1>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    /* Step 1: Read M, N, K */
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]), debug = atoi(argv[4]);

    if (M % 2 || N % 2 || K % 2) {
        if (rank == 0) printf("M, N, K must be even\n");
        MPI_Finalize();
        return 1;
    }

    /* Step 2: Initialize matrices */
    int *matA[M], *matB[N], *matC[M/2];
    init_mat(matA, M, N, 0);
    init_mat(matB, N, K, 1);
    init_mat(matC, M/2, K/2, -1); // Initialize with 0s

    if (debug && rank == 0) {
        display_matrix(matA, M, N, "A");
        display_matrix(matB, N, K, "B");
    }

    /* Step 3: Parallel computation (timed) */
    if (rank == 0) printf("Starting Computation...\n");
    set_clock();

    // Transpose B for cache-friendly access (within Step 3)
    int (*B_transposed)[N] = malloc(K * sizeof(*B_transposed));
    for (int k = 0; k < N; k++) {
        for (int j = 0; j < K; j++) {
            B_transposed[j][k] = matB[k][j];
        }
    }

    // Work distribution using MPI ranks
    int total_elements = (M/2) * (K/2);
    int elem_per_proc = total_elements / nprocs;
    int remainder = total_elements % nprocs;

    int start = rank < remainder
        ? rank * (elem_per_proc + 1)
        : remainder * (elem_per_proc + 1) + (rank - remainder) * elem_per_proc;
    int end = start + (rank < remainder ? elem_per_proc : elem_per_proc - 1);

    // Blocked computation (cache-aware)
    for (int elem = start; elem <= end; elem++) {
        int idx = elem / (K/2);
        int jdx = elem % (K/2);
        matC[idx][jdx] = 0;

        for (int k_block = 0; k_block < N; k_block += BLOCK_SIZE) {
            int k_end = (k_block + BLOCK_SIZE < N) ? k_block + BLOCK_SIZE : N;

            for (int kdx = k_block; kdx < k_end; kdx++) {
                // Fused aoff/boff computation
                int A0 = matA[idx*2][kdx];
                int A1 = matA[idx*2 + 1][kdx];
                int B0 = B_transposed[jdx*2][kdx];
                int B1 = B_transposed[jdx*2 + 1][kdx];

                matC[idx][jdx] += A0 * B0 + A0 * B1 + A1 * B0 + A1 * B1;
            }
        }
    }

    // MPI data aggregation
    int *flatC = malloc(total_elements * sizeof(int));
    for (int i = 0; i < M/2; i++) {
        for (int j = 0; j < K/2; j++) {
            flatC[i * (K/2) + j] = matC[i][j];
        }
    }

    int *globalC = (rank == 0) ? malloc(total_elements * sizeof(int)) : NULL;
    int *recvcounts = NULL, *displs = NULL;

    if (rank == 0) {
        recvcounts = malloc(nprocs * sizeof(int));
        displs = malloc(nprocs * sizeof(int));
        int offset = 0;
        for (int i = 0; i < nprocs; i++) {
            recvcounts[i] = (i < remainder) ? (elem_per_proc + 1) : elem_per_proc;
            displs[i] = offset;
            offset += recvcounts[i];
        }
    }

    MPI_Gatherv(
        &flatC[start], end - start + 1, MPI_INT,
        globalC, recvcounts, displs, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Cleanup
    free(B_transposed);
    free(flatC);
    if (rank == 0) {
        for (int i = 0; i < M/2; i++) {
            for (int j = 0; j < K/2; j++) {
                matC[i][j] = globalC[i * (K/2) + j];
            }
        }
        free(globalC);
        free(recvcounts);
        free(displs);
    }

    double totaltime = elapsed_time();

    /* Step 4: Output */
    if (rank == 0) {
        printf("Computation Done!\n");
        if (debug) display_matrix(matC, M/2, K/2, "C");
        printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, totaltime);
        write_csv(matC, M/2, K/2, "matC.csv");
    }

    MPI_Finalize();
    return 0;
}
