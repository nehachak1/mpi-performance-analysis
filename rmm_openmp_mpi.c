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
        printf("Usage: %s <M> <N> <K> <0|1>\n", argv[0]);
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
        printf("M, N and K must be even\n");
        return 1;
    }

    /* Step 2: Generates and initializes matrices A and B with random values. */
    int *matA[M];
    int *matB[N];
    int *matC[M/2];

    init_mat(matA, M, N, 0);
    init_mat(matB, N, K, 1);        
    init_mat(matC, M/2, K/2, -1);   // -1 indicates that matrix is initialized with 0s

    if(debug) {
        display_matrix(matA, M, N, "A");
        display_matrix(matB, N, K, "B");
    }

    

    /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
    /* Parallelize and optimize this part only! */
    int chunk = (M/2) / (nprocs);
    int remainder = (M/2) % (nprocs);
    int local_size = chunk + (rank < remainder ? 1 : 0);
    int local_start = rank * chunk + (rank < remainder ? rank : remainder);

    int *flat_matC = malloc(local_size * (K/2) * sizeof(int));

    int *flat_matC_receive = NULL;

    if(rank == 0) {
        flat_matC_receive = malloc((M/2) * (K/2) * sizeof(int));
    }

    /* Only allocate the slice of A this process needs (2 rows of A per row of C) */
    int local_A_rows = local_size * 2;
    int *flat_A_local = malloc((size_t)local_A_rows * N * sizeof(int));
    for(int i = 0; i < local_A_rows; i++) {
        int global_row = local_start * 2 + i;
        for(int j = 0; j < N; j++)
            flat_A_local[i * N + j] = matA[global_row][j];
    }

    /* Free original matA — we now have what we need in flat_A_local */
    for(int i = 0; i < M; i++) free(matA[i]);

    int *flat_BT = malloc((size_t)K * N * sizeof(int));

    int BLOCK = 32;

    omp_set_num_threads(nthreads);

    if(rank == 0){
        printf("Starting Computation...\n");
    }
    set_clock();

    /* Transpose B directly from matB into flat_BT (parallelized) */
    #pragma omp parallel for
    for(int k = 0; k < N; k++) {
        int *Brow = matB[k];
        for(int c = 0; c < K; c++) {
            flat_BT[c * N + k] = Brow[c];
        }
    }

    /* Free original matB — we now have what we need in flat_BT */
    for(int i = 0; i < N; i++) free(matB[i]);

    #pragma omp parallel for collapse(2) schedule(static)
    for(int ii = local_start; ii < local_start + local_size; ii += BLOCK) {
        for(int jj = 0; jj < K/2; jj += BLOCK) {
            int i_end = (ii + BLOCK < local_start + local_size) ? ii + BLOCK : local_start + local_size;
            int j_end = (jj + BLOCK < K/2) ? jj + BLOCK : K/2;
            for(int idx = ii; idx < i_end; idx++) {
                int local_row = idx - local_start;
                int *A0 = flat_A_local + (local_row * 2)     * N;
                int *A1 = flat_A_local + (local_row * 2 + 1) * N;
                for(int jdx = jj; jdx < j_end; jdx++) {
                    int *B0 = flat_BT + (jdx * 2)     * N;
                    int *B1 = flat_BT + (jdx * 2 + 1) * N;
                    int sum = 0;
                    for(int kdx = 0; kdx < N; kdx++) {
                        int a0 = A0[kdx];
                        int a1 = A1[kdx];
                        int b0 = B0[kdx];
                        int b1 = B1[kdx];
                        sum += a0 * b0 + a0 * b1 + a1 * b0 + a1 * b1;
                    }
                    flat_matC[local_row * (K/2) + jdx] = sum;
                }
            }
        }
    }

    int counts[nprocs];
    int displs[nprocs];
    for (int p = 0; p < nprocs; p++) {
        int p_chunk = (M/2) / nprocs + (p < remainder ? 1 : 0);
        int p_start = p * chunk + (p < remainder ? p : remainder);
        counts[p] = p_chunk * (K/2);
        displs[p] = p_start * (K/2);
    }
    MPI_Gatherv(flat_matC, local_size * (K/2),
                MPI_INT,
                flat_matC_receive,
                counts,
                displs,
                MPI_INT,
                0,
                MPI_COMM_WORLD);
    double totaltime = elapsed_time();

    if (rank == 0) {
        for (int i = 0; i < M/2; i++) {
            for (int j = 0; j < K/2; j++) {
                matC[i][j] = flat_matC_receive[i * (K/2) + j];
            }
        }
    }
    
    free(flat_A_local);
    free(flat_BT);

    if (rank != 0) {
        free(flat_matC);
        MPI_Finalize();
        return 0;
    }
    free(flat_matC_receive);
    free(flat_matC);
    


    /* Step 4: Write matrix C into a csv file matC.csv and exit. */
    printf("Computation Done!\n");
    if(debug)
        display_matrix(matC, M/2, K/2, "C");
    printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, totaltime);
    write_csv(matC, M/2, K/2, "matC.csv");
    MPI_Finalize();
    
}