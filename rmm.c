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

#define BLOCK_SIZE 64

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
    

    if(rank == 0){
        printf("Starting Computation...\n");
    }
    set_clock();

    int *flat_BT = malloc((size_t)K * N * sizeof(int));

    /* Transpose B once into flat_BT for cache-friendly column access */
    for(int k = 0; k < N; k++) {
        int *Brow = matB[k];
        for(int c = 0; c < K; c++) {
            flat_BT[c * N + k] = Brow[c];
        }
    }

    int total = (M/2) * (K/2);
    int chunk = total / nprocs;
    int rem = total % nprocs;
    int local_size = rank < rem ? chunk + 1 : chunk;
    int local_start = rank < rem 
        ? rank * (chunk + 1) 
        : rem * (chunk + 1) + (rank - rem) * chunk;

    int *flat_matC = malloc(total * sizeof(int));

    int *flat_matC_receive = NULL;

    if(rank == 0) {
        flat_matC_receive = malloc(total * sizeof(int));
    }

    /* Only allocate the slice of A this process needs (2 rows of A per row of C) */
    /*int local_A_rows = local_size * 2;
    int *flat_A_local = malloc((size_t)local_A_rows * N * sizeof(int));
    for(int i = 0; i < local_A_rows; i++) {
        int global_row = local_start * 2 + i;
        for(int j = 0; j < N; j++)
            flat_A_local[i * N + j] = matA[global_row][j];
    }*/

    /* Compute local rows of C */
    for(int e = local_start; e < local_start + local_size; e++) {
        int idx = e / (K/2); // global row index in A
        int jdx = e % (K/2); // global column index in B
        matC[idx][jdx] = 0;

        for( int block = 0; block < N; block += BLOCK_SIZE) {

            int block_end = (block + BLOCK_SIZE < N) ? block + BLOCK_SIZE : N;

            for(int k = block; k < block_end; k++) {
                int A0 = matA[idx * 2][k];
                int A1 = matA[idx * 2 + 1][k];
                int B0 = flat_BT[jdx * 2 * N + k];
                int B1 = flat_BT[(jdx * 2 + 1) * N + k];
                matC[idx][jdx] += (A0 + A1) * (B0 + B1);
            }
        }
        

    }
    /*
    for(int idx = local_start; idx < local_start + local_size; idx++) {
        int local_row = idx - local_start;
        int *A0 = flat_A_local + (local_row * 2)     * N;
        int *A1 = flat_A_local + (local_row * 2 + 1) * N;
        for(int jdx = 0; jdx < K/2; jdx++) {
            int *B0 = flat_BT + (jdx * 2)     * N;
            int *B1 = flat_BT + (jdx * 2 + 1) * N;
            int sum = 0;
            for(int kdx = 0; kdx < N; kdx++) {
                sum += (A0[kdx] + A1[kdx]) * (B0[kdx] + B1[kdx]);
            }
            flat_matC[local_row * (K/2) + jdx] = sum;
        }
    }*/
    int *counts = NULL;
    int *displs = NULL;
    if(rank == 0){
        counts = malloc(nprocs * sizeof(int));
        displs = malloc(nprocs * sizeof(int));

        for (int p = 0; p < nprocs; p++) {
            counts[p] = (p < rem) ? chunk + 1 : chunk;
            displs[p] = (p < rem) ? 
                        p * (chunk + 1) : rem * (chunk + 1) + (p - rem) * chunk;
        }
    }
    
    for (int i = 0; i < M/2; i++) {
        for (int j = 0; j < K/2; j++) {
            flat_matC[i * (K/2) + j] = matC[i][j];
        }
    }

    MPI_Gatherv(&flat_matC[local_start], local_size,
                MPI_INT,
                flat_matC_receive, 
                counts, 
                displs,
                MPI_INT, 
                0, 
                MPI_COMM_WORLD);
    
               
    free(flat_BT);
    free(flat_matC);              
    if (rank != 0) {
        free(counts);
        free(displs);
        MPI_Finalize();
        return 0;
    }            

    if (rank == 0) {
        for (int i = 0; i < M/2; i++) {
            for (int j = 0; j < K/2; j++) {
                matC[i][j] = flat_matC_receive[i * (K/2) + j];
            }
        }
        free(counts);
        free(displs);
        free(flat_matC_receive);

    }
    
    double totaltime = elapsed_time();
    


    /* Step 4: Write matrix C into a csv file matC.csv and exit. */
    printf("Computation Done!\n");
    if(debug)
        display_matrix(matC, M/2, K/2, "C");
    printf("- Using %d procs: matC computed in %.4gs.\n", nprocs, totaltime);
    write_csv(matC, M/2, K/2, "matC.csv");
    MPI_Finalize();
    
}