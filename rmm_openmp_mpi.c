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
    
    omp_set_num_threads(nthreads);

    printf("Starting Computation...\n");
    set_clock();

    int BLOCK_SIZE = 16;

    #pragma omp parallel for collapse(2) 
    for(int i = local_start; i < local_start + local_size; i += BLOCK_SIZE) {
        for(int j = 0; j < K/2; j += BLOCK_SIZE) {
        
            int i_end = (i + BLOCK_SIZE < local_start + local_size) ? i + BLOCK_SIZE : local_start + local_size;

            int j_end = (j + BLOCK_SIZE < K/2) ? j + BLOCK_SIZE : K/2;
            
            for(int i1 = i; i1 < i_end; i1++) {
                for(int j1 = j; j1 < j_end; j1++) {
                    
                    int *A0 = matA[i1*2];
                    int *A1 = matA[i1*2 + 1];

                    int col0 = j1*2;
                    int col1 = j1*2 + 1;

                    int sum = 0;
                    for(int k = 0; k < N; k++) {
                        int a0_val = A0[k];
                        int a1_val = A1[k];
                        int b_col0 = matB[k][col0];
                        int b_col1 = matB[k][col1];
                        
                        sum += a0_val * b_col0;
                        sum += a0_val * b_col1;
                        sum += a1_val * b_col0;
                        sum += a1_val * b_col1;
                    }

                    flat_matC[(i1 - local_start) * (K/2) + j1] = sum;;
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