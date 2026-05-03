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

<<<<<<< HEAD
||||||| 6615084
#define TILE_SIZE 16
#define TILE_AB   (TILE_SIZE * 2)

=======
#define TILE_SIZE 16
#define TILE_AB (TILE_SIZE * 2)

>>>>>>> refs/remotes/origin/main
int main(int argc, char *argv[]) {

    if(argc != 6) {
        printf("Usage: %s <M> <N> <K> <0|1> <nthreads>\n", argv[0]);
        return 1;
    }

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int debug = atoi(argv[4]);
    int nthreads = atoi(argv[5]);

    int rank, nprocs;
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);

    omp_set_num_threads(nthreads);

<<<<<<< HEAD
    int BLOCK_SIZE = 16;
    int BLOCK_AB   = BLOCK_SIZE * 2;
||||||| 6615084
    /* Padded sizes — every rank computes the same values from M, N, K, nprocs.
       Padded entries are zero (calloc) and contribute nothing to the sum. */
    int rows_base = (M + nprocs - 1) / nprocs;
    int rows_n = ((rows_base + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int N_pad = ((N + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int K_pad = ((K + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int pad = N_pad * K_pad;
=======
    int rows_base=(M+nprocs-1)/nprocs;
    int rows_n=((rows_base+TILE_AB-1)/TILE_AB)*TILE_AB;
    int N_pad=((N+TILE_AB-1)/TILE_AB)*TILE_AB;
    int K_pad=((K+TILE_AB-1)/TILE_AB)*TILE_AB;
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
    int upper_bound_row = (M + nprocs - 1) / nprocs;
    int rounded_row = ((upper_bound_row + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int psizeN = ((N + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int psizeK = ((K + BLOCK_AB - 1) / BLOCK_AB) * BLOCK_AB;
    int pad_size = psizeN * psizeK;

    int buffA_size = rounded_row * psizeN;
    int buffC_size = (rounded_row / 2) * (psizeK / 2);
||||||| 6615084
=======
    int sizeA=rows_n*N_pad;
    int sizeC=(rows_n/2)*(K_pad/2);
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
    int *A_flattened = NULL;
    int *B_flattened = calloc((size_t)pad_size, sizeof(int));
    int *C_flattened = NULL;
||||||| 6615084
    /* flatB_pad is allocated by every rank: rank 0 fills it from matB,
       non-rank-0 use it as the receive buffer for MPI_Bcast. */
    int *A_flattened = NULL;
    int *B_flattened = calloc((size_t)pad, sizeof(int));
    int *C_flattened = NULL;
=======
    int *A_flat=NULL;
    int *B_flat=calloc(N_pad*K_pad,sizeof(int));
    int *C_flat=NULL;
>>>>>>> refs/remotes/origin/main

    if(rank==0){
        int *matA[M],*matB[N];
        init_mat(matA,M,N,0);
        init_mat(matB,N,K,1);

        A_flat=calloc(nprocs*sizeA,sizeof(int));

        #pragma omp parallel for collapse(2)
        for(int p=0;p<nprocs;p++)
            for(int i=0;i<rows_n;i++){
                int gi=p*rows_n+i;
                if(gi<M)
                    for(int j=0;j<N;j++)
                        A_flat[p*sizeA + i*N_pad + j]=matA[gi][j];
            }

<<<<<<< HEAD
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
||||||| 6615084
        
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
=======
        #pragma omp parallel for collapse(2)
        for(int i=0;i<N;i++)
            for(int j=0;j<K;j++)
                B_flat[i*K_pad+j]=matB[i][j];
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
        for (int i = 0; i < M; i++)
            free(matA[i]);
        for (int i = 0; i < N; i++)
            free(matB[i]);
||||||| 6615084
        for (int i = 0; i < M; i++)
            free(matA[i]);
        for (int i = 0; i < N; i++)
            free(matB[i]);
        
=======
        C_flat=calloc(nprocs*sizeC,sizeof(int));

        for(int i=0;i<M;i++) free(matA[i]);
        for(int i=0;i<N;i++) free(matB[i]);
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
        /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
        printf("Starting Computation...\n");
||||||| 6615084
        /* Step 3: Computes the matrix C as the RMM of matrices A and B. */
        /* Parallelize and optimize this part only! */
        printf("Starting Computation...\n");
=======
>>>>>>> refs/remotes/origin/main
        set_clock();
    }

<<<<<<< HEAD
    //local buffers for every process
    int *buffA = calloc((size_t)buffA_size, sizeof(int));
    int *buffC = calloc((size_t)buffC_size, sizeof(int));
||||||| 6615084
    int sizeN = rows_n * N_pad;
    int sizeK = (rows_n/2) * (K_pad/2);
    /* Local buffers (every rank). */
    int *buffA = calloc((size_t)sizeN, sizeof(int));
    int *buffC = calloc((size_t)sizeK, sizeof(int));
=======
    int *buffA=calloc(sizeA,sizeof(int));
    int *buffC=calloc(sizeC,sizeof(int));
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
    //communication
    MPI_Bcast(B_flattened, pad_size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(A_flattened, buffA_size, MPI_INT,
                buffA, buffA_size, MPI_INT,
                0, MPI_COMM_WORLD);
||||||| 6615084
    /* Distribute B (broadcast) and A (scatter rows). */
    
    MPI_Bcast(B_flattened, pad, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(A_flattened, sizeN, MPI_INT,
                buffA, sizeN, MPI_INT,
                0, MPI_COMM_WORLD);
=======
    MPI_Bcast(B_flat,N_pad*K_pad,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Scatter(A_flat,sizeA,MPI_INT,buffA,sizeA,MPI_INT,0,MPI_COMM_WORLD);
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
    int half_K = psizeK / 2;

    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for schedule(static) collapse(2)
        for (int i = 0; i < rounded_row / 2; i += BLOCK_SIZE) {
            for (int j = 0; j < half_K; j += BLOCK_SIZE) {
||||||| 6615084
    /* Tiled, register-blocked RMM . The acc[] array
       lets the compiler hold all 32 column accumulators in registers and
       reuse a0/a1 across 32 J-values, which vectorizes very well under
       -O3 -march=native -funroll-loops. */
    #pragma omp parallel num_threads(nthreads)
    {
        #pragma omp for schedule(static)
        for (int tile_row = 0; tile_row < rows_n / TILE_AB; tile_row++) {
=======
    #pragma omp parallel for collapse(2) schedule(static)
    for(int tr=0;tr<rows_n/TILE_AB;tr++)
        for(int tc=0;tc<K_pad/TILE_AB;tc++)
            for(int k=0;k<N_pad/TILE_AB;k++)
                for(int I=0;I<TILE_SIZE;I++){
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
                int i_end = (i + BLOCK_SIZE < rounded_row / 2) ? i + BLOCK_SIZE : rounded_row / 2;
                int j_end = (j + BLOCK_SIZE < half_K)          ? j + BLOCK_SIZE : half_K;
||||||| 6615084
            for (int tile_col = 0; tile_col < K_pad / TILE_AB; tile_col++) {
=======
                    int tile[TILE_SIZE]={0};
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
                for (int i1 = i; i1 < i_end; i1++) {
                    for (int j1 = j; j1 < j_end; j1++) {
||||||| 6615084
                for (int k = 0; k < N_pad / TILE_AB; k++) {
=======
                    for(int n=0;n<TILE_AB;n++){
                        int idxA=(tr*TILE_AB+I*2)*N_pad+k*TILE_AB+n;
                        int A0=buffA[idxA];
                        int A1=buffA[idxA+N_pad];
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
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
||||||| 6615084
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
=======
                        for(int J=0;J<TILE_SIZE;J++){
                            int idxB=(k*TILE_AB+n)*K_pad+tc*TILE_AB+J*2;
                            int B0=B_flat[idxB];
                            int B1=B_flat[idxB+1];
                            tile[J]+=A0*B0+A0*B1+A1*B0+A1*B1;
>>>>>>> refs/remotes/origin/main
                        }
<<<<<<< HEAD
                        buffC[i1 * half_K + j1] = sum;
||||||| 6615084
                        for (int J = 0; J < TILE_SIZE; J++)
                            buffC[(tile_row*TILE_SIZE + I)*(K_pad/2) + (tile_col*TILE_SIZE + J)] += tile[J];
=======
>>>>>>> refs/remotes/origin/main
                    }
<<<<<<< HEAD
                }
            }
        }
    }
||||||| 6615084
                }
            }
        }
    }
    
=======
>>>>>>> refs/remotes/origin/main

<<<<<<< HEAD
    /* Every rank's buffC slice is the same size thanks to padding,
       so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(buffC, buffC_size, MPI_INT,
               C_flattened, buffC_size, MPI_INT,
               0, MPI_COMM_WORLD);
||||||| 6615084
    /* Every rank's localC slice is the same size (rows_per_proc_A/2 × K_pad/2)
       thanks to padding, so plain MPI_Gather is enough — no Gatherv needed. */
    MPI_Gather(buffC, sizeK, MPI_INT,
               C_flattened, sizeK, MPI_INT,
               0, MPI_COMM_WORLD);
=======
                    for(int J=0;J<TILE_SIZE;J++)
                        buffC[(tr*TILE_SIZE+I)*(K_pad/2)+(tc*TILE_SIZE+J)]+=tile[J];
                }

    MPI_Gather(buffC,sizeC,MPI_INT,C_flat,sizeC,MPI_INT,0,MPI_COMM_WORLD);
>>>>>>> refs/remotes/origin/main

    free(buffA);
    free(buffC);
    free(B_flat);

    if(rank==0){
        double t=elapsed_time();

        int *matC[M/2];
        init_mat(matC,M/2,K/2,-1);

<<<<<<< HEAD
        for (int i = 0; i < M/2; i++)
            for (int j = 0; j < K/2; j++)
                matC[i][j] = C_flattened[i * (psizeK/2) + j];
||||||| 6615084
        for (int i = 0; i < M/2; i++)
            for (int j = 0; j < K/2; j++)
                matC[i][j] = C_flattened[i * (K_pad/2) + j];
=======
        int rows_pp=rows_n/2;
>>>>>>> refs/remotes/origin/main

        for(int p=0;p<nprocs;p++)
            for(int i=0;i<rows_pp;i++){
                int gi=p*rows_pp+i;
                if(gi<M/2)
                    for(int j=0;j<K/2;j++)
                        matC[gi][j]=C_flat[p*sizeC + i*(K_pad/2)+j];
            }

        printf("- Using %d procs: matC computed in %.4gs.\n",nprocs,t);
        write_csv(matC,M/2,K/2,"matC.csv");

        free(A_flat);
        free(C_flat);
    }

    MPI_Finalize();
    return 0;
}