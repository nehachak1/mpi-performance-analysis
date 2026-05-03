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
#define TILE_AB (TILE_SIZE * 2)

int main(int argc, char *argv[]) {

    if(argc != 5) {
        printf("Usage: %s <M> <N> <K> <0|1>\n", argv[0]);
        return 1;
    }

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int debug = atoi(argv[4]);

    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if(M % 2 || N % 2 || K % 2) {
        if(rank == 0) printf("M, N and K must be even\n");
        MPI_Finalize();
        return 1;
    }

    int rows_base = (M + nprocs - 1) / nprocs;
    int rows_n = ((rows_base + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int N_pad = ((N + TILE_AB - 1) / TILE_AB) * TILE_AB;
    int K_pad = ((K + TILE_AB - 1) / TILE_AB) * TILE_AB;

    int sizeA = rows_n * N_pad;
    int sizeC = (rows_n/2) * (K_pad/2);

    int *A_flat = NULL;
    int *B_flat = calloc(N_pad * K_pad, sizeof(int));
    int *C_flat = NULL;

    if(rank == 0) {
        int *matA[M];
        int *matB[N];

        init_mat(matA, M, N, 0);
        init_mat(matB, N, K, 1);

        A_flat = calloc(nprocs * sizeA, sizeof(int));

        for(int p = 0; p < nprocs; p++)
            for(int i = 0; i < rows_n; i++) {
                int gi = p * rows_n + i;
                if(gi < M)
                    for(int j = 0; j < N; j++)
                        A_flat[p*sizeA + i*N_pad + j] = matA[gi][j];
            }

        for(int i = 0; i < N; i++)
            for(int j = 0; j < K; j++)
                B_flat[i*K_pad + j] = matB[i][j];

        C_flat = calloc(nprocs * sizeC, sizeof(int));

        for(int i = 0; i < M; i++) free(matA[i]);
        for(int i = 0; i < N; i++) free(matB[i]);

        printf("Starting Computation...\n");
        set_clock();
    }

    int *buffA = calloc(sizeA, sizeof(int));
    int *buffC = calloc(sizeC, sizeof(int));

    MPI_Bcast(B_flat, N_pad*K_pad, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(A_flat, sizeA, MPI_INT, buffA, sizeA, MPI_INT, 0, MPI_COMM_WORLD);

    for(int tr=0; tr<rows_n/TILE_AB; tr++)
        for(int tc=0; tc<K_pad/TILE_AB; tc++)
            for(int k=0; k<N_pad/TILE_AB; k++)
                for(int I=0; I<TILE_SIZE; I++) {

                    int tile[TILE_SIZE]={0};

                    for(int n=0;n<TILE_AB;n++){
                        int idxA=(tr*TILE_AB+I*2)*N_pad + k*TILE_AB+n;
                        int A0=buffA[idxA];
                        int A1=buffA[idxA+N_pad];

                        for(int J=0;J<TILE_SIZE;J++){
                            int idxB=(k*TILE_AB+n)*K_pad + tc*TILE_AB+J*2;
                            int B0=B_flat[idxB];
                            int B1=B_flat[idxB+1];
                            tile[J]+=A0*B0+A0*B1+A1*B0+A1*B1;
                        }
                    }

                    for(int J=0;J<TILE_SIZE;J++)
                        buffC[(tr*TILE_SIZE+I)*(K_pad/2)+(tc*TILE_SIZE+J)]+=tile[J];
                }

    MPI_Gather(buffC, sizeC, MPI_INT, C_flat, sizeC, MPI_INT, 0, MPI_COMM_WORLD);

    free(buffA);
    free(buffC);
    free(B_flat);

    if(rank==0){
        double t=elapsed_time();

        int *matC[M/2];
        init_mat(matC,M/2,K/2,-1);

        int rows_pp=rows_n/2;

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