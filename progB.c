/*
============================================================================
Filename    : progB.c
Author      : Guillaume Lepin & Neha Chakraborty
SCIPER		: 381189 & 373384
============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#include "function.h"
#include "utility.h"

int main(int argc, char *argv[]) {
    int nrounds, size, B1, B2;

    if(argc != 5) {
        printf("Invalid input! Usage: ./progB <nrounds> <size> <B1> <B2>\n");
        return 1;
    }

    nrounds = atoi(argv[1]);
    size = atoi(argv[2]);
    B1 = atoi(argv[3]);
    B2 = atoi(argv[4]);

    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int *model = NULL;

    if(rank == 0) {
        model = malloc(size * sizeof(int));
        rand_gen generator = init_rand(0);
        for(int i = 0; i < size; i++)
            model[i] = next_rand(generator) * MAX_VAL;
        free_rand(generator);
    }

    int chunk = size / (nprocs - 1);
    int remainder = size % (nprocs - 1);

    set_clock();

    for(int round = 0; round < nrounds; round++) {

        if(rank == 0) {
            int offset = 0;

            // send
            for(int p = 1; p < nprocs; p++) {
                int local_size = chunk + (p == nprocs-1 ? remainder : 0);

                for(int i = 0; i < local_size; i += B1) {
                    int send_size = (i + B1 <= local_size) ? B1 : (local_size - i);
                    MPI_Send(&model[offset + i], send_size, MPI_INT, p, 0, MPI_COMM_WORLD);
                }
                offset += local_size;
            }

            int *result = calloc(size, sizeof(int));
            int *tmp = malloc(size * sizeof(int));

            // receive and accumulate
            for(int p = 1; p < nprocs; p++) {
                for(int i = 0; i < size; i += B2) {
                    int recv_size = (i + B2 <= size) ? B2 : (size - i);

                    MPI_Recv(&tmp[i], recv_size, MPI_INT, p, 0,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                    for(int j = 0; j < recv_size; j++)
                        result[i + j] += tmp[i + j];
                }
            }

            for(int i = 0; i < size; i++)
                model[i] += result[i];

            free(result);
            free(tmp);

        } else {
            int local_size = chunk + (rank == nprocs-1 ? remainder : 0);

            int *local = malloc(local_size * sizeof(int));
            int *out = calloc(size, sizeof(int));

            // receive
            for(int i = 0; i < local_size; i += B1) {
                int recv_size = (i + B1 <= local_size) ? B1 : (local_size - i);
                MPI_Recv(&local[i], recv_size, MPI_INT, 0, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }

            compute(local, out, local_size, size);

            // send
            for(int i = 0; i < size; i += B2) {
                int send_size = (i + B2 <= size) ? B2 : (size - i);
                MPI_Send(&out[i], send_size, MPI_INT, 0, 0, MPI_COMM_WORLD);
            }

            free(local);
            free(out);
        }
    }

    if(rank == 0) {
        double totaltime = elapsed_time();
        printf("- Using %d procs for %d iterations on %d size: %.3gs.\n",
               nprocs, nrounds, size, totaltime);

        write_csv(&model, 1, size, "model.csv");
        free(model);
    }

    MPI_Finalize();
    return 0;
}