/*
============================================================================
Filename    : progA.c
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
    int nrounds, size;

    if(argc != 3) {
        printf("Invalid input! Usage: ./progA <nrounds> <size>\n");
        return 1;
    }

    nrounds = atoi(argv[1]);
    size = atoi(argv[2]);

    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    int *model = NULL;

    if(rank == 0) {
        model = malloc(size * sizeof(int));
        rand_gen generator = init_rand(0);
        for(int i = 0; i < size; i++) {
            model[i] = next_rand(generator) * MAX_VAL;
        }
        free_rand(generator);
    }

    set_clock();

    int chunk = size / (nprocs - 1);
    int remainder = size % (nprocs - 1);

    for(int round = 0; round < nrounds; round++) {

        if(rank == 0) {
            // send model elements one by one
            int offset = 0;
            for(int p = 1; p < nprocs; p++) {
                
                int local_size;
                if (p == nprocs -1) {
                    local_size = chunk + remainder;
                } else {
                    local_size = chunk;
                }

                for(int i = 0; i < local_size; i++) {
                    MPI_Send(&model[offset + i], 1, MPI_INT, p, 0, MPI_COMM_WORLD);
                }
                offset += local_size;
            }

            int *result = calloc(size, sizeof(int));

            // receive results
            for(int p = 1; p < nprocs; p++) {
                for(int i = 0; i < size; i++) {
                    int val;
                    MPI_Recv(&val, 1, MPI_INT, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    result[i] += val;
                }
            }

            // update model
            for(int i = 0; i < size; i++) {
                model[i] += result[i];
            }

            free(result);

        } else {
            int local_size = chunk + (rank == nprocs-1 ? remainder : 0);
            int *local = malloc(local_size * sizeof(int));
            int *out = calloc(size, sizeof(int));

            for(int i = 0; i < local_size; i++) {
                MPI_Recv(&local[i], 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }

            compute(local, out, local_size, size);

            for(int i = 0; i < size; i++) {
                MPI_Send(&out[i], 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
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