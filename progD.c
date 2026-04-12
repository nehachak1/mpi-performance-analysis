/*
============================================================================
Filename    : progD.c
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
        printf("Invalid input! Usage: ./progD <nrounds> <size>\n");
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
        for(int i = 0; i < size; i++)
            model[i] = next_rand(generator) * MAX_VAL;
        free_rand(generator);
    }

    int chunk = size / nprocs;
    int remainder = size % nprocs;

    int *counts = malloc(nprocs * sizeof(int));
    int *displs = malloc(nprocs * sizeof(int));

    int offset = 0;
    for(int p = 0; p < nprocs; p++) {
        counts[p] = chunk + (p < remainder ? 1 : 0);
        displs[p] = offset;
        offset += counts[p];
    }

    int local_size = counts[rank];
    int *local = malloc(local_size * sizeof(int));
    int *out = calloc(size, sizeof(int));
    int *result = NULL;

    if(rank == 0)
        result = calloc(size, sizeof(int));

    set_clock();

    for(int round = 0; round < nrounds; round++) {

        MPI_Scatterv(model, counts, displs, MPI_INT,
                     local, local_size, MPI_INT,
                     0, MPI_COMM_WORLD);

        compute(local, out, local_size, size);

        MPI_Reduce(out, result, size, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

        if(rank == 0) {
            for(int i = 0; i < size; i++) {
                model[i] += result[i];
                result[i] = 0;
            }
        }

        for(int i = 0; i < size; i++)
            out[i] = 0;
    }

    if(rank == 0) {
        double totaltime = elapsed_time();
        printf("- Using %d procs for %d iterations on %d size: %.3gs.\n",
               nprocs, nrounds, size, totaltime);

        write_csv(&model, 1, size, "model.csv");
        free(model);
        free(result);
    }

    free(local);
    free(out);
    free(counts);
    free(displs);

    MPI_Finalize();
    return 0;
}