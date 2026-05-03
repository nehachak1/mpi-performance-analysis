/*
============================================================================
Filename    : progC.c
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
        printf("Invalid input! Usage: ./progC <nrounds> <size> <B1> <B2>\n");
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

            int max_send_msgs = (size / B1 + 2) * (nprocs - 1);
            MPI_Request *send_reqs = malloc(max_send_msgs * sizeof(MPI_Request));
            int scount = 0;

            for(int p = 1; p < nprocs; p++) {
                int local_size = chunk + (p == nprocs-1 ? remainder : 0);

                for(int i = 0; i < local_size; i += B1) {
                    int send_size = (i + B1 <= local_size) ? B1 : (local_size - i);

                    MPI_Isend(&model[offset + i], send_size, MPI_INT,
                              p, 0, MPI_COMM_WORLD, &send_reqs[scount++]);
                }

                offset += local_size;
            }

            MPI_Waitall(scount, send_reqs, MPI_STATUSES_IGNORE);
            free(send_reqs);

            int *result = calloc(size, sizeof(int));

            int max_recv_msgs = (size / B2 + 2) * (nprocs - 1);
            MPI_Request *recv_reqs = malloc(max_recv_msgs * sizeof(MPI_Request));
            int *recv_buf = malloc(max_recv_msgs * B2 * sizeof(int));

            int rcount = 0;

            for(int p = 1; p < nprocs; p++) {
                for(int i = 0; i < size; i += B2) {

                    int recv_size = (i + B2 <= size) ? B2 : (size - i);

                    MPI_Irecv(&recv_buf[rcount * B2], recv_size, MPI_INT,
                              p, 0, MPI_COMM_WORLD, &recv_reqs[rcount]);

                    rcount++;
                }
            }

            MPI_Waitall(rcount, recv_reqs, MPI_STATUSES_IGNORE);

            rcount = 0;
            for(int p = 1; p < nprocs; p++) {
                for(int i = 0; i < size; i += B2) {

                    int recv_size = (i + B2 <= size) ? B2 : (size - i);

                    for(int j = 0; j < recv_size; j++) {
                        result[i + j] += recv_buf[rcount * B2 + j];
                    }

                    rcount++;
                }
            }

            for(int i = 0; i < size; i++)
                model[i] += result[i];

            free(result);
            free(recv_reqs);
            free(recv_buf);

        } else {

            int local_size = chunk + (rank == nprocs-1 ? remainder : 0);

            int *local = malloc(local_size * sizeof(int));
            int *out = calloc(size, sizeof(int));

            int max_recv = (local_size / B1 + 2);
            MPI_Request *recv_reqs = malloc(max_recv * sizeof(MPI_Request));
            int rcount = 0;

            for(int i = 0; i < local_size; i += B1) {
                int recv_size = (i + B1 <= local_size) ? B1 : (local_size - i);

                MPI_Irecv(&local[i], recv_size, MPI_INT,
                          0, 0, MPI_COMM_WORLD, &recv_reqs[rcount++]);
            }

            MPI_Waitall(rcount, recv_reqs, MPI_STATUSES_IGNORE);
            free(recv_reqs);

            compute(local, out, local_size, size);

            int max_send = (size / B2 + 2);
            MPI_Request *send_reqs = malloc(max_send * sizeof(MPI_Request));
            int scount = 0;

            for(int i = 0; i < size; i += B2) {
                int send_size = (i + B2 <= size) ? B2 : (size - i);

                MPI_Isend(&out[i], send_size, MPI_INT,
                          0, 0, MPI_COMM_WORLD, &send_reqs[scount++]);
            }

            MPI_Waitall(scount, send_reqs, MPI_STATUSES_IGNORE);
            free(send_reqs);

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