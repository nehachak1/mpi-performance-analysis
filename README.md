# MPI Performance Analysis

> How communication patterns affect the speed and scalability of MPI and hybrid MPI + OpenMP programs.

## Results

Communication patterns with 16 processes, a model size of 1,000,000 and 10 rounds:

| Program | Approach | Time (s) |
|---|---|---|
| A | One element per message | 38.60 |
| B | Chunked messages | 0.473 |
| C | Non-blocking messages | 0.503 |
| **D** | **MPI collectives** | **0.149** |

Sending data in chunks made the program about **82× faster**, and collectives made it about 3× faster again. Non-blocking messages did not help, because the program had little computation to overlap with communication.

For 4096 × 4096 matrix multiplication, the MPI version reached a **17× speedup on 64 processes**. The full analysis is in the [report](a2_12.pdf).

## Overview

The first part compares four ways to distribute a model from a server to its workers and collect the results. The second applies the same ideas to Reducing Matrix Multiplication (RMM), first with MPI alone and then with MPI between processes and OpenMP threads within them.

## Features

- Four versions of the same exchange, from single-element messages to collectives
- Matrix multiplication using `MPI_Scatter`, `MPI_Bcast` and `MPI_Gather`
- Cache-friendly tiling
- Hybrid MPI + OpenMP version with a configurable number of threads

## Tech Stack

C, MPI, OpenMP, EPFL's SCITAS cluster

## How to Run

You need an MPI implementation such as Open MPI, and a compiler with OpenMP support. Compile the programs directly with `mpicc`:

```bash
git clone https://github.com/nehachak1/MPI-Parallel-Computing-Performance-Analysis.git
cd MPI-Parallel-Computing-Performance-Analysis

mpicc -std=gnu99 -O3 progD.c -o progD -lm
mpirun -np 4 ./progD 10 1000000

mpicc -std=gnu99 -O3 -fopenmp rmm_openmp_mpi.c -o rmm_hybrid -lm
mpirun -np 4 ./rmm_hybrid 1024 1024 1024 0 4
```

| Program | Arguments |
|---|---|
| `prog0`, `progA`, `progD` | `rounds size` |
| `progB`, `progC` | `rounds size B1 B2` (chunk sizes) |
| `rmm` | `M N K debug` |
| `rmm_openmp_mpi` | `M N K debug threads` |

M, N and K must be even.

## Project Structure

```text
├── prog0.c              serial version
├── progA.c – progD.c    communication patterns
├── rmm.c                matrix multiplication with MPI
├── rmm_openmp_mpi.c     hybrid version
├── function.h, utility.h
└── a2_12.pdf            report
```

## Team

- Neha Chakraborty
- Guillaume Marie Lepin

## Course Context

Built for **CS-302 Parallelism and Concurrency** at EPFL.
