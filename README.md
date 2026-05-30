# MPI and Hybrid Parallel Computing: Performance and Scalability Analysis

## Overview

This assignment investigates the performance and scalability of distributed-memory and hybrid parallel computing techniques using MPI and OpenMP. The focus is on communication optimization, workload distribution, matrix multiplication, and the comparison of different parallel programming models on HPC systems.

## Part 1: MPI Communication Optimizations

### Program A – Baseline MPI Implementation
- Element-by-element communication between processes.
- Analysis of communication overhead and scalability limitations.

### Program B – Chunked Communication
- Introduction of chunk-based message transfers.
- Reduction of communication latency and message count.
- Evaluation of optimal chunk sizes.

### Program C – Non-Blocking Communication
- Use of asynchronous MPI communication.
- Attempted overlap of computation and communication.
- Comparison against blocking communication approaches.

### Program D – MPI Collective Operations
- Implementation using MPI collective functions.
- Improved scalability through optimized communication patterns.
- Performance analysis across varying process counts and model sizes.

## Part 2: Parallel Matrix Multiplication (RMM)

### Program E – MPI-Based RMM
- Distributed matrix multiplication using MPI.
- Workload distribution with MPI_Scatter, MPI_Bcast, and MPI_Gather.
- Cache-aware optimizations and tiled computation.
- Scalability evaluation for different matrix sizes.

### Program F – Hybrid MPI + OpenMP RMM
- Combination of MPI for inter-node parallelism and OpenMP for intra-node parallelism.
- Investigation of thread-process configurations.
- Performance comparison against pure MPI and pure OpenMP implementations.

## Technologies Used

- C Programming Language
- MPI (Message Passing Interface)
- OpenMP
- SCITAS Cluster
- High-Performance Computing (HPC)

## Key Concepts

- Distributed Memory Parallelism
- Shared Memory Parallelism
- MPI Collectives
- Non-Blocking Communication
- Communication Overhead
- Scalability Analysis
- Load Balancing
- Cache Optimization
- Hybrid MPI + OpenMP Programming

## Results

The experiments demonstrate that communication optimization significantly impacts distributed application performance. Chunked communication and MPI collective operations provide substantial speedups over naive message-passing approaches. For matrix multiplication, MPI performs better on large-scale problems, while OpenMP is more efficient for smaller workloads. The hybrid MPI + OpenMP implementation achieves the best balance between communication efficiency and computational scalability.

## Authors

- Neha Chakraborty
- Guillaume Marie Lepin
