# How to compile
!nvcc -O3 -Xcompiler=-fopenmp binary_search.cu -o binary_search

# OpenMP
Uses openMP to time and manage parallel CPU implementation

# Benchmarking process
Benchmarks by creating a list of even nums and selecting targets at random.
We use rand() % (2 * n) to have approximately half and half of searches be correct.