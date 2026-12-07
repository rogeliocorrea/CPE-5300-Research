#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#include "binarysearch.h"



int main() {
    int n = 1048576; // Numbers in array
    int num_targets = 65536;
    int cpu_threads = 8;
    int threadsPerBlock = 256;

    size_t arr_bytes = n * sizeof(int); //Size of sorted array
    size_t target_bytes = num_targets * sizeof(int); // Size of expected results list


    // Sorted array of even numbers
    for (int i = 0; i < n; i++) {
            arr[i] = i * 2;
        }
    

    //Generate random targets
    srand(11);

    for (int i = 0; i < numTargets; i++) {
        targets[i] = rand() % (2 * n);
    }

    int *arr = (int *)malloc(arr_bytes);
    int *targets = (int *)malloc(target_bytes);
    int *seqResults = (int *)malloc(target_bytes);
    int *parResults = (int *)malloc(target_bytes);
    int *gpuResults = (int *)malloc(target_bytes);

    //Check that malloc hasn't failed

    //Allocate GPU memory
    int *d_arr, *d_targets, *d_results;

    cudaMalloc(&d_arr, arr_bytes);
    cudaMalloc(&d_targets, target_bytes);
    cudaMalloc(&d_results, target_bytes);

    //Sequential CPU benchmark

    double start = omp_get_wtime();

    binary_search_batch_cpu(arr, n, targets, num_targets, seqResults);

    double end = omp_get_wtime();
    double elapsed_ms = (end - start) * 1000.0;
    printf("Sequential CPU time: %.6f ms\n", elapsed_ms);


    //Parallel CPU benchmark

    double start = omp_get_wtime();

    binary_search_parallel_cpu(arr, n, targets, num_targets, parResults, cpu_threads);

    double end = omp_get_wtime();
    double elapsed_ms = (end - start) * 1000.0;
    printf("Parallel CPU time: %.6f ms\n", elapsed_ms);

    //GPU benchmark

    double start = omp_get_wtime();

    cudaMemcpy(d_arr, arr, arr_bytes, cudaMemcpyHostToDevice);

    cudaMemcpy(d_targets, targets, target_bytes, cudaMemcpyHostToDevice);

    binary_search_gpu(d_arr, n, d_targets, num_targets, d_results, threadsPerBlock);

    cudaMemcpy(gpuResults, d_results, target_bytes, cudaMemcpyDeviceToHost);

    double end = omp_get_wtime();
    double elapsed_ms = (end - start) * 1000.0;
    printf("GPU time: %.6f ms\n", elapsed_ms);

    //Add a way to save results

    //Free
    cudaFree(d_arr);
    cudaFree(d_targets);
    cudaFree(d_results);

    free(arr);
    free(targets);
    free(seqResults);
    free(parResults);
    free(gpuResults);

    return 0;

}
