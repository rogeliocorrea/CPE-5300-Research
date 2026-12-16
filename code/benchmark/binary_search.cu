#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <cuda_runtime.h>


// Binary search 
int binary_search(const int *arr, int size, int target) {
    int left = 0;
    int right = size - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;

        if (arr[mid] == target)
            return mid;

        if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid - 1;
    }

    return -1;
}


// Sequential binary search
void binary_search_cpu_sequential(const int *arr, int size, const int *targets,
                              int num_targets, int *results) {
    for (int i = 0; i < num_targets; i++) {
        results[i] = binary_search(
            arr, size, targets[i]
        );
    }
}


// Parallel binary search using OpenMP
void binary_search_cpu_parallel(const int *arr, int size, const int *targets,
                                  int num_targets, int *results, int num_threads) {

    #pragma omp parallel for num_threads(num_threads)
    for (int i = 0; i < num_targets; i++) {
        results[i] = binary_search(
            arr, size, targets[i]
        );
    }
}


// GPU Binary search helper
__global__ void binary_search_gpu_helper(const int *arr, int size, const int *targets,
                                            int num_targets, int *results) {
    
    // Get thread IDs
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // End extra threads
    if (tid >= num_targets) return;

    // Pick targets
    int target = targets[tid];

    // Usual binary search
    int left = 0;
    int right = size - 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;

        if (arr[mid] == target) {
            results[tid] = mid;
            return;
        }

        if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid - 1;
    }

    results[tid] = -1;
}


// GPU Binary search wrapper
void binary_search_gpu(const int *d_arr, int size, const int *d_targets,
                        int num_targets, int *d_results, int threads_per_block) {
    
    int blocks = (num_targets - 1) / threads_per_block + 1;

    binary_search_gpu_helper<<<blocks, threads_per_block>>>(
        d_arr,
        size,
        d_targets,
        num_targets,
        d_results);
}



// Benchmark
void benchmark(int n, int num_targets, int cpu_threads, int threads_per_block) {

    size_t arr_bytes = (size_t)n * sizeof(int);
    size_t result_bytes = (size_t)num_targets * sizeof(int);

    // Allocate CPU memory
    int *arr = (int *)malloc(arr_bytes);
    int *targets = (int *)malloc(result_bytes);

    int *sequential_cpu_results = (int *)malloc(result_bytes);
    int *parallel_cpu_results = (int *)malloc(result_bytes);
    int *gpu_results = (int *)malloc(result_bytes);

    if (arr == NULL || targets == NULL || sequential_cpu_results == NULL ||
        parallel_cpu_results == NULL || gpu_results == NULL) {
        printf("CPU malloc failed\n");
        exit(1);
    }

    // Generate sorted array of even nums
    for (int i = 0; i < n; i++) {
        arr[i] = i * 2;
    }

    // Generate random search targets
    srand(11);

    for (int i = 0; i < num_targets; i++) {
        targets[i] = rand() % (2 * n);
    }

    // Allocate GPU memory
    int *d_arr;
    int *d_targets;
    int *d_results;

    cudaMalloc(&d_arr, arr_bytes);

    if (cudaGetLastError() != cudaSuccess) {
        printf("GPU arr malloc failed\n");
        exit(1);
    }

    cudaMalloc(&d_targets, result_bytes);

    if (cudaGetLastError() != cudaSuccess) {
        printf("GPU targets malloc failed\n");
        exit(1);
    }

    cudaMalloc(&d_results, result_bytes);

    if (cudaGetLastError() != cudaSuccess) {
        printf("GPU results malloc failed\n");
        exit(1);
    }

    // Sequential CPU
    //-----------------------------
    double start = omp_get_wtime();

    binary_search_cpu_sequential(arr, n, targets, num_targets, sequential_cpu_results);

    double sequential_time = (omp_get_wtime() - start) * 1000.0;


    // Parallel CPU
    //-----------------------------
    start = omp_get_wtime();

    binary_search_cpu_parallel(arr, n, targets, num_targets,
                                parallel_cpu_results, cpu_threads);

    double parallel_cpu_time = (omp_get_wtime() - start) * 1000.0;


    // GPU
    //-----------------------------
    double gpu_start = omp_get_wtime();

    cudaMemcpy(d_arr, arr, arr_bytes, cudaMemcpyHostToDevice);

    if (cudaGetLastError() != cudaSuccess) {
        printf("arr host to device send failed\n");
        exit(1);
    }

    cudaMemcpy(d_targets, targets, result_bytes, cudaMemcpyHostToDevice);

    if (cudaGetLastError() != cudaSuccess) {
        printf("targets host to device failed\n");
        exit(1);
    }

    binary_search_gpu(d_arr, n, d_targets, num_targets,
                        d_results, threads_per_block);

    if (cudaGetLastError() != cudaSuccess) {
        printf("GPU binary search failed\n");
        exit(1);
    }

    cudaMemcpy(gpu_results, d_results, result_bytes, cudaMemcpyDeviceToHost);

    if (cudaGetLastError() != cudaSuccess) {
        printf("results device to host failed\n");
        exit(1);
    }

    double gpu_time = (omp_get_wtime() - gpu_start) * 1000.0;

    // Result verification
    for (int i = 0; i < num_targets; i++) {
        int expected = -1;

        if (targets[i] % 2 == 0) expected = targets[i] / 2; // Calculate the expected result

        // Check the result against the lists
        if (sequential_cpu_results[i] != expected ||
            parallel_cpu_results[i] != expected ||
            gpu_results[i] != expected) {

            printf("Incorrect result at target %d\n", i);
            exit(1);
        }
    }

printf("All search results correct\n");



    // Print results
    //-------------------------------
    printf("Array size:        %d\n", n);
    printf("Number of targets: %d\n", num_targets);
    printf("CPU threads:       %d\n", cpu_threads);
    printf("GPU block size:    %d\n", threads_per_block);

    printf("\nExecution times:\n");

    printf("Sequential CPU:   %.6f ms\n", sequential_time);
    printf("Parallel CPU:     %.6f ms\n", parallel_cpu_time);
    printf("GPU total:        %.6f ms\n", gpu_time);

    printf("\nSpeedups:\n");

    printf("Parallel CPU vs sequential CPU: %.3fx\n", sequential_time / parallel_cpu_time);

    printf("GPU vs sequential CPU:          %.3fx\n", sequential_time / gpu_time);

    printf("GPU vs parallel CPU:            %.3fx\n", parallel_cpu_time / gpu_time);

    // Free
    //---------------------------
    cudaFree(d_arr);

    if (cudaGetLastError() != cudaSuccess) {
        printf("CUDA arr free failed\n");
        exit(1);
    }

    cudaFree(d_targets);
    
    if (cudaGetLastError() != cudaSuccess) {
        printf("CUDA targets free failed\n");
        exit(1);
    }

    cudaFree(d_results);

    
    if (cudaGetLastError() != cudaSuccess) {
        printf("CUDA results free failed\n");
        exit(1);
    }

    free(arr);
    free(targets);
    free(sequential_cpu_results);
    free(parallel_cpu_results);
    free(gpu_results);
}


int main()
{
    int n = 1048576;
    int cpu_threads = 28;
    int threads_per_block = 1024; //RTX 5080 maximum
    int num_targets = 4096;

    benchmark(n, num_targets, cpu_threads, threads_per_block);

    num_targets = 16384;
    benchmark(n, num_targets, cpu_threads, threads_per_block);

    num_targets = 65536;
    benchmark(n, num_targets, cpu_threads, threads_per_block);

    num_targets = 262144;
    benchmark(n, num_targets, cpu_threads, threads_per_block);

    num_targets = 1048576;
    benchmark(n, num_targets, cpu_threads, threads_per_block);

    return 0;
}
