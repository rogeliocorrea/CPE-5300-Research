#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <cuda_runtime.h>

// CUDA error checking
#define CUDA_CHECK(call) do {                         \
    cudaError_t err = (call);                          \
    if (err != cudaSuccess) {                         \
        fprintf(stderr, "CUDA error: %s (line %d)\n",  \
                cudaGetErrorString(err), __LINE__);    \
        exit(EXIT_FAILURE);                           \
    }                                                 \
} while (0)


// ========================================
// BINARY SEARCH CPU HELPER
// ========================================

int binary_search(const int *arr, int size, int target) {
    int low = 0;
    int high = size - 1;

    while (low <= high) {
        int mid = low + (high - low) / 2;

        if (arr[mid] == target)
            return mid;

        if (arr[mid] < target)
            low = mid + 1;
        else
            high = mid - 1;
    }

    return -1;
}


// ========================================
// SEQUENTIAL BINARY SEARCH
// ========================================

void binary_search_cpu_sequential(const int *arr, int size, const int *targets,
                              int numTargets, int *results) {
    for (int i = 0; i < numTargets; i++) {
        results[i] = binary_search(
            arr, size, targets[i]
        );
    }
}


// ========================================
// PARALLEL BINARY SEARCH
// ========================================

void binary_search_cpu_parallel(const int *arr, int size, const int *targets,
                                  int numTargets, int *results, int numThreads) {
    #pragma omp parallel for num_threads(numThreads)
    for (int i = 0; i < numTargets; i++) {
        results[i] = binary_search(
            arr, size, targets[i]
        );
    }
}


// ========================================
// GPU BINARY SEARCH HELPER
// ========================================

__global__ void binary_search_gpu_helper(const int *arr, int size, const int *targets,
                                        int numTargets,int *results) {
    
    // Get thread IDs
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // End extra threads
    if (tid >= numTargets) return;

    // Pick targets
    int target = targets[tid];

    // Usual binary search
    int low = 0;
    int high = size - 1;

    while (low <= high) {
        int mid = low + (high - low) / 2;

        if (arr[mid] == target) {
            results[tid] = mid;
            return;
        }

        if (arr[mid] < target)
            low = mid + 1;
        else
            high = mid - 1;
    }

    results[tid] = -1;
}


// ========================================
// GPU BINARY SEARCH WRAPPER
// ========================================

void binary_search_gpu(const int *d_arr, int size, const int *d_targets,
                        int numTargets, int *d_results, int threadsPerBlock) {
    
    int blocks = (numTargets - 1) / threadsPerBlock + 1;

    binary_search_gpu_helper<<<blocks, threadsPerBlock>>>(
        d_arr,
        size,
        d_targets,
        numTargets,
        d_results);
}


// ========================================
// BENCHMARK
// ========================================

void benchmark(int n, int numTargets, int cpuThreads,
                int threadsPerBlock, int repetitions) {

    size_t arrBytes = (size_t)n * sizeof(int);
    size_t queryBytes = (size_t)numTargets * sizeof(int);

    // Allocate CPU memory
    int *arr = (int *)malloc(arrBytes);
    int *targets = (int *)malloc(queryBytes);

    int *seqResults = (int *)malloc(queryBytes);
    int *parResults = (int *)malloc(queryBytes);
    int *gpuResults = (int *)malloc(queryBytes);

    if (!arr || !targets || !seqResults ||
        !parResults || !gpuResults) {
        fprintf(stderr, "CPU allocation failed\n");
        exit(EXIT_FAILURE);
    }

    // Generate sorted array of even nums
    for (int i = 0; i < n; i++) {
        arr[i] = i * 2;
    }

    // Generate random search targets
    srand(11);

    for (int i = 0; i < numTargets; i++) {
        targets[i] = rand() % (2 * n);
    }

    // Allocate GPU memory
    int *d_arr;
    int *d_targets;
    int *d_results;

    CUDA_CHECK(cudaMalloc(&d_arr, arrBytes));
    CUDA_CHECK(cudaMalloc(&d_targets, queryBytes));
    CUDA_CHECK(cudaMalloc(&d_results, queryBytes));

    // Disable dynamic OpenMP thread adjustment
    omp_set_dynamic(0);


    // ========================================
    // WARM UP
    // ========================================

    binary_search_cpu_sequential(
        arr, n, targets, numTargets, seqResults
    );

    binary_search_cpu_parallel(
        arr, n, targets, numTargets,
        parResults, cpuThreads
    );

    CUDA_CHECK(cudaMemcpy(
        d_arr, arr, arrBytes,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_targets, targets, queryBytes,
        cudaMemcpyHostToDevice
    ));

    binary_search_gpu(
        d_arr, n, d_targets, numTargets,
        d_results, threadsPerBlock
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());


    // ========================================
    // BENCHMARK TIMING VARIABLES
    // ========================================

    double seqTotal = 0.0;
    double parTotal = 0.0;

    double gpuTotal = 0.0;

    bool correct = true;


    // ========================================
    // BENCHMARK LOOP
    // ========================================

    for (int trial = 0; trial < repetitions; trial++) {

        // Sequential CPU
        double start = omp_get_wtime();

        binary_search_cpu_sequential(
            arr, n, targets, numTargets, seqResults
        );

        seqTotal += (omp_get_wtime() - start) * 1000.0;


        // Parallel CPU
        start = omp_get_wtime();

        binary_search_cpu_parallel(
            arr, n, targets, numTargets,
            parResults, cpuThreads
        );

        parTotal += (omp_get_wtime() - start) * 1000.0;


        // GPU end-to-end
        double gpuStart = omp_get_wtime();

        CUDA_CHECK(cudaMemcpy(
            d_arr, arr, arrBytes,
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaMemcpy(
            d_targets, targets, queryBytes,
            cudaMemcpyHostToDevice
        ));

        // Launch kernel
        binary_search_gpu(
            d_arr, n, d_targets, numTargets,
            d_results, threadsPerBlock
        );

        CUDA_CHECK(cudaGetLastError());

        // Retrieve results
        CUDA_CHECK(cudaMemcpy(
            gpuResults, d_results, queryBytes,
            cudaMemcpyDeviceToHost
        ));

        gpuTotal +=
            (omp_get_wtime() - gpuStart) * 1000.0;


        // Verify results outside timed sections
        for (int i = 0; i < numTargets; i++) {

            // Even targets exist at index target / 2
            int expected =
                targets[i] % 2 == 0 ? targets[i] / 2 : -1;

            if (seqResults[i] != expected ||
                parResults[i] != expected ||
                gpuResults[i] != expected) {

                fprintf(stderr,
                        "Incorrect result at query %d\n", i);

                correct = false;
                break;
            }
        }

        if (!correct)
            break;
    }


    // ========================================
    // OUTPUT RESULTS
    // ========================================

    if (!correct) {
        fprintf(stderr, "Benchmark validation failed\n");
        exit(EXIT_FAILURE);
    }

    double seqMs = seqTotal / repetitions;
    double parMs = parTotal / repetitions;

    double gpuMs = gpuTotal / repetitions;


    printf("\n====================================\n");
    printf("BINARY SEARCH BENCHMARK\n");
    printf("====================================\n");

    printf("Array size:       %d\n", n);
    printf("Number of targets:%d\n", numTargets);
    printf("CPU threads:      %d\n", cpuThreads);
    printf("GPU block size:   %d\n", threadsPerBlock);
    printf("Repetitions:      %d\n", repetitions);

    printf("\nAverage execution times:\n");

    printf("Sequential CPU:   %.6f ms\n", seqMs);
    printf("Parallel CPU:     %.6f ms\n", parMs);
    printf("GPU total:        %.6f ms\n", gpuMs);

    printf("\nSpeedups:\n");

    printf("Parallel CPU vs sequential CPU: %.3fx\n",
           seqMs / parMs);

    printf("GPU vs sequential CPU:          %.3fx\n",
           seqMs / gpuMs);

    printf("GPU vs parallel CPU:            %.3fx\n",
           parMs / gpuMs);

    printf("\nResults correct: Yes\n");

    // Determine fastest implementation
    if (seqMs <= parMs && seqMs <= gpuMs)
        printf("Fastest device: Sequential CPU\n");
    else if (parMs <= gpuMs)
        printf("Fastest device: Parallel CPU\n");
    else
        printf("Fastest device: GPU\n");

    printf("====================================\n");


    // ========================================
    // FREE MEMORY
    // ========================================

    CUDA_CHECK(cudaFree(d_arr));
    CUDA_CHECK(cudaFree(d_targets));
    CUDA_CHECK(cudaFree(d_results));

    free(arr);
    free(targets);
    free(seqResults);
    free(parResults);
    free(gpuResults);
}


// ========================================
// MAIN
// ========================================

int main(int argc, char **argv) {

    // Default benchmark parameters
    int n = 1048576;
    int numTargets = 65536;
    int cpuThreads = 4;
    int threadsPerBlock = 256;
    int repetitions = 10;

    if (n <= 0 || n > 1073741823 ||
        numTargets <= 0 ||
        cpuThreads <= 0 ||
        threadsPerBlock <= 0 ||
        repetitions <= 0) {

        fprintf(stderr, "Invalid benchmark parameters\n");
        return 1;
    }

    // Initialize CUDA and obtain GPU information
    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    if (threadsPerBlock > prop.maxThreadsPerBlock) {
        fprintf(stderr, "GPU block size too large\n");
        return 1;
    }

    printf("GPU: %s\n", prop.name);
    printf("Available CPU processors: %d\n",
           omp_get_num_procs());

    benchmark(
        n,
        numTargets,
        cpuThreads,
        threadsPerBlock,
        repetitions
    );

    return 0;
}
