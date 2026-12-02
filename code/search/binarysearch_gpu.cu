
#include <cuda_runtime.h>
#include "binary_search.h"

__global__ void binary_search_kernel(const int *arr, int n, const int *targets,
                                        int numTargets, int *results) {

    //Usual thread identification
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    //Assign each thread a target
    if (tid >= numTargets)
        return;
    int target = targets[tid];

    //Basic binary search
    int left = 0;
    int right = n - 1;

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

void binary_search_gpu(const int *d_arr, int n, const int *d_targets,
                            int numTargets, int *d_results, int threadsPerBlock) {

    if (numTargets == 0)
        return;

    int blocks = (numTargets + threadsPerBlock - 1) / threadsPerBlock;

    binary_search_kernel<<<blocks, threadsPerBlock>>>(
        d_arr,
        n,
        d_targets,
        numTargets,
        d_results
    );
}
