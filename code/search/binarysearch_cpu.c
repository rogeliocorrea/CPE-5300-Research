
#include "binary_search.h"
#include <omp.h>

//Basic binary search
int binary_search_cpu(const int *arr, int size, int target) {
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

// Multiple search, one after the other
void binary_search_cpu_multiple(const int *arr, int size, const int *targets,
                                int numTargets, int *results) {
    
    for (int i = 0; i < numTargets; i++) {
        results[i] = binary_search_cpu(arr, size, targets[i]);
    }
}

// Multi search in parallel
void binary_search_cpu_parallel(const int *arr, int size, const int *targets,
                                    int numTargets, int *results, int numThreads) {

    #pragma omp parallel for num_threads(numThreads)
    for (int i = 0; i < numTargets; i++) {
        results[i] = binary_search_cpu(arr, size, targets[i]);
    }
}
