
#ifndef BINARY_SEARCH_H
#define BINARY_SEARCH_H

#include <omp.h>

#ifdef __cplusplus
extern "C" {
#endif

int binary_search_cpu(
    const int *arr,
    int size,
    int target
);

void binary_search_cpu_multiple(
    const int *arr,
    int size,
    const int *targets,
    int numTargets,
    int *results
);

void binary_search_cpu_parallel(
    const int *arr,
    int size,
    const int *targets,
    int numTargets,
    int *results,
    int numThreads
);

void binary_search_gpu(
    const int *d_arr,
    int size,
    const int *d_targets,
    int numTargets,
    int *d_results,
    int threadsPerBlock
);

#ifdef __cplusplus
}
#endif

#endif
