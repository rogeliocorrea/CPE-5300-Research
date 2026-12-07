//Onesweep: Adinets and Merrill, NVIDIA (2022), https://arxiv.org/abs/2206.01784
//Build: nvcc -std=c++17 -O3 -Xcompiler -pthread sort.cu -o sort
//Run:   ./sort [number_of_keys] [cpu_threads]
//
//The CPU counts all digits first, then sorts tiles in parallel for each byte.
//The GPU benchmark uses CUB, which selects its own radix sort implementation.
//
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

#define RADIX 256u
#define PASSES 4u
#define TILE 256u
#define PARTIAL (1ULL << 32)
#define PREFIX (2ULL << 32)
#define VALUE_MASK 0xffffffffULL
#define DEFAULT_KEYS 1000000u

//
//Onesweep sorts 32-bit keys from the least significant byte to the most
//significant byte. Each byte is a digit with 256 possible values (bins).
//
//1. cpu_onesweep counts every digit in one pass over the input. These counts
//do not change when keys are reordered, so all four passes can reuse them.
//2. It turns each histogram into bin starts: each start is the total number
//of keys in the bins before it.
//3. For each byte, worker threads call cpu_bin. Each worker takes a tile,
//copies its keys locally, counts their digits, and publishes the counts.
//4. For each bin, the worker looks back through earlier tiles, adding their
//counts until it finds a completed prefix. It publishes its own prefix
//for later tiles, then adds the earlier count to the global bin start.
//5. The worker scatters its keys in input order. This keeps each pass stable,
//so the ordering from previous, less significant bytes is preserved.
//cpu_onesweep swaps the input and output buffers after each pass.
//
//Tile states use one atomic 64-bit word per bin: the upper 32 bits say
//empty, PARTIAL (tile count), or PREFIX (count through this tile); the lower
//32 bits hold the count. digit extracts the byte used by the current pass.
//
//gpu_cub_sort benchmarks CUB's GPU radix sort; CUB chooses its algorithm and
//may use Onesweep. main generates shared input, checks the CPU result with
//qsort, and prints timings. now_ms and compare_keys support the benchmark.
//
typedef struct
{
    uint32_t *input;
    uint32_t *output;
    uint32_t n;
    uint32_t tiles;
    uint32_t next_tile;
    uint32_t workers;
    uint32_t pass;
    uint32_t offsets[PASSES][RADIX];
    uint64_t *state;
} cpu_context_t;

uint32_t digit(uint32_t key, uint32_t pass)
{
    return (key >> (8 * pass)) & 255u;
}

void *cpu_bin(void *argument)
{
    cpu_context_t *ctx = (cpu_context_t *)argument;
    uint32_t items[TILE];
    for (;;)
    {
        uint32_t tile = __atomic_fetch_add(&ctx->next_tile, 1, __ATOMIC_RELAXED);
        uint32_t begin, length, i;
        uint32_t count[RADIX] = {0};
        uint32_t position[RADIX];
        uint32_t bin;
        if (tile >= ctx->tiles)
        {
            break;
        }
        begin = tile * TILE;
        length = ctx->n - begin < TILE ? ctx->n - begin : TILE;

        //Keep each tile in memory while counting its digits.
        for (i = 0; i < length; i++)
        {
            items[i] = ctx->input[begin + i];
            count[digit(items[i], ctx->pass)]++;
        }
        //Publish counts so other threads can read them safely.
        for (bin = 0; bin < RADIX; bin++)
        {
            __atomic_store_n(&ctx->state[tile * RADIX + bin], PARTIAL | count[bin], __ATOMIC_RELEASE);
        }

        //Look back through earlier tiles until we find a complete prefix.
        for (bin = 0; bin < RADIX; bin++)
        {
            uint32_t previous = tile;
            uint32_t preceding = 0;
            while (previous > 0)
            {
                uint64_t value;
                previous--;
                while ((value = __atomic_load_n(&ctx->state[previous * RADIX + bin], __ATOMIC_ACQUIRE)) == 0)
                {
                    sched_yield();
                }
                preceding += (uint32_t)(value & VALUE_MASK);
                if ((value >> 32) == 2)
                {
                    break;
                }
            }
            __atomic_store_n(&ctx->state[tile * RADIX + bin], PREFIX | (preceding + count[bin]), __ATOMIC_RELEASE);
            position[bin] = ctx->offsets[ctx->pass][bin] + preceding;
        }
        //Scatter in input order so each digit pass stays stable
        for (i = 0; i < length; i++)
        {
            ctx->output[position[digit(items[i], ctx->pass)]++] = items[i];
        }
    }
    return NULL;
}

void cpu_onesweep(uint32_t *keys, uint32_t n, uint32_t workers)
{
    cpu_context_t ctx;
    uint32_t counts[PASSES][RADIX] = {{0}};
    pthread_t *threads;
    uint32_t *scratch;
    uint32_t i;
    uint32_t pass, bin, worker;
    if (!n)
    {
        return;
    }
    memset(&ctx, 0, sizeof(ctx));

    ctx.n = n;
    ctx.tiles = (n + TILE - 1) / TILE;
    ctx.workers = workers < ctx.tiles ? workers : ctx.tiles;
    ctx.input = keys;
    threads = (pthread_t *)malloc(ctx.workers * sizeof(*threads));
    scratch = (uint32_t *)malloc(n * sizeof(*scratch));
    ctx.output = scratch;
    ctx.state = (uint64_t *)malloc(ctx.tiles * RADIX * sizeof(*ctx.state));

    //The paper counts all digits once because sorting changes key order,
    //but not how many keys belong to each digit bin.
    for (i = 0; i < n; i++)
    {
        for (pass = 0; pass < PASSES; pass++)
        {
            counts[pass][digit(keys[i], pass)]++;
        }
    }
    for (pass = 0; pass < PASSES; pass++)
    {
        uint32_t sum = 0;
        for (bin = 0; bin < RADIX; bin++)
        {
            ctx.offsets[pass][bin] = sum;
            sum += counts[pass][bin];
        }
    }

    //Stable passes go from the least significant byte to the most significant.
    for (pass = 0; pass < PASSES; pass++)
    {
        uint32_t *swap;
        for (i = 0; i < ctx.tiles * RADIX; i++)
        {
            __atomic_store_n(&ctx.state[i], 0, __ATOMIC_RELAXED);
        }
        ctx.next_tile = 0;
        ctx.pass = pass;
        for (worker = 0; worker < ctx.workers; worker++)
        {
            pthread_create(&threads[worker], NULL, cpu_bin, &ctx);
        }
        for (worker = 0; worker < ctx.workers; worker++)
        {
            pthread_join(threads[worker], NULL);
        }
        swap = ctx.input;
        ctx.input = ctx.output;
        ctx.output = swap;
    }
    //Four passes leave the result in keys.
    free(threads);
    free(scratch);
    free(ctx.state);
}

//CUB chooses its GPU radix sort implementation. Some versions and workloads
//use Onesweep; the public SortKeys call does not guarantee that choice.
static float gpu_cub_sort(const uint32_t *input, uint32_t *result, uint32_t n)
{
    uint32_t *device_input, *device_output;
    void *temporary = NULL;
    uint32_t bytes = n * sizeof(*input);
    //CUB requires size_t for this value.
    size_t temporary_bytes = 0;
    cudaEvent_t start, stop;
    float milliseconds;
    if (!n)
    {
        return 0;
    }

    cudaMalloc((void **)&device_input, bytes);
    cudaMalloc((void **)&device_output, bytes);
    cudaMemcpy(device_input, input, bytes, cudaMemcpyHostToDevice);

    //First ask CUB how much temporary storage it needs, then allocate it.
    cub::DeviceRadixSort::SortKeys(temporary, temporary_bytes, device_input, device_output, (int)n);
    cudaMalloc(&temporary, temporary_bytes);

    //CUDA events measure the GPU sort; transfers and allocations are timed
    //separately by the host-side end-to-end measurement.
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    cub::DeviceRadixSort::SortKeys(temporary, temporary_bytes, device_input, device_output, (int)n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(result, device_output, bytes, cudaMemcpyDeviceToHost);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(temporary);
    cudaFree(device_input);
    cudaFree(device_output);
    return milliseconds;
}

static double now_ms(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec * 1000.0 + (double)now.tv_nsec / 1000000.0;
}

static int compare_keys(const void *left, const void *right)
{
    uint32_t a = *(const uint32_t *)left, b = *(const uint32_t *)right;
    return (a > b) - (a < b);
}

int main(int argc, char **argv)
{
    uint32_t n, i, bytes;
    uint64_t requested_keys;
    uint32_t workers;
    long cores;
    uint32_t *input, *expected, *cpu;
    uint32_t random_state = 42;
    double start, cpu_ms;
    requested_keys = argc > 1 ? strtoull(argv[1], NULL, 10) : DEFAULT_KEYS;
    cores = sysconf(_SC_NPROCESSORS_ONLN);
    workers = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 10) : (cores > 0 ? (uint32_t)cores : 1u);
    //Keep the byte count in uint32_t and the key count compatible with CUB.
    if (requested_keys > UINT_MAX / sizeof(uint32_t) || !workers)
    {
        fprintf(stderr, "Too many keys or no worker threads\n");
        return EXIT_FAILURE;
    }
    n = (uint32_t)requested_keys;
    bytes = n * sizeof(*input);
    input = (uint32_t *)malloc(bytes ? bytes : 1);
    expected = (uint32_t *)malloc(bytes ? bytes : 1);
    cpu = (uint32_t *)malloc(bytes ? bytes : 1);
    //Reproducible, full-width keys for both implementations.
    for (i = 0; i < n; i++)
    {
        random_state ^= random_state << 13;
        random_state ^= random_state >> 17;
        random_state ^= random_state << 5;
        input[i] = random_state;
    }
    memcpy(expected, input, bytes);
    memcpy(cpu, input, bytes);
    //Use the same input for both sorts and check the CPU result.
    //Generating and checking the data are outside the reported sort times.
    qsort(expected, n, sizeof(*expected), compare_keys);
    start = now_ms();
    cpu_onesweep(cpu, n, workers);
    cpu_ms = now_ms() - start;
    if (memcmp(cpu, expected, bytes))
    {
        fprintf(stderr, "CPU result does not match qsort\n");
        return EXIT_FAILURE;
    }
    printf("Keys: %u, CPU threads: %u\n", n, workers);
    printf("CPU Onesweep: %.3f ms (includes allocations and thread creation)\n", cpu_ms);
    {
        uint32_t *gpu = (uint32_t *)malloc(bytes ? bytes : 1);
        float gpu_ms;
        double gpu_start = now_ms(), gpu_total_ms;
        gpu_ms = gpu_cub_sort(input, gpu, n);
        gpu_total_ms = now_ms() - gpu_start;
        printf("GPU CUB radix sort: %.3f ms (sort only)\n", gpu_ms);
        printf("GPU end-to-end: %.3f ms (includes allocation and transfers)\n", gpu_total_ms);
        if (gpu_total_ms > 0)
        {
            printf("CPU / GPU end-to-end time: %.2fx\n", cpu_ms / gpu_total_ms);
        }
        free(gpu);
    }
    printf("CPU result matches qsort\n");
    free(cpu);
    free(expected);
    free(input);
    return 0;
}
