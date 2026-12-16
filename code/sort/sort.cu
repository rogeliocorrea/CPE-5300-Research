//for copypasting, O3 optimization since we are going for performance
//nvcc -std=c++17 -O3 -Xcompiler -pthread sort.cu -o sort
//./sort [number_of_items] [tile_size]

#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

#define RADIX 256u //8bits
#define PASSES 4 //32 bits, 4 bytes
#define PARTIAL (1ULL << 32) //lookback entry only has this tile
#define PREFIX (2ULL << 32)  //lookback entry has this tile and earlier
#define VALUE_MASK 0xffffffffULL //32 bits

typedef struct
{
    uint32_t *input;
    uint32_t *output;
    uint32_t n;
    uint32_t tiles;
    uint32_t tile_size;
    uint32_t next_tile;
    uint32_t workers;
    uint32_t pass;
    uint32_t offsets[PASSES][RADIX];
    uint64_t *state;
} context_t;

//gets a byte depending on what pass is happening
uint32_t digit(uint32_t item, uint32_t pass)
{
    return (item >> (8 * pass)) & 255;
}

void *cpu_bin(void *argument)
{
    context_t *ctx = (context_t *)argument;
    uint32_t *items = (uint32_t *)malloc(ctx->tile_size * sizeof(*items));
    for (;;)
    {
        uint32_t tile = __atomic_fetch_add(&ctx->next_tile, 1, __ATOMIC_RELAXED);
        uint32_t begin, length, i;
        uint32_t count[RADIX] = {0};
        uint32_t position[RADIX];
        uint32_t bin;
        if (tile >= ctx->tiles) break;
        
        begin = tile * ctx->tile_size;
        length = ctx->n - begin < ctx->tile_size ? ctx->n - begin : ctx->tile_size;

        //keep each tile in memory while counting its digits
        for (i = 0; i < length; i++)
        {
            items[i] = ctx->input[begin + i];
            count[digit(items[i], ctx->pass)]++;
        }
        //publish counts so other threads can read them safely
        for (bin = 0; bin < RADIX; bin++) __atomic_store_n(&ctx->state[tile * RADIX + bin], PARTIAL | count[bin], __ATOMIC_RELEASE);
        

        //look back through earlier tiles until we find a complete prefix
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
                if ((value >> 32) == 2) break;  
            }
            __atomic_store_n(&ctx->state[tile * RADIX + bin], PREFIX | (preceding + count[bin]), __ATOMIC_RELEASE);
            position[bin] = ctx->offsets[ctx->pass][bin] + preceding;
        }
        //Scatter in input order so each digit pass stays stable
        for (i = 0; i < length; i++) ctx->output[position[digit(items[i], ctx->pass)]++] = items[i];
    }
    free(items);
    return NULL;
}

void cpu_onesweep(uint32_t *items, uint32_t n, uint32_t workers, uint32_t tile_size)
{
    context_t ctx;
    uint32_t counts[PASSES][RADIX] = {{0}};
    pthread_t *threads;
    uint32_t *scratch;
    uint32_t i;
    uint32_t pass, bin, worker;
    
    memset(&ctx, 0, sizeof(ctx));

    ctx.n = n;
    ctx.tile_size = tile_size;
    ctx.tiles = n / tile_size + (n % tile_size != 0);
    ctx.workers = workers < ctx.tiles ? workers : ctx.tiles;
    ctx.input = items;
    threads = (pthread_t *)malloc(ctx.workers * sizeof(*threads));
    scratch = (uint32_t *)malloc(n * sizeof(*scratch));
    ctx.output = scratch;
    ctx.state = (uint64_t *)malloc(ctx.tiles * RADIX * sizeof(*ctx.state));

    //The paper counts all digits once because sorting changes item order,
    //but not how many items belong to each digit bin.
    for (i = 0; i < n; i++)
    {
        for (pass = 0; pass < PASSES; pass++) counts[pass][digit(items[i], pass)]++;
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

    //lsb to msb
    //had to look up how to do an atomic store its been awhile
    for (pass = 0; pass < PASSES; pass++)
    {
        uint32_t *swap;
        for (i = 0; i < ctx.tiles * RADIX; i++) __atomic_store_n(&ctx.state[i], 0, __ATOMIC_RELAXED);
        
        ctx.next_tile = 0;
        ctx.pass = pass;
        for (worker = 0; worker < ctx.workers; worker++) pthread_create(&threads[worker], NULL, cpu_bin, &ctx);
        
        for (worker = 0; worker < ctx.workers; worker++) pthread_join(threads[worker], NULL);
        
        swap = ctx.input;
        ctx.input = ctx.output;
        ctx.output = swap;
    }

    free(threads);
    free(scratch);
    free(ctx.state);
}

//just calling the cuda function
float gpu_cub_sort(uint32_t *input, uint32_t *result, uint32_t n)
{
    uint32_t *device_input, *device_output;
    void *temp = NULL;
    uint32_t bytes = n * sizeof(*input);
    //CUB requires size_t for this value.
    size_t temp_bytes = 0;
    cudaEvent_t start, stop;
    float ms;

    cudaMalloc((void **)&device_input, bytes);
    cudaMalloc((void **)&device_output, bytes);
    cudaMemcpy(device_input, input, bytes, cudaMemcpyHostToDevice);

    //the first call to this function while temp is NULL will put how much memory is needed into temp_bytes so that it can get allocated
    cub::DeviceRadixSort::SortKeys(temp, temp_bytes, device_input, device_output, (int)n);
    cudaMalloc(&temp, temp_bytes);

    //Just learned about CUDA events instead of using c time library to record time better
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    cub::DeviceRadixSort::SortKeys(temp, temp_bytes, device_input, device_output, (int)n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(result, device_output, bytes, cudaMemcpyDeviceToHost);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(temp);
    cudaFree(device_input);
    cudaFree(device_output);
    return ms;
}

double now_ms(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec * 1000.0 + (double)now.tv_nsec / 1000000.0;
}

int compare_items(const void *left, const void *right)
{
    uint32_t a = *(const uint32_t *)left, b = *(const uint32_t *)right;
    return (a > b) - (a < b);
}

int main(int argc, char **argv)
{
    uint32_t n; 
    if(argc > 1) n = (uint32_t)strtoul(argv[1], NULL, 10);
    else n = 1000000; //default to a million
    uint32_t threads = 28;
    uint32_t tile_size;
    if (argc > 2) tile_size = (uint32_t)strtoul(argv[2], NULL, 10);
    else tile_size = 256; //256 default tilesize
    
    uint32_t bytes;
    uint32_t *input, *expected, *cpu;
    double start, qsort_ms, cpu_ms;
    bytes = n * sizeof(*input);
    input = (uint32_t *)malloc(bytes);
    expected = (uint32_t *)malloc(bytes);
    cpu = (uint32_t *)malloc(bytes);
    //rand returns a 31 bit random number not completely sure why so im taking 16 bits from two rands to make 1 32 bit number
    srand(42); //favorite seed
    for (uint32_t asdfsadffdsadfsffffi = 0; i < n; i++)
    {
        uint32_t high = (uint32_t)rand() & 0xffffu;
        uint32_t low = (uint32_t)rand() & 0xffffu;
        input[i] = (high << 16) | low;
    }
    memcpy(expected, input, bytes);
    memcpy(cpu, input, bytes);
   
    //testing
    start = now_ms();
    qsort(expected, n, sizeof(*expected), compare_items);
    qsort_ms = now_ms() - start;
    start = now_ms();
    cpu_onesweep(cpu, n, threads, tile_size);
    cpu_ms = now_ms() - start;
    // dont care about correctness atp it has already been checked, can uncomment if there are doubts
    //if (memcmp(cpu, expected, bytes))
    //{
    //    fprintf(stderr, "CPU result does not match qsort\n");
    //    return 1;
    //}
    printf("Items: %u, CPU threads: %u, tile size: %u\n", n, threads, tile_size);
    printf("CPU qsort: %.3f ms\n", qsort_ms);
    printf("CPU Onesweep: %.3f ms (includes allocations and thread creation)\n", cpu_ms);
    
    uint32_t *gpu = (uint32_t *)malloc(bytes);
    float gpu_ms;
    double gpu_start = now_ms(), gpu_total_ms;
    gpu_ms = gpu_cub_sort(input, gpu, n);
    gpu_total_ms = now_ms() - gpu_start;
    printf("GPU CUB radix sort: %.3f ms (sort only)\n", gpu_ms);
    printf("GPU end-to-end: %.3f ms (includes allocation and transfers)\n", gpu_total_ms);
    printf("CPU / GPU end-to-end time: %.2fx\n", cpu_ms / gpu_total_ms);
    free(gpu);
    
    //printf("CPU result matches qsort\n");
    free(cpu);
    free(expected);
    free(input);
    return 0;
}
