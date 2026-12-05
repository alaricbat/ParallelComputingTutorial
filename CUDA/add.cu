
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

// ==============================
// Configuration
// ==============================
#define N 30
#define TIMES 200000
#define LOAD_TIMES 3
#define MAX_TIMER_SLOTS 64

// ==============================
// Timer
// ==============================
double toggle_time(int slot_idx, const char *label) {

    static thread_local struct timespec start_times[MAX_TIMER_SLOTS];
    static thread_local int is_timer_active[MAX_TIMER_SLOTS] = {0};

    if (slot_idx < 0 || slot_idx >= MAX_TIMER_SLOTS) {
        std::exit(EXIT_FAILURE);
    }

    // Start timer
    if (!is_timer_active[slot_idx]) {

        clock_gettime(CLOCK_MONOTONIC, &start_times[slot_idx]);

        is_timer_active[slot_idx] = 1;

        return 0.0;
    }

    // Stop timer
    struct timespec end_time;

    clock_gettime(CLOCK_MONOTONIC, &end_time);

    is_timer_active[slot_idx] = 0;

    double seconds =
            static_cast<double>(
                    end_time.tv_sec - start_times[slot_idx].tv_sec
            );

    double nanoseconds =
            static_cast<double>(
                    end_time.tv_nsec - start_times[slot_idx].tv_nsec
            );

    double elapsed_time = seconds + nanoseconds * 1e-9;

    std::printf(
            "\n[%s] Executed time: %.6f s.\n",
            label,
            elapsed_time
    );

    return elapsed_time;
}

// ==============================
// CUDA Error Checking
// ==============================
#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            std::fprintf(stderr,                              \
                "CUDA Error: %s (%s:%d)\n",                   \
                cudaGetErrorString(err), __FILE__, __LINE__); \
            std::exit(EXIT_FAILURE);                          \
        }                                                     \
    } while (0)

// ==============================
// Device Kernel
// ==============================
__global__ void add_1d(float *a, float *b, float *c) {
    int i = threadIdx.x;
    c[i] = a[i] + b[i];
}

__global__ void add_2d(float *a, float *b, float *c) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    c[i] = a[i] + b[i];
}

__global__ void add_3d(float *a, float *b, float *c) {
    int i = blockIdx.x * blockDim.x * blockDim.y + threadIdx.x + blockDim.x * threadIdx.y;
    c[i] = a[i] + b[i];
}

// ==============================
// Host Function
// ==============================
void execute() {

    float a[N];
    float b[N];
    float c_first[N];
    float c_second[N];
    float c_third[N];

    float *deva = nullptr;
    float *devb = nullptr;
    float *devc_first = nullptr;
    float *devc_second = nullptr;
    float *devc_third = nullptr;

    int d1 = N / 5;
    int d2 = N / d1;
    int block_n = 5;
    dim3 thread_dim(2, 3);
    int i, j;

    for (i = 0; i < N; i++) {
        a[i] = rand() % 100;
        b[i] = rand() % 100;
    }

    // 1. Allocate GPU memory
    CUDA_CHECK(
            cudaMalloc(
                    &deva,
                    sizeof(float) * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devb,
                    sizeof(float) * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devc_first,
                    sizeof(float) * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devc_second,
                    sizeof(float) * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devc_third,
                    sizeof(float) * N
            )
    );

    // 2. Launch CUDA Kernel

    CUDA_CHECK(
            cudaMemcpy(
                    deva,
                    a,
                    sizeof(float) * N,
                    cudaMemcpyHostToDevice
            )
    );
    CUDA_CHECK(
            cudaMemcpy(
                    devb,
                    b,
                    sizeof(float) * N,
                    cudaMemcpyHostToDevice
            )
    );

    add_1d<<<1, N>>>(deva, devb, devc_first);
    add_2d<<<d1, d2>>>(deva, devb, devc_second);
    add_3d<<<block_n, thread_dim>>>(deva, devb, devc_third);


    // 3. Check Kernel launch
    CUDA_CHECK(cudaGetLastError());

    // 4. Wait for Kernel completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy GPU -> CPU
    CUDA_CHECK(
            cudaMemcpy(
                    c_first,
                    devc_first,
                    sizeof(float) * N,
                    cudaMemcpyDeviceToHost
            )
    );
    CUDA_CHECK(
            cudaMemcpy(
                    c_second,
                    devc_second,
                    sizeof(float) * N,
                    cudaMemcpyDeviceToHost
            )
    );
    CUDA_CHECK(
            cudaMemcpy(
                    c_third,
                    devc_third,
                    sizeof(float) * N,
                    cudaMemcpyDeviceToHost
            )
    );

    // 6. Display results
    printf("\nvec a:\n");
    for (i = 0; i < N; i++) {
        printf("\t%g", a[i]);
    }
    printf("\nvec b:\n");
    for (i = 0; i < N; i++) {
        printf("\t%g", b[i]);
    }
    printf("\nvec c_first:\n");
    for (i = 0; i < N; i++) {
        printf("\t%g", c_first[i]);
    }
    printf("\nvec c_second:\n");
    for (i = 0; i < N; i++) {
        printf("\t%g", c_second[i]);
    }
    printf("\nvec c_third:\n");
    for (i = 0; i < N; i++) {
        printf("\t%g", c_third[i]);
    }

    // 7. Free GPU memory
    CUDA_CHECK(cudaFree(deva));
    CUDA_CHECK(cudaFree(devb));
    CUDA_CHECK(cudaFree(devc_first));
    CUDA_CHECK(cudaFree(devc_second));
    CUDA_CHECK(cudaFree(devc_third));
}

// ==============================
// Main
// ==============================
int main() {

    toggle_time(0, "Time of execute()");

    execute();

    toggle_time(0, "Time of execute()");

    return 0;
}
