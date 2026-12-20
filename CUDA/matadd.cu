
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

// ==============================
// Configuration
// ==============================
#define N 10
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
__global__ void add(float *a, float *b, float *c) {

    int row = threadIdx.y;
    int col = threadIdx.x;

    int idx = row * blockDim.y + col;
    c[idx] = a[idx] + b[idx];

}

// ==============================
// Host Function
// ==============================
void execute() {

    float a[N][N];
    float b[N][N];
    float c[N][N];

    float *a_device = nullptr;
    float *b_device = nullptr;
    float *c_device = nullptr;

    dim3 thread_dim(N, N);
    int i, j;

    for (i = 0; i < N; ++i) {
        for (j = 0; j < N; ++j) {
            a[i][j] = rand() % N;
            b[i][j] = rand() % N;
        }
    }

    // 1. Allocate GPU memory
    CUDA_CHECK(
            cudaMalloc(
                    &a_device,
                    sizeof(float) * N * N
            )
    );

    CUDA_CHECK(
            cudaMalloc(
                    &b_device,
                    sizeof(float) * N * N
            )
    );

    CUDA_CHECK(
            cudaMalloc(
                    &c_device,
                    sizeof(float) * N * N
            )
    );

    // 2. Launch CUDA Kernel

    CUDA_CHECK(
            cudaMemcpy(
                    a_device,
                    a,
                    sizeof(float) * N * N,
                    cudaMemcpyHostToDevice
            )
    );

    CUDA_CHECK(
            cudaMemcpy(
                    b_device,
                    b,
                    sizeof(float) * N * N,
                    cudaMemcpyHostToDevice
            )
    );

    add<<<1, thread_dim>>>(a_device, b_device, c_device);

    // 3. Check Kernel launch
    CUDA_CHECK(cudaGetLastError());

    // 4. Wait for Kernel completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy GPU -> CPU
    CUDA_CHECK(
            cudaMemcpy(
                    c,
                    c_device,
                    sizeof(float) * N * N,
                    cudaMemcpyDeviceToHost
            );
    );

    // 6. Display results
    printf("\nC:\n");
    for (i = 0; i < N; ++i) {
        for (j = 0; j < N; ++j) {
            printf("%4g", c[i][j]);
        }
        printf("\n");
    }

    // 7. Free GPU memory
    CUDA_CHECK(cudaFree(a_device));
    CUDA_CHECK(cudaFree(b_device));
    CUDA_CHECK(cudaFree(c_device));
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
