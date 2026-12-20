
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

// ==============================
// Configuration
// ==============================
#define DIM_X 12
#define DIM_Y 14
#define DIM_K 20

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
__global__ void mul(float *a, float *b, float *c) {

    int row = threadIdx.y;
    int col = threadIdx.x;

    int idx = row * DIM_Y + col;
    float sum = 0.0;

    int i;

    for (i = 0; i < DIM_K; ++i) {
        sum += a[row * DIM_K + i] * b[i * DIM_Y + col];
    }

    c[idx] = sum;

}

// ==============================
// Host Function
// ==============================
void execute() {

    float a[DIM_X][DIM_K];
    float b[DIM_K][DIM_Y];
    float c[DIM_X][DIM_Y];

    for (int i = 0; i < DIM_X; ++i) {
        for (int j = 0; j < DIM_K; ++j) {
            a[i][j] = rand() % 100;
        }
    }

    for (int i = 0; i < DIM_K; ++i) {
        for (int j = 0; j < DIM_Y; ++j) {
            b[i][j] = rand() % 100;
        }
    }

    float *dev_a = nullptr;
    float *dev_b = nullptr;
    float *dev_c = nullptr;

    dim3 thread_dim(14, 12);

    // 1. Allocate GPU memory
    CUDA_CHECK(
            cudaMalloc(
                    &dev_a,
                    sizeof(float) * DIM_X * DIM_K
            )
    );

    CUDA_CHECK(
            cudaMalloc(
                    &dev_b,
                    sizeof(float) * DIM_K * DIM_Y
            )
    );

    CUDA_CHECK(
            cudaMalloc(
                    &dev_c,
                    sizeof(float) * DIM_X * DIM_Y
            )
    );


    CUDA_CHECK(
            cudaMemcpy(
                    dev_a,
                    a,
                    sizeof(float) * DIM_X * DIM_K,
                    cudaMemcpyHostToDevice
            )
    );

    CUDA_CHECK(
            cudaMemcpy(
                    dev_b,
                    b,
                    sizeof(float) * DIM_K * DIM_Y,
                    cudaMemcpyHostToDevice
            )
    );

    // 2. Launch CUDA Kernel
    mul<<<1, thread_dim>>>(dev_a, dev_b, dev_c);


    // 3. Check Kernel launch
    CUDA_CHECK(cudaGetLastError());

    // 4. Wait for Kernel completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy GPU -> CPU
    CUDA_CHECK(
            cudaMemcpy(
                    c,
                    dev_c,
                    sizeof(float) * DIM_X * DIM_Y,
                    cudaMemcpyDeviceToHost
            )
    );


    // 6. Display results

    printf("\nA:\n");
    for (int row = 0; row < DIM_X; ++row) {
        for (int col = 0; col < DIM_K; ++col) {
            printf("%8.0f", a[row][col]);
        }
        printf("\n");
    }
    printf("\n");

    printf("\n ================== \n");
    printf("\nB:\n");
    for (int row = 0; row < DIM_K; ++row) {
        for (int col = 0; col < DIM_Y; ++col) {
            printf("%8.0f", b[row][col]);
        }
        printf("\n");
    }
    printf("\n");

    printf("\n ================== \n");
    printf("\nC:\n");
    for (int row = 0; row < DIM_X; ++row) {
        for (int col = 0; col < DIM_Y; ++col) {
            printf("%8.0f", c[row][col]);
        }
        printf("\n");
    }
    printf("\n");

    // 7. Free GPU memory
    CUDA_CHECK(cudaFree(dev_a));
    CUDA_CHECK(cudaFree(dev_b));
    CUDA_CHECK(cudaFree(dev_c));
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
