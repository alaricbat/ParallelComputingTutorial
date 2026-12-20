
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

// ==============================
// Configuration
// ==============================
#define DIM_X 5
#define DIM_Y 2
#define DIM_Z 3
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
__global__ void add_3d(float *a, float *b, float *c) {

    int row = threadIdx.y;
    int col = threadIdx.x;
    int z = threadIdx.z;

    int idx = z * (blockDim.x * blockDim.y) + row * blockDim.x + col;
    c[idx] = a[idx] + b[idx];

}

// ==============================
// Host Function
// ==============================
void execute() {

    float a[DIM_X][DIM_Y][DIM_Z];
    float b[DIM_X][DIM_Y][DIM_Z];
    float c[DIM_X][DIM_Y][DIM_Z];

    float *a_device = nullptr;
    float *b_device = nullptr;
    float *c_device = nullptr;

    dim3 thread_dim(DIM_X, DIM_Y, DIM_Z);
    int i, j;

    for (int z = 0; z < DIM_Z; ++z) {
        for (int row = 0; row < DIM_Y; ++row) {
            for (int col = 0; col < DIM_X; ++col) {
                a[z][row][col] = rand() % (DIM_X * DIM_Y * DIM_Z);
                b[z][row][col] = rand() % (DIM_X * DIM_Y * DIM_Z);
            }
        }
    }

    // 1. Allocate GPU memory
    CUDA_CHECK(
            cudaMalloc(
                    &a_device,
                    sizeof(float) * DIM_X * DIM_Y * DIM_Z
            )
    );

    CUDA_CHECK(
            cudaMalloc(
                    &b_device,
                    sizeof(float) * DIM_X * DIM_Y * DIM_Z
            )
    );

    CUDA_CHECK(
            cudaMalloc(
                    &c_device,
                    sizeof(float) * DIM_X * DIM_Y * DIM_Z
            )
    );

    // 2. Launch CUDA Kernel

    CUDA_CHECK(
            cudaMemcpy(
                    a_device,
                    a,
                    sizeof(float) * DIM_X * DIM_Y * DIM_Z,
                    cudaMemcpyHostToDevice
            )
    );

    CUDA_CHECK(
            cudaMemcpy(
                    b_device,
                    b,
                    sizeof(float) * DIM_X * DIM_Y * DIM_Z,
                    cudaMemcpyHostToDevice
            )
    );

    add_3d<<<1, thread_dim>>>(a_device, b_device, c_device);

    // 3. Check Kernel launch
    CUDA_CHECK(cudaGetLastError());

    // 4. Wait for Kernel completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy GPU -> CPU
    CUDA_CHECK(
            cudaMemcpy(
                    c,
                    c_device,
                    sizeof(float) * DIM_X * DIM_Y * DIM_Z,
                    cudaMemcpyDeviceToHost
            );
    );

    // 6. Display results
    printf("\nC:\n");
    for (int z = 0; z < 3; ++z) {
        printf("--- Layer z = %d ---\n", z);
        for (int row = 0; row < 2; ++row) {
            for (int col = 0; col < 5; ++col) {
                printf("%4g", c[z][row][col]);
            }
            printf("\n");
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
