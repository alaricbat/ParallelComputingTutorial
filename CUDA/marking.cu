
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>

// ==============================
// Configuration
// ==============================
#define M 50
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
__global__ void marking(double *dv) {

    // Block ID
    int block_id = blockIdx.x;

    // Thread ID within the Block
    int thread_id = threadIdx.x;

    // Global Thread ID
    int x = block_id * blockDim.x + thread_id;

    printf(
            "[Block Id]: %d | [Thread Id]: %d | [Global Id]: %d\n",
            block_id,
            thread_id,
            x
    );

    double v = (x % 2 != 0) ? 1.0 : 0.0;

    dv[x] = v;
}

// ==============================
// Host Function
// ==============================
void execute() {

    double *dev = nullptr;

    double host[M] = {0.0};

    // 1. Allocate GPU memory
    CUDA_CHECK(
            cudaMalloc(
                    &dev,
                    sizeof(double) * M
            )
    );

    // 2. Launch CUDA Kernel
    marking<<<5, 10>>>(dev);

    // 3. Check Kernel launch
    CUDA_CHECK(cudaGetLastError());

    // 4. Wait for Kernel completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy GPU -> CPU
    CUDA_CHECK(
            cudaMemcpy(
                    host,
                    dev,
                    sizeof(double) * M,
                    cudaMemcpyDeviceToHost
            )
    );

    // 6. Display results
    for (int i = 0; i < M; i++) {
        std::printf("%.0f ", host[i]);
    }

    std::printf("\n");

    // 7. Free GPU memory
    CUDA_CHECK(cudaFree(dev));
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
