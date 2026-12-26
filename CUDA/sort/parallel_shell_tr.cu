
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/types.h>
#include <cuda_runtime.h>

// ==============================
// Configuration
// ==============================
#define NUM_THREADS 10
#define MAX_NUM 100

#define TIMES 200000
#define LOAD_TIMES 3
#define MAX_TIMER_SLOTS 64

#define SWAP(type, a, b) { \
    type swapx; \
    swapx = a; \
    a = b; \
    b = swapx; \
}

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
__global__ void sort(int *a, int *ind) {

    int tid = threadIdx.x;
    int stride = blockDim.x;

    __shared__ bool is_swapped;

    int original_n = MAX_NUM;

    int n = 1;
    while (n < original_n) {
        n *= 2;
    }

    for (int R = n; R >= 2; R /= 2) {
        int half_R = R / 2;
        for (int i = tid; i < n / 2; i+=stride) {
            int pi = i % half_R;
            int offset = (i / half_R) * R;

            int left = pi + offset;
            int right = offset + (R - pi - 1);

            if (right < original_n && a[ind[left]] > a[ind[right]]) {
                SWAP(int, ind[left], ind[right]);
            }
        }
        __syncthreads();
    }

    while (true) {

        if (tid == 0) {
            is_swapped = false;
        }
        __syncthreads();

        for (int i = tid * 2; i < original_n - 1; i += (2 * stride)) {
            if (a[ind[i]] > a[ind[i + 1]]) {
                SWAP(int, ind[i], ind[i + 1]);
                is_swapped = true;
            }
        }
        __syncthreads();

        for (int i = tid * 2 + 1; i < original_n - 1; i += (2 * stride)) {
            if (a[ind[i]] > a[ind[i + 1]]) {
                SWAP(int, ind[i], ind[i + 1]);
                is_swapped = true;
            }
        }
        __syncthreads();

        if (!is_swapped) { break; }

    }

}

// ==============================
// Host Function
// ==============================
void execute() {

    int a[MAX_NUM];
    int ind[MAX_NUM];

    for (int i = 0; i < MAX_NUM; ++i) {
        a[i] = rand() % 100;
    }

    for (int i = 0; i < MAX_NUM; ++i) {
        ind[i] = i;
    }

    for (int i = 0; i < MAX_NUM; ++i) {
        printf(" %d ", a[i]);
    }
    printf("\n");
    printf("==================\n");

    int *dev_a = nullptr;
    int *dev_ind = nullptr;

    // 1. Allocate GPU memory
    CUDA_CHECK(
            cudaMalloc(
                    &dev_a,
                    sizeof(int) * MAX_NUM
            )
    );

    CUDA_CHECK(
            cudaMalloc(
                    &dev_ind,
                    sizeof(int) * MAX_NUM
            )
    );

    CUDA_CHECK(
            cudaMemcpy(
                    dev_a,
                    a,
                    sizeof(int) * MAX_NUM,
                    cudaMemcpyHostToDevice
            )
    );

    CUDA_CHECK(
            cudaMemcpy(
                    dev_ind,
                    ind,
                    sizeof(int) * MAX_NUM,
                    cudaMemcpyHostToDevice
            )
    );

    // 2. Launch CUDA Kernel
    sort<<<1, NUM_THREADS>>>(dev_a, dev_ind);

    // 3. Check Kernel launch
    CUDA_CHECK(cudaGetLastError());

    // 4. Wait for Kernel completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy GPU -> CPU
    CUDA_CHECK(
            cudaMemcpy(
                    a,
                    dev_a,
                    sizeof(int) * MAX_NUM,
                    cudaMemcpyDeviceToHost
            )
    );

    CUDA_CHECK(
            cudaMemcpy(
                    ind,
                    dev_ind,
                    sizeof(int) * MAX_NUM,
                    cudaMemcpyDeviceToHost
            )
    );

    for (int i = 0; i < MAX_NUM; ++i) {
        printf(" %d ", a[ind[i]]);
    }

    // 7. Free GPU memory
    CUDA_CHECK(
            cudaFree(dev_a)
    );

    CUDA_CHECK(
            cudaFree(dev_ind)
    );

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
