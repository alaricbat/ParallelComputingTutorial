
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

__global__ void cu_matmul(float *a, float *b, float *c) {
    int i = threadIdx.x;
    int j = threadIdx.y;
    int tn = i * blockDim.y + j;
    int k, tn1, tn2;
    float sum = 0.0;
    for (k = 0; k < N; k++) {
        tn1 = i * blockDim.y + k;
        tn2 = k * blockDim.y + j;
        sum += a[tn1] * b[tn2];
    }
    c[tn] = sum;
}

__global__ void malmul_fine(float *a, float *b, float *c) {
    int row = threadIdx.y;
    int col = threadIdx.x;
    int tn = row * blockDim.y + col;
    float sum = 0.0;
    for (int k = 0; k < N; ++k) {
        sum += a[row * N + k] * b[k * N + col];
    }
    c[tn] = sum;
}

__global__ void malmul_rl(float *a, float *b, float *c) {
    int row = threadIdx.y;
    int col = threadIdx.x;
    int tn = row * blockDim.y + col;
    float sum = 0.0;
    for (int k = 0; k < N; ++k) {
        sum += a[row*blockDim.x + k] * b[k*blockDim.x + col];
    }
    c[tn] = sum;
}

// ==============================
// Host Function
// ==============================
void execute() {

    float a[N][N];
    float b[N][N];
    float c[N][N];
    float c_fine[N][N];
    float c_rl[N][N];

    float *deva = nullptr;
    float *devb = nullptr;
    float *devc = nullptr;
    float *devc_fine = nullptr;
    float *devc_rl = nullptr;

    int d1 = N / 5;
    int d2 = N / d1;
    int block_n = 5;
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
                    &deva,
                    sizeof(float) * N * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devb,
                    sizeof(float) * N * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devc,
                    sizeof(float) * N * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devc_fine,
                    sizeof(float) * N * N
            )
    );
    CUDA_CHECK(
            cudaMalloc(
                    &devc_rl,
                    sizeof(float) * N * N
            )
    );

    // 2. Launch CUDA Kernel

    CUDA_CHECK(
            cudaMemcpy(
                    deva,
                    a,
                    sizeof(float) * N * N,
                    cudaMemcpyHostToDevice
            )
    );
    CUDA_CHECK(
            cudaMemcpy(
                    devb,
                    b,
                    sizeof(float) * N * N,
                    cudaMemcpyHostToDevice
            )
    );

    cu_matmul<<<1, thread_dim>>>(deva, devb, devc);
    malmul_fine<<<1, thread_dim>>>(deva, devb, devc_fine);
    malmul_rl<<<1, thread_dim>>>(deva, devb, devc_rl);

    // 3. Check Kernel launch
    CUDA_CHECK(cudaGetLastError());

    // 4. Wait for Kernel completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Copy GPU -> CPU
    CUDA_CHECK(
            cudaMemcpy(
                    c,
                    devc,
                    sizeof(float) * N * N,
                    cudaMemcpyDeviceToHost
            )
    );
    CUDA_CHECK(
            cudaMemcpy(
                    c_fine,
                    devc_fine,
                    sizeof(float) * N * N,
                    cudaMemcpyDeviceToHost
            )
    );
    CUDA_CHECK(
            cudaMemcpy(
                    c_rl,
                    devc_rl,
                    sizeof(float) * N * N,
                    cudaMemcpyDeviceToHost
            )
    );

    // 6. Display results
    printf("\nA:");
    for (i = 0; i < N; i++) {
        printf("\n");
        for (j = 0; j < N; j++) {
            printf("\t%g", a[i][j]);
        }
    }
    printf("\nB:");
    for (i = 0; i < N; i++) {
        printf("\n");
        for (j = 0; j < N; j++) {
            printf("\t%g", b[i][j]);
        }
    }
    printf("\nC:");
    for (i = 0; i < N; i++) {
        printf("\n");
        for (j = 0; j < N; j++) {
            printf("\t%g", c[i][j]);
        }
    }
    printf("\nC Fine:");
    for (i = 0; i < N; i++) {
        printf("\n");
        for (j = 0; j < N; j++) {
            printf("\t%g", c_fine[i][j]);
        }
    }
    printf("\nC RL:");
    for (i = 0; i < N; i++) {
        printf("\n");
        for (j = 0; j < N; j++) {
            printf("\t%g", c_rl[i][j]);
        }
    }

    printf("\nBy 畢新舟, ID = B5107534");

    // 7. Free GPU memory
    CUDA_CHECK(cudaFree(deva));
    CUDA_CHECK(cudaFree(devb));
    CUDA_CHECK(cudaFree(devc));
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
