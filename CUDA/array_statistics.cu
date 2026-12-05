
#include <iostream>
#include <cuda_runtime.h>
#include <climits>

#define N 128

// CUDA Kernel
__global__ void calculate(int* data, int* maxValue, int* sumValue) {

    // Calculate global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Each thread handles one element
    if (idx < N) {

        int value = data[idx];

        // Calculate maximum value
        atomicMax(maxValue, value);

        // Calculate total sum
        atomicAdd(sumValue, value);
    }
}

int main() {

    // 1. Initialize input array
    int h_data[N];

    for (int i = 0; i < N; i++) {
        h_data[i] = i + 1;
    }

    // 2. Allocate GPU memory
    int *d_data;
    int *d_maxValue;
    int *d_sumValue;

    cudaMalloc(&d_data, N * sizeof(int));
    cudaMalloc(&d_maxValue, sizeof(int));
    cudaMalloc(&d_sumValue, sizeof(int));

    // 3. Copy data from CPU to GPU
    cudaMemcpy(d_data, h_data, N * sizeof(int),
               cudaMemcpyHostToDevice);

    // 4. Initialize GPU result variables
    int initialMax = INT_MIN;
    int initialSum = 0;

    cudaMemcpy(d_maxValue, &initialMax, sizeof(int),
               cudaMemcpyHostToDevice);

    cudaMemcpy(d_sumValue, &initialSum, sizeof(int),
               cudaMemcpyHostToDevice);

    // 5. Launch CUDA Kernel
    // 4 Blocks, 32 Threads per Block = 128 Threads
    calculate<<<4, 32>>>(d_data, d_maxValue, d_sumValue);

    cudaDeviceSynchronize();

    // 6. Copy results from GPU to CPU
    int h_maxValue;
    int h_sumValue;

    cudaMemcpy(&h_maxValue, d_maxValue, sizeof(int),
               cudaMemcpyDeviceToHost);

    cudaMemcpy(&h_sumValue, d_sumValue, sizeof(int),
               cudaMemcpyDeviceToHost);

    // 7. Calculate average
    float average = static_cast<float>(h_sumValue) / N;

    // 8. Display results
    std::cout << "===== CUDA Results =====" << std::endl;

    std::cout << "Maximum Value : "
              << h_maxValue << std::endl;

    std::cout << "Sum Value     : "
              << h_sumValue << std::endl;

    std::cout << "Average Value : "
              << average << std::endl;

    // 9. Free GPU memory
    cudaFree(d_data);
    cudaFree(d_maxValue);
    cudaFree(d_sumValue);

    return 0;
}
