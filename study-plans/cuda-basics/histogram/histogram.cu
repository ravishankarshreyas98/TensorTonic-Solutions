#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N, int bins) {
    // Count the occurrences of each bin index.
    int global_idx = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (global_idx < N) {
        int op_idx = values[global_idx];
        atomicAdd(&output[op_idx],1);
    }
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    kernel<<<(N + 255) / 256, 256>>>(values, output, N, bins);
    cudaDeviceSynchronize();
}