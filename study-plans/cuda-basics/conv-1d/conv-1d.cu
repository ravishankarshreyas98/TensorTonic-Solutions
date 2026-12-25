#include <cuda_runtime.h>

__global__ void conv1d_kernel(const float* input, const float* kernel, float* output, int N, int kN) {
    // Write code here
    int global_idx = blockDim.x*blockIdx.x +threadIdx.x;
    int output_size = N - kN +1;
    if(global_idx < output_size) {
        float sum = 0.0;
        for(int i=0 ;i< kN ; i++) {
          sum += input[global_idx + i]*kernel[i];  
        }
        output[global_idx] = sum;  
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output, int N, int kN) {
    int outN = N - kN + 1;
    int threads = 256;
    dim3 blocks((outN + 255) / 256);
    conv1d_kernel<<<blocks, threads>>>(input, kernel, output, N, kN);
    cudaDeviceSynchronize();
}
