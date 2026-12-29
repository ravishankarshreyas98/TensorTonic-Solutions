#include <cuda_runtime.h>

__global__ void sum_kernel(const float* input, float* result, int N) {
    // Write code here
    int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
    //grid stride loop so that each thread is responsible for multiple values
    __shared__ float sum[256];
    sum[threadIdx.x] = 0.0;
    __syncthreads();
    for(int i= global_idx ; i < N; i+= gridDim.x*blockDim.x) {
        sum[threadIdx.x] += input[i];
    }
    __syncthreads();
    //now reduce across this to get a single atomic per block
    for(int off= blockDim.x/2; off >= 1 ;off= off/2) {
        if(threadIdx.x < off)
            sum[threadIdx.x] += sum[threadIdx.x + off];

        __syncthreads();
    }
    __syncthreads();

    if(threadIdx.x==0)
        atomicAdd(result,sum[0]);
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    int reduced_blocks = 160;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<reduced_blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
