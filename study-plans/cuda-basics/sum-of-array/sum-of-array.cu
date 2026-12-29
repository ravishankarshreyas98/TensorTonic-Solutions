#include <cuda_runtime.h>

__device__ void warp_reduce_float(float *val) {

    for(int off=16;off>=1; off=off/2) {
        *val += __shfl_down_sync(0xffffffff,*val,off);
    }
}
__global__ void sum_kernel(const float* input, float* result, int N) {
    // Write code here
    int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
    int warp_id = threadIdx.x/32;
    int lane_id = threadIdx.x%32;
    //grid stride loop so that each thread is responsible for multiple values
    __shared__ float sum[256];
    sum[threadIdx.x] = 0.0;
    __syncthreads();
    for(int i= global_idx ; i < N; i+= gridDim.x*blockDim.x) {
        sum[threadIdx.x] += input[i];
    }
    __syncthreads();
    //now reduce across each block to get a single atomic per block
    float val = sum[threadIdx.x];
    warp_reduce_float(&val);
    
    __shared__ float final_sum;
    if(lane_id == 0) {
        atomicAdd(&final_sum,val);
    }
    __syncthreads();

    if(threadIdx.x==0)
        atomicAdd(result,final_sum);
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    int reduced_blocks = 160;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<reduced_blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
