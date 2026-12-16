#include <cuda_runtime.h>

__device__ void reduction(float temp_sum1, float *op) {
    
    
    int lane_id = threadIdx.x%32;
    int warp_id = threadIdx.x/32;
    //reduce #blocks*threads_per_blk to #blocks*warps_per_blk
    
    for(int offset=16; offset >=1; offset = offset/2) {
        temp_sum1 += __shfl_down_sync(0xffffffff,temp_sum1, offset);
    }
    __syncthreads();
    //declare a blk scoped variable that has #warp number of values contiguously
    __shared__ float temp_sum2[8];
    if(lane_id == 0) {
        temp_sum2[warp_id] = temp_sum1;
    }
    __syncthreads();
    //reduce #blocks*warps_per_blk into #blocks
    float temp_sum3;
    if(warp_id == 0) {
        temp_sum3 = lane_id < 8 ? temp_sum2[lane_id]: 0.0;
        for(int offset=16; offset >=1; offset = offset/2) {
            temp_sum3 += __shfl_down_sync(0xffffffff, temp_sum3, offset);
        }
    }
    //finally #blks into a single number
    if(threadIdx.x == 0) {
        atomicAdd(op, temp_sum3);
    }
}

__global__ void mean_kernel(const float* input, float *mean_out, int N) {
    // Write code here
    int global_tidx = blockDim.x*blockIdx.x + threadIdx.x;
    float temp_sum = (global_tidx < N)? input[global_tidx]: 0.0;
    reduction(temp_sum,mean_out);
}

__global__ void variance_kernel(const float* input, float* mean_out, float* var_out, int N) {
    //now use the global mean to compute variance
    int global_tidx = blockDim.x*blockIdx.x + threadIdx.x;
    float temp_variance = (global_tidx < N)? (input[global_tidx]- *mean_out)*(input[global_tidx]- *mean_out) : 0.0;
    reduction(temp_variance,var_out); 
}

__global__ void divN(float *inp, int N) {
    if(threadIdx.x==0) {
      *inp = *inp/N;   
    }
}
extern "C" void solve(const float* input, float* mean_out, float* var_out, int N) {
    // You may add kernels or change the launches while keeping the solve signature.
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(mean_out, 0, sizeof(float));
    cudaMemset(var_out, 0, sizeof(float));
    mean_kernel<<<blocks, threads>>>(input, mean_out, N);
    divN<<<1,1>>>(mean_out,N);
    variance_kernel<<<blocks, threads>>>(input, mean_out, var_out, N);
    divN<<<1,1>>>(var_out,N);
    cudaDeviceSynchronize();
}
