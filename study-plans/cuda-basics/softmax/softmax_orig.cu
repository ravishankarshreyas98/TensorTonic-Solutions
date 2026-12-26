//This is an implementation of regular softmax function 
#include <cuda_runtime.h>
#include <float.h>
__device__ void warp_reduce_sum(float *val) {

    for(int off=16; off>=1;off = off/2) {
        *val += __shfl_down_sync(0xffffffff,*val,off);
    }
}

__device__ void warp_reduce_max(float *val) {

    for(int off=16; off>=1;off = off/2) {
        *val = fmaxf(*val,__shfl_down_sync(0xffffffff,*val,off));
    }
}
//since float atomicMax is not supported 
__device__ __forceinline__ float atomicMaxFloatFast(float* address, float val) {
    int ret = !signbit(val)
        ? atomicMax((int*)address, __float_as_int(val))
        : atomicMin((unsigned int*)address, __float_as_uint(val));
    return __int_as_float(ret);
}

__global__ void max_kernel(const float* input, float *max, int N) {
    int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
    int warp_id = threadIdx.x/32;
    int lane_id = threadIdx.x%32;
     //calculate denominator\

    //calculate max
    float max_inp = global_idx < N ? input[global_idx]: -FLT_MAX;
    warp_reduce_max(&max_inp);

    __shared__ float block_max[8];
    if(lane_id ==0) {
        block_max[warp_id] = max_inp;
    }
    __syncthreads();

    float max_inp1 =  (warp_id == 0) && lane_id < 8 ? block_max[threadIdx.x]: -FLT_MAX;

    warp_reduce_max(&max_inp1);
    if(threadIdx.x ==0) {
        atomicMaxFloatFast(max,max_inp1);
    }
}
__global__ void denom_kernel(const float* input, float *max, float *denom, float *output, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
    int warp_id = threadIdx.x/32;
    int lane_id = threadIdx.x%32;
     //calculate denominator
    float inp = global_idx < N ? __expf(input[global_idx]-*max): 0.0;  
    
    //Neat trick --> store numerator of output now itself 
    if(global_idx < N) {
        output[global_idx] = inp;
    }
    
    warp_reduce_sum(&inp);
    
    extern __shared__ float block_sum[];
    if(lane_id == 0) {
        block_sum[warp_id] = inp;
    }
    __syncthreads();
    //repurposing the threads
    float inp1 = (warp_id == 0) && lane_id < 8 ? block_sum[threadIdx.x]: 0.0;
    
    warp_reduce_sum(&inp1);
    
    if(threadIdx.x ==0) {
        atomicAdd(denom,inp1);
    }   
}

__global__ void softmax_kernel(const float* input, float *max,float* denom, float *output, int N) {
    int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
    if(global_idx < N)
        output[global_idx] = output[global_idx]/(*denom);
}
extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    float *denom=nullptr;
    float *max =nullptr;
    float host_max = -FLT_MAX;
    
    cudaMalloc(&max,sizeof(float));
    cudaMemcpy(max,&host_max, sizeof(float),cudaMemcpyHostToDevice);
    //cudaMemset(max, 0, sizeof(float));
    cudaMalloc(&denom,sizeof(float));
    cudaMemset(denom,0.0, sizeof(float));

    max_kernel<<<blocks, threads>>>(input,max,N);
    denom_kernel<<<blocks, threads,8*8>>>(input,max, denom,output, N);
    softmax_kernel<<<blocks, threads>>>(input, max,denom, output, N);
    cudaDeviceSynchronize();
}
