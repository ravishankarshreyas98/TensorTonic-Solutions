#include <cuda_runtime.h>
#include <float.h>

__device__ float atomicMaxFloat(float *addr, float val) {
    int old;
    old = !signbit(val) ? atomicMax((int *)(addr),__float_as_int(val)):
                      atomicMin((unsigned int *)(addr), __float_as_uint(val));
    return __int_as_float(old);
}


/*
max_denom kernel is used to calculate one max and one denominator output for every block
*/
__global__ void max_denom_kernel(const float* input,float *max, float *denom, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
    __shared__ float running_max[256];
    __shared__ float running_den[256];

    if(global_idx < N) {
        //denominator is 1 since max(x,x)= x, and e^(x-x)=e^0 =1 . 
        running_den[threadIdx.x] = 1.0;
        running_max[threadIdx.x] = input[global_idx];
    } else {
        //The values beyond N should not affect us . How do we ensure this? 
        running_den[threadIdx.x] = 0.0;
        running_max[threadIdx.x] = -FLT_MAX;
    }
    //we want all threads to complete initialization 
    __syncthreads();
    //Tree reduction that is happenning inside each block. 
    //Each level of reduction reduces the number of threads invovled.
    //We want to make sure that every warp completes the current level of reduction. Imagine a single block of 256 threads. 
    //THe first level of reduction involves getting it to 128 values from 256 values, all warps will work independently on 32 pairs of data 
    //Thus we don't want a case where warp0 has finished and warp1 has not finished, so then warp0 will end up reading the wrong data when it
    //tries to do 2nd level of reduction (example reading say running_den[32] whose value will come from warp1)

    //So to conclude keep reducing number of thread involved in the reduction but sync at the end of every level.
    float new_max = -FLT_MAX;
    int limit = blockDim.x/2;
    for(int off= blockDim.x/2; off >= 1 ; off = off/2) {
        //slowly lesser number of threads are needed to do the operations as we go over multiple levels of tree reduction 
        if(threadIdx.x < limit) {
            new_max = fmaxf(running_max[threadIdx.x],running_max[threadIdx.x + off]);
            running_den[threadIdx.x] = running_den[threadIdx.x]*__expf(running_max[threadIdx.x]- new_max)
                                       +running_den[threadIdx.x+off]*__expf(running_max[threadIdx.x+off]-new_max);
            running_max[threadIdx.x]= new_max;
        }
        limit = limit/2;
        //required so that all warps finish reduction at a particular level before moving onto the next level
        __syncthreads();
    } 
    
    __syncthreads();
    //we have block privat max and denom which we can index and store safely without any atomics
    if(threadIdx.x ==0) {
        max[blockIdx.x] = running_max[threadIdx.x];
        denom[blockIdx.x] = running_den[threadIdx.x];
    }
    
}

__global__ void block_level_reduction(float *blocks_max, float *blocks_den, float *global_max, float *global_den, int blocks) {
    //launched with only 1 block of threads..

    //so converting the arrays (running_max) which are of length #blocks to 256 by doing across block accumulation
    __shared__ float running_max[256];
    __shared__ float running_den[256];
    //Remember blocks is the original number of blocks launched for the problem not gridDim.x which is equal to 1 for this kernel

    //initialization for the 256 values of running_max and running_den
    if(threadIdx.x < blocks) { //edgecase- where #blocks <256 
        running_max[threadIdx.x] = blocks_max[threadIdx.x];
        running_den[threadIdx.x] = blocks_den[threadIdx.x];
    } else {
        running_den[threadIdx.x] = 0.0;
        running_max[threadIdx.x] = -FLT_MAX;
    }
    __syncthreads();
    //This is serialized reduction 
    //We are trying to store everything in the first 256 positions so we update its max and den accordingly.
    float old_max;
    for(int off = blockDim.x; threadIdx.x + off < blocks; off+= blockDim.x) {
        old_max = running_max[threadIdx.x];
        running_max[threadIdx.x] = fmaxf(blocks_max[threadIdx.x + off],running_max[threadIdx.x]);
        running_den[threadIdx.x] = running_den[threadIdx.x]*__expf(old_max - running_max[threadIdx.x]) +
                                   blocks_den[threadIdx.x+ off ]*__expf(blocks_max[threadIdx.x + off] - running_max[threadIdx.x]);
        
    }
    __syncthreads();
    //again doing tree reduction , but this time there is only 1 block
    float new_max = -FLT_MAX;
    int limit = blockDim.x/2;
    for(int off= blockDim.x/2; off >= 1 ; off = off/2) {
        //slowly lesser number of threads are needed to do the operations as we go over multiple levels of tree reduction 
        if(threadIdx.x < limit) {
            new_max = fmaxf(running_max[threadIdx.x],running_max[threadIdx.x + off]);
            running_den[threadIdx.x] = running_den[threadIdx.x]*__expf(running_max[threadIdx.x]- new_max)
                                       +running_den[threadIdx.x+off]*__expf(running_max[threadIdx.x+off]-new_max);
            running_max[threadIdx.x]= new_max;
        }
        limit = limit/2;
        //required so that all warps finish reduction at a particular level before moving onto the next level
        __syncthreads();
    } 
    
    __syncthreads();
    
    if(threadIdx.x ==0) {
        *global_max = running_max[threadIdx.x];
        *global_den = running_den[threadIdx.x];
    }
    
}
__global__ void softmax_kernel(const float* input,float *max, float*denom, float* output, int N) {
    int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
    if(global_idx < N) {
       output[global_idx] = __expf(input[global_idx]-*max)/(*denom); 
    }    
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    float *max=nullptr,*den=nullptr;
    cudaMalloc(&max,blocks*sizeof(float));
    cudaMalloc(&den,blocks*sizeof(float));
    
    max_denom_kernel<<<blocks, threads>>>(input,max,den,N);
    
    float *global_den, *global_max;
    cudaMalloc(&global_den,sizeof(float));
    cudaMalloc(&global_max,sizeof(float));
    
    block_level_reduction<<<1,256>>>(max,den,global_max,global_den,blocks);
    softmax_kernel<<<blocks, threads>>>(input,global_max,global_den, output, N);
    cudaDeviceSynchronize();
}