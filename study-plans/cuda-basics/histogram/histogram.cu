#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N, int bins) {
    // Count the occurrences of each bin index.
    int global_idx = blockIdx.x*blockDim.x + threadIdx.x;
    extern __shared__ int local_hist[]; 
    
    if (global_idx < N) {
        int op_idx = values[global_idx]; //we know this will be between 0,bins-1
        //local atomic uses same API as global atomic
        atomicAdd(&local_hist[op_idx],1);
    }
    __syncthreads();
    
    if(threadIdx.x < bins) {
        //further reducing the number of global atomics
        if(local_hist[threadIdx.x] > 0) {
            atomicAdd(&output[threadIdx.x],local_hist[threadIdx.x]);
        }
    }
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    //we are requesting about #binsx4 bytes of shared memory per block
    kernel<<<(N + 255) / 256, 256, bins*4 >>>(values, output, N, bins);
    cudaDeviceSynchronize();
}