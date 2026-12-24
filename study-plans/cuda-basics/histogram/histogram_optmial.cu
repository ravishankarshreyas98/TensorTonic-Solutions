#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N, int bins) {
    // Count the occurrences of each bin index.
    int global_idx = blockIdx.x*blockDim.x + threadIdx.x;
    int lane_id = threadIdx.x%32;
    extern __shared__ int local_hist[]; 

    //initialize 0 for all bins 
    for(int tidx= threadIdx.x; tidx < bins ; tidx+= blockDim.x)
        local_hist[tidx] = 0;
    
    __syncthreads(); //finish init for all threads in block before moving forward.. 

    //stride over all thread elements (#of threads in block x # of blocks)
    for(int i= global_idx ; i < N ; i+= blockDim.x*gridDim.x) {
        int op_idx = values[i]; //we know this will be between 0,bins-1        
        //local atomic uses same API as global atomic
        unsigned int mask = __match_any_sync(__activemask(),op_idx);
        int leader = __ffs(mask) -1; //assign a leader thread to do the local atomic 
        int val = __popc(mask);
        if(lane_id == leader) { 
            //reducing number of local atomics from 32 per warp to #unique bins in the warp
            atomicAdd(&local_hist[op_idx],val); 
        }
        
    }
    //we want all the threads in a block to complete before we store the local hist to the global hist
    __syncthreads();
    //repurpose the threads , generalizes to bins > 256
    //Basically think how the threads in a block will now store back to the global histogram array
    for(int tidx = threadIdx.x ; tidx < bins ; tidx += blockDim.x) {
        //further reducing the number of global atomics
        if(local_hist[tidx] > 0) {
            atomicAdd(&output[tidx],local_hist[tidx]);
        }
    }
}

extern "C" void solve(const int* input, int* histogram, int N, int bins) {
    cudaMemset(histogram, 0, bins * sizeof(int));
    //we are requesting about #binsx4 bytes of shared memory per block
    //Instead of requesting for unknown number of blocks, let us optimize it for the architecture
    //T4 has 40 SMs , so lets launch 40*8= 320 thread blocks
    
    kernel<<<320, 256, bins*4 >>>(input, histogram, N, bins);
    cudaDeviceSynchronize();
}

