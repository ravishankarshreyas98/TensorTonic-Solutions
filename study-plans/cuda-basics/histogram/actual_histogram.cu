//Even though this was not the question , this is one implementation for actual histogram kernel given inputs and number of bins 
#include <cuda_runtime.h>
#include <climits>

__device__ int warp_max(int val) {
    for(int off = 16; off >=1; off= off/2) {
        val = max(val,__shfl_down_sync(0xffffffff,val,off));
    }
    return val;
}

__device__ int warp_min(int val) {
    for(int off = 16; off >=1; off= off/2) {
        val = min(val,__shfl_down_sync(0xffffffff,val,off));
    }
    return val;
}
__global__ void max_min_kernel(const int* values, int N, int *max, int *min) {
    // Count the occurrences of each bin index.
    int global_idx = blockIdx.x*blockDim.x +threadIdx.x;
    int warp_idx = threadIdx.x/32; 
    int lane_id = threadIdx.x%32;
    //first find bin_size (need to find max and min of array of inputs)
    __shared__ int block_max[8],block_min[8]; 
    //make sure invalid threads don't affect us
    int temp_max = global_idx < N ? values[global_idx] : INT_MIN;
    int temp_min = global_idx < N ? values[global_idx] : INT_MAX;
    temp_max = warp_max(temp_max);
    temp_min = warp_min(temp_min);

    
    if(lane_id == 0) {
        block_max[warp_idx] = temp_max;
        block_min[warp_idx] = temp_min;
    }
    
    //we want all warps to finish computing before using the values in block_max, block_min
    __syncthreads();
    if(warp_idx == 0) {
        //only the 8 threads should participate, rest of them  shouldn't affect the result 
        int temp_max1 = (lane_id < 8)? block_max[lane_id]: INT_MIN;
        int temp_min1 = (lane_id < 8)? block_min[lane_id]: INT_MAX;
        temp_max1 = warp_max(temp_max1);
        temp_min1 = warp_min(temp_min1);

        if(lane_id ==0) {
            atomicMax(max,temp_max1);
            atomicMin(min,temp_min1);
        }
    }    
}

__global__ void hist_kernel(const int* values, int *output, int N, int bins,int *max_, int *min_) {
    double range = double(*max_) - double(*min_);
    double bin_size = (range == 0) ? 1.0: (range)/double(bins);
    int global_idx = blockIdx.x*blockDim.x +threadIdx.x;

    if(global_idx < N) {
        double temp_v = double(values[global_idx])- double(*min_);
        int idx = floor(temp_v/bin_size);
        //clamp for max val
        int final_idx = min( idx, bins -1);
        atomicAdd(&output[final_idx],1);      
    }
    
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    
    int max= INT_MIN,min= INT_MAX;
    int *device_min= nullptr,*device_max = nullptr;
    cudaMalloc(&device_max,sizeof(int));
    cudaMalloc(&device_min,sizeof(int));
    cudaMemcpy(device_max,&max, sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(device_min,&min, sizeof(int),cudaMemcpyHostToDevice);
    max_min_kernel<<<(N + 255) / 256, 256>>>(values, N, device_max, device_min);
    hist_kernel<<<(N + 255) / 256, 256>>>(values, output, N, bins, device_max, device_min);
    cudaDeviceSynchronize();
    cudaFree(device_min);
    cudaFree(device_max);
}
