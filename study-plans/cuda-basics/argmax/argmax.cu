#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

struct vpair {
    float val;
    int idx;
};

__device__ vpair ret_max_pair(const vpair vpair_l, const vpair vpair_h) {
    if(vpair_h.val > vpair_l.val) { 
        return vpair_h;
    } else if(vpair_h.val < vpair_l.val){ 
        return vpair_l;
    } else {//== condition belongs to lower index (tie breaker)
        return vpair_h.idx > vpair_l.idx ? vpair_l: vpair_h;
    }   
}
__device__ vpair warp_argmax_pair(vpair vpair_, int start_offset_ = 16) {

    vpair top_vpair;
    for(int offset= start_offset_; offset>0; offset = offset/2) {
        top_vpair.val = __shfl_down_sync(0xffffffff,vpair_.val,offset);
        top_vpair.idx = __shfl_down_sync(0xffffffff,vpair_.idx,offset);
        
        vpair_ = ret_max_pair(vpair_, top_vpair); 
        
    }
    return vpair_;
} 


__global__ void argmax_kernel_pair(const float* input, float* block_vals, int* block_idxs, int N) {
    // Write code here
    int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
    float val = global_idx >= N ? -FLT_MAX : input[global_idx];
    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x/32;
    int num_warps = blockDim.x/32;
    //calculating max of each warp for all warps in block and all blocks.
    //finally val[lan0] of every warp will have the max val
    vpair vpair1 = {val,global_idx};
    vpair1 = warp_argmax_pair(vpair1);
    
    __shared__ vpair warp_max_pair[8]; //different for every block
    //we are extracting those values for each block
    //since we know we have 8 warps in the block, warp_max is sized to 8.
    if(lane_id == 0) {
        warp_max_pair[warp_id] = vpair1; 
    }
    //making sure all warps finish this operation 
    __syncthreads();
    //repurposing the threads-> if we want to reuse warp_argmax() fn
    //we need to "pad" the threads, i.e have 32 threads each map to 8 actual elements
    //and rest of the 24 threads be dummy elements , which can still partipate in the 
    //shfl_down_sync but not hamper the max calculation 
    vpair vpair2;
    if(lane_id < num_warps && warp_id==0) {
        vpair2.val = warp_max_pair[lane_id].val;
        vpair2.idx = warp_max_pair[lane_id].idx;
    } else {
        vpair2.val = -FLT_MAX;
        vpair2.idx = INT_MAX;
    }
    vpair2 = warp_argmax_pair(vpair2);
    if(threadIdx.x == 0) {
        block_vals[blockIdx.x] = vpair2.val;
        block_idxs[blockIdx.x] = vpair2.idx;
    }
}
__global__ void argmax_finalize_kernel_pair(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    // Write code here
    int warp_id = threadIdx.x/32;
    int lane_id = threadIdx.x %32;
    int num_warps = blockDim.x/32;
    //maximmum across each of the previous set of blocks
    __shared__ vpair block_vpair_max[8];
    
    //thread-private variable, all 256 threads have a pvt copy of this
    float temp_max = -FLT_MAX; 
    int temp_max_idx = INT_MAX; 
    vpair temp_vpair_max = {temp_max,temp_max_idx};
    //creating temp_max for the 256 threads.
    //since the number of blocks might exceed 256, we are trying to get 256 vals 
    //that compute max with strides of 256
    for(int i= threadIdx.x; i < num_blocks; i+= blockDim.x) {
        vpair cmp_vpair = {block_vals[i], block_idxs[i]};
        temp_vpair_max = ret_max_pair(temp_vpair_max, cmp_vpair);
    }  
    //find max across the 256 threads (8 warps)
    //so technically we have 8 max values now stored in lane0 of 8 warps
    //i.e we reduced the 256 max values to 8 max values in tid 0,32,64,....
    temp_vpair_max = warp_argmax_pair(temp_vpair_max); 

    //extract those values 
    if(lane_id == 0) {
        block_vpair_max[warp_id] = temp_vpair_max;
    }
    __syncthreads(); //making sure all the warps' temp_max get written into block_max

    //find max across the 8 values which are now contiguous
    vpair vpair2;
    if(lane_id < num_warps && warp_id==0) {
        vpair2.val = block_vpair_max[lane_id].val;
        vpair2.idx = block_vpair_max[lane_id].idx;
    } else { //making sure the rest of the threads don't cause issues in shuffle_down_sync
        vpair2.val = -FLT_MAX;
        vpair2.idx = INT_MAX;
    }
    //vpair vpair2 = {val2,idx2};
    vpair2 = warp_argmax_pair(vpair2);
    if(threadIdx.x == 0) {
        *result = vpair2.idx;
    }
}


extern "C" void solve(const float* input, int* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmax_kernel_pair<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmax_finalize_kernel_pair<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}
