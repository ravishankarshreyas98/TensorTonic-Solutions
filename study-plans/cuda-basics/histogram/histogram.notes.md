- You basically coded up code for actual histogram, when in reality your input array already has the bin indices.. so you basically didn't read the question properly..
- So the following notes and code is for calculating histogram when values are given , not bin indices..

```
#include &lt;cuda_runtime.h&gt;
#include &lt;climits&gt;

__device__ int warp_max(int val) {
    for(int off = 16; off &gt;=1; off= off/2) {
        val = max(val,__shfl_down_sync(0xffffffff,val,off));
    }
    return val;
}

__device__ int warp_min(int val) {
    for(int off = 16; off &gt;=1; off= off/2) {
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
    int temp_max = global_idx &lt; N ? values[global_idx] : INT_MIN;
    int temp_min = global_idx &lt; N ? values[global_idx] : INT_MAX;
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
        int temp_max1 = (lane_id &lt; 8)? block_max[lane_id]: INT_MIN;
        int temp_min1 = (lane_id &lt; 8)? block_min[lane_id]: INT_MAX;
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

    if(global_idx &lt; N) {
        double temp_v = double(values[global_idx])- double(*min_);
        int idx = floor(temp_v/bin_size);
        //clamp for max val
        int final_idx = min( idx, bins -1);
        atomicAdd(&amp;output[final_idx],1);      
    }
    
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    
    int max= INT_MIN,min= INT_MAX;
    int *device_min= nullptr,*device_max = nullptr;
    cudaMalloc(&amp;device_max,sizeof(int));
    cudaMalloc(&amp;device_min,sizeof(int));
    cudaMemcpy(device_max,&amp;max, sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(device_min,&amp;min, sizeof(int),cudaMemcpyHostToDevice);
    max_min_kernel&lt;&lt;&lt;(N + 255) / 256, 256&gt;&gt;&gt;(values, N, device_max, device_min);
    hist_kernel&lt;&lt;&lt;(N + 255) / 256, 256&gt;&gt;&gt;(values, output, N, bins, device_max, device_min);
    cudaDeviceSynchronize();
    cudaFree(device_min);
    cudaFree(device_max);
}
```

- First think what is the meaning of histogram? 

- Here is equal sized bins, so how do we decide how each value goes into a bin given the number of bins?
- If we calculate size of each bin, it becomes straightforward as to values go to which particular bin..
- For this we must find min and max of the values .. 

- global_max - global_min gives us range of the data. (global_max - global_min) /#bins gives size of each bin.
- Now given a value in an array the bin it now belongs to is ( val - min )/ bin_size
- Thought quite a bit to leave the bin_size as float
- Better not to use syncthreads in a conditional statement .. this will lead to deadlocks. Doing this kind of thing is also not correct.

```
if() {
 __syncthreads() //expects all threads in the block to reach
} else {
__syncthreads() //expects all threads in the block to reach
}

```

- Remember that when subtracting INT_MAX- INT_MIN -&gt; it can exceed the size of what int can hold..

- so we need to be careful with type conversions.
- In the max_min_kernel -&gt; be careful of unnecessary atomics .. initially we tried doing an atomic from every thread in warp 0 , but what is required is only atomics from thread 0 of warp 0

---

- Notes --&gt; naive solution

```
#include &lt;cuda_runtime.h&gt;

__global__ void kernel(const int* values, int* output, int N, int bins) {
    // Count the occurrences of each bin index.
    int global_idx = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (global_idx &lt; N) {
        int op_idx = values[global_idx];
        atomicAdd(&amp;output[op_idx],1);
    }
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    kernel&lt;&lt;&lt;(N + 255) / 256, 256&gt;&gt;&gt;(values, output, N, bins);
    cudaDeviceSynchronize();
}
```

- This results in a lot of atomic adds , instead  we can use local shared memory . Also if we don't know how much shared memory will be used we can do something like this -- dynamically assigned shared memory
- Now instead of all threads doing atomic add which will add a lot of global memory traffic, we can first put in bins in shared memory. So overall the number of global atomics are reduced, since we first accumulate locally and then store thsoe counts globally.

- So basically by doing this problem hierarchically we reduce the number of atomics from N to #blocks x # bins

```
__global__ void kernel() {
   extern __shared__ unsigned int local_hist[];
}
&lt;&lt;&lt;blocks,threads,shared_mem_bytes&gt;&gt;&gt; kernel(); //shared_mem_bytes is per block
```

- Local atomic and global atomic use the same cuda api. The compiler can detect based on the pointer whether it is shared mem or global atomic.

```
#include &lt;cuda_runtime.h&gt;

__global__ void kernel(const int* values, int* output, int N, int bins) {
    // Count the occurrences of each bin index.
    int global_idx = blockIdx.x*blockDim.x + threadIdx.x;
    extern __shared__ int local_hist[]; 
    
    if (global_idx &lt; N) {
        int op_idx = values[global_idx]; //we know this will be between 0,bins-1
        //local atomic uses same API as global atomic
        atomicAdd(&amp;local_hist[op_idx],1);
    }
    __syncthreads();
    
    if(threadIdx.x &lt; bins) {
        //further reducing the number of global atomics
        if(local_hist[threadIdx.x] &gt; 0) {
            atomicAdd(&amp;output[threadIdx.x],local_hist[threadIdx.x]);
        }
    }
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    //we are requesting about #binsx4 bytes of shared memory per block
    kernel&lt;&lt;&lt;(N + 255) / 256, 256, bins*4 &gt;&gt;&gt;(values, output, N, bins);
    cudaDeviceSynchronize();
}
```

- Further optimization -->





Using grid stride loop is better since here we also scale the number of blocks with number of inputs... so for large N, we will still be doing a significant number of global atomics. 





How many thread blocks to launch? Look at 





#SMs (40), so atleast 40 blocks



Number of max threads per SM --> 1024. Since each thread block has 256 threads, we can run upto 4 blocks at a time .. 



It depends on how many we want to run simultaneously , we launch 2 waves i.e 8 blocks per SM for simplicity.



This will also change based on # of bins , because the amt of shared mem required per block goes up .. so the number of blocks that can be run concurrently changes based on this .. since shared mem is per block and needs to be allocated fully for a block to run. 



We can also reduce the amount of shared memory atomics we do by doing warp level accumulation first.



Things learnt 





__ffs() counts the first index that is set starting from 1 for the first one set i.e  ffs(0x1) returns 1 



__popc() counts the number of set bits



__match_any_sync( tmask, val) --> gives you a threadmask of threads that match val 



Always think of repruposing threads , do not think of threads' role as fixed.. you can use it for multiple things based on where in the problem you are dealing with..





Example - initally the threads were used to map to the input array (straightforward), but  later they get repurposed to be used while transferring the local histogram to the global histogram.



Just think of how many threads are needed now? Think of all possible cases.. what if the number of bins are greater than number of threads in a block.  Each thread then has to handle multiple bins when storing to the global (final histogram)

