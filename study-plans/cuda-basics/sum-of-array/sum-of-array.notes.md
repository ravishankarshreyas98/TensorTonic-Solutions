- Simplest solution here - use atomic adds

```
__global__ void sum_kernel(const float* input, float* result, int N) {
    // Write code here
    int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
    if(global_idx &lt; N)
        atomicAdd(result,input[global_idx]);
}
```

- Optimization 1- Launch limited number of blocks and do reduction in shared memory to reduce the number of atomics to global memory

```
#include &lt;cuda_runtime.h&gt;

__global__ void sum_kernel(const float* input, float* result, int N) {
    // Write code here
    int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
    //grid stride loop so that each thread is responsible for multiple values
    __shared__ float sum[256];
    sum[threadIdx.x] = 0.0;
    __syncthreads();
    for(int i= global_idx ; i &lt; N; i+= gridDim.x*blockDim.x) {
        sum[threadIdx.x] += input[i];
    }
    __syncthreads();
    //now reduce across this to get a single atomic per block
    for(int off= blockDim.x/2; off &gt;= 1 ;off= off/2) {
        if(threadIdx.x &lt; off)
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
    sum_kernel&lt;&lt;&lt;reduced_blocks, threads&gt;&gt;&gt;(input, result, N);
    cudaDeviceSynchronize();
}
```

- opt2 - use warp aggregation