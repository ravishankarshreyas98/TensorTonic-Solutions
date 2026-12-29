#include <cuda_runtime.h>
#include <math.h>

__global__ void tanh_kernel(const float* input, float* output, int N) {
    // Store N element-wise results in output; this kernel returns no value.
    int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
    if(global_idx< N ) {
        double neg_exp = __expf(-2*input[global_idx]); 
        if(isfinite(neg_exp))
            output[global_idx] = (1- neg_exp)/(1+neg_exp);
        else {
            if(signbit(input[global_idx])){
                output[global_idx] = -1;
            } else {
                output[global_idx] = +1;
            }
        }
    }
    
    
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    tanh_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}