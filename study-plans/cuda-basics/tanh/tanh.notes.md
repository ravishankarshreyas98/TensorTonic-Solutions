- straightforward calculation might not work for really large -ve values of input ..
- We need to look at limits as x -&gt; inf and. x -&gt; -inf
- use signbit() to eval sign bit
- use isfinite() to understand if value goes to inf, nan

```
__global__ void tanh_kernel(const float* input, float* output, int N) {
    // Store N element-wise results in output; this kernel returns no value.
    int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
    if(global_idx&lt; N ) {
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
```

- Easier solution

- Use **tanhf **function which takes care of edge case

```
__global__ void tanh_kernel(const float* input, float* output, int N) {
    // Store N element-wise results in output; this kernel returns no value.
    int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
    if(global_idx&lt; N ) {
        output[global_idx] = tanhf(input[global_idx]);
    }
}
```