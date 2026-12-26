- break down the softmax into 

- calculating the denominator
- calculating the max

- Why this is important is because of e^x for large values of x can overflow..** giving us unstable answers.. **
- hence we multiply nr and dr by the following where c is the max value of the input array

$$\exp(-c)$$
- This doesn't change the answer since it will cancel out, but will provide stability
- Then calculating the softmax denominator
- Then calculating softmax
- We need to use a special function for atomic adds for max calculation as **atomicMax** **is not supported for float datatypes**. This is true even for the newer architectures (hopper/blackwell) as well. So we need to use this kind of function which reinterprets the float bits as integer

```
__device__ __forceinline__ float atomicMaxFloatFast(float* address, float val) {
    int ret = !signbit(val)
        ? atomicMax((int*)address, __float_as_int(val))
        : atomicMin((unsigned int*)address, __float_as_uint(val));
    return __int_as_float(ret);
}
```



- We are basically reinterpreting the bytes in the given address as an integer --&gt;
- The reason this works is because a bigger floating point number because even in IEEE representation , it will be bigger.
- atomic min if we have negative number because we are looking for the smaller negative number of the two..
- Functions such as __float_as_int and __float_as_uint ,__double_as_longlong, __longlong_as_double .. helps reiterpret the bits as opposed to a datatype conversion..
----------------------------------------------------------------------
- There is a way where we can calculate reduction max and reduction sum without warp functions (know about it .. warp functions are not the only way. .) - This reduction does not require atomics .. 

```
__global__ void reduce_max(const float* in, float* out, int N) {
    __shared__ float s[256];
    int tid = threadIdx.x;
    float v = -FLT_MAX;
    //we are using a single block and accumulating across all corresponding values (block stride) using that one block 
    //v is thread private max that gets updated 
    for (int i = tid; i < N; i += blockDim.x) v = fmaxf(v, in[i]);
    s[tid] = v;
    __syncthreads(); //wait for all threads in block to finish

    //similar to warp reduction , we do this kind of reduction in shared memory across all the threads in the block ..
    //i.e pair th0 with th128, th1 with th129 and so on to calculate max.. 
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) s[tid] = fmaxf(s[tid], s[tid + st]);
        __syncthreads();
    }
    //finally thread0 will have max
    if (tid == 0) *out = s[0];
}

reduce_max<<<1, 256>>>(input, d_max, N);
```
- Although this solution is simpler, using a single block.. makes us more computationally bound than we were before when we used a lot of blocks. Since for large inputs the single block has to go over all the inputs before it outputs a max, whereas in our implementation we are parallelizing it... 
- Basically they avoid inter-block coordination which we did using atomics and multiple kernel launches.. which they have avoided.
