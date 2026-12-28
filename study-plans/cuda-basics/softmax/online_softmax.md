Online softmax notes

- Vanilla softmax looks like this --> we calculate max, then denominator, then the final softmax
<img width="447" height="487" alt="image" src="https://github.com/user-attachments/assets/a611395a-0d73-4c74-ab5a-bac80c591631" />

- This picture summarizes online softmax. More details in this paper **https://arxiv.org/pdf/1805.02867**
<img width="1120" height="492" alt="image" src="https://github.com/user-attachments/assets/aa80a73a-5da6-4321-be9f-60739a5e32bc" />

- Basically what we are doing is imagine until an element j-1 we have calculated some maximum, after seeing element xj we realize its not the maximum, then we are essentially making a fix. The fix being , the previous max we have calculated is wrong, so remove that factor e<sup>-m<sub>j-1</sub></sup>  and multiply the new max factor e<sup>-m<sub>j</sub></sup> .. in addition to this we need to add the current exponent term for xj which is e<sup>x<sub>j</sub>-m<sub>j</sub></sup>.

- Note that the scaling factor for the denominator is always between zero and 1 since e<sup>m<sub>j-1</sub>-m<sub>j</sub></sup> will be between 0 adn 1. Since m is running max, the new max (m<sub>j</sub>) is always bigger than the old running max  (m<sub>j-1</sub>)

- Generalizing , we basically need to calculate running max and running denominator , so we define this operator.. 
<img width="1504" height="346" alt="image" src="https://github.com/user-attachments/assets/5b03febe-4a42-4123-8f99-f558bb3e9686" />
  - So if for each element we have [m<sub>k</sub>>,d<sub>k</sub>] = [x<sub>k</sub>,1] . This is because for a single element max = x<sub>k</sub>.. so e<sup>x-m</sup> = e<sup>0</sup> = 1.
  - Now when we do the operator on 2 elements is defined as taking max between them for max calculation, and denominator is sum of the terms mentioned (similar to the intuition presented before.. fix the previous max if required by adding a scaling factor to the d<sub>i</sub>.. which gives us 
  [max(m<sub>i</sub>,m<sub>j</sub>) , d<sub>i</sub>x e<sup>m<sub>i</sub> - max(m<sub>i</sub>,m<sub>j</sub>)</sup> + d<sub>j</sub>x e<sup>m<sub>j</sub> - max(m<sub>i</sub>,m<sub>j</sub>)</sup>

  - The seond term might be **fishy** .. to clarify.. the i and j here represent **disjoint** **subsets** of elements (imagine the denominator as partial sums of disjoint group of elements being added together, and what is shown in the figure is 2 such disjoint sets being brought together). **Basically what we are saying is when we bring 2 disjoint sets together, we have used the wrong max for either the first subset or the 2nd subset. The one which is wrong will be penalized by x with e<sup>wrong_max</sup> and x with e<sup>-updated_max</sup>. So if for example 1st subset max was wrong it will be penalized as shown in previoius statement, then 2nd subset max was correct ,and it won't be penalized since the max=updated_max for the 2nd subset!**
  
- This in addition to the fact that the **operator** below is associative, commutative, and has an indentity element i.e [ -inf, 0] makes online softmax possible on GPUs since the order of threads finishing is non-deterministic across all the threads running on a GPU (blocks need not run concurrently, warps take different amounts of time etc)
----------------------------------------------------------------
- Implementation
  - Couldn't think of warp aggregation that we usually do when calculating sum or product .. quite confused on how to calculate running max, running denominator.. 
  - So tried using shared memory
    
  ```
  __device__ float atomicMaxFloat(float *addr, float val) {
    int old;
    old = !signbit(val) ? atomicMax((int *)(addr),__float_as_int(val)):
                      atomicMin((unsigned int *)(addr), __float_as_uint(val));
    return __int_as_float(old);
}
```
__global__ void max_denom_kernel(const float* input, float* max, float *denom, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
    __shared__ float running_max;
    __shared__ float running_den;
    if(threadIdx.x==0) {
        running_den = 0.0;
        running_max = -FLT_MAX;
    }
    __syncthreads();
    
    if(global_idx < N) {
        //shared memory atomics
        int old_max = atomicMaxFloat(&running_max, input[global_idx]);
        //atomicMul(running_den,__expf(old_max- running_max)) --> There is no native atomic mul instruction 
        atomicAdd(&running_den,__expf(input[global_idx] - running_max)); 
    }
    __syncthreads();
    //all blocks might try to store to this global max so we need global atomic
    atomicMaxFloat(max,running_max);
    atomicAdd(denom,running_den);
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
    float *max=nullptr,*denom=nullptr;
    float host_max = -FLT_MAX;
    cudaMalloc(&max,sizeof(float));
    cudaMemcpy(&max,&host_max,sizeof(float),cudaMemcpyHostToDevice);
    
    cudaMalloc(&denom,sizeof(float));
    cudaMemset(denom,0.0,sizeof(float));
    max_denom_kernel<<<blocks, threads>>>(input,max,denom,N);
    softmax_kernel<<<blocks, threads>>>(input,max,denom, output, N);
    cudaDeviceSynchronize();
}
  ```
  - But this solution won't work because even though we guarantee atomicity of atomicmax and atomcadd by itself, we cannot guarantee that the running_max variable doesn't get updated 
    in between before we do the atomic add with the correct updated running_max. The other minor reason is that there is no native support for atomicMul.
  - So the way to use shared memory is to do **tree reduction in shared memory**
    - What this ensures is that we have per thread variables for running max and denominator and use equation (4) to basically update the running_max and denominator. We initialize to denominator to 1 and max to input. Think of the 2 subsets as the 2 indices we are currently reducing at any reduction stage in the tree reductiono 
      Ex- Tree reduction steps for 8 variables with indices indices of input array [0,1,2,3,4,5,6,7,8] (initialization of running_max)
      after 1 reduction running_max -> [max(0,4),max(1,5),max(2,6),max(3,7)] ; running_den --> [1.e<sup>inp[0]-max(0,4)</sup>+ 1.e<sup>inp[4]-max(0,4)</sup>, 1.e<sup>inp[1]-max(1,5)</sup>+ 1.e<sup>inp[5]-max(1,5)</sup>, ...]

      after 2nd reduction running_max -> [max(0,4,2,6),max(1,5,3,7)] ; running_den -> Lets call the terms [d1,d2,d3,d4] [ d1.e<sup>max(0,4)-max(0,4,2,6)</sup> + d3.e<sup>max(2,6)-max(0,4,2,6)</sup>, d2.e<sup>max(1,5)-max(1,5,3,7)</sup> + d4.e<sup>max(3,7)-max(1,5,3,7)</sup>]

- **Remember that even after doing tree reduction within the block,we have one max and one denom per block.  We need to do the special operator again to reduce these partials, and cannot simply done by atomic add etc.. (again same argument that you require atomicity of the entire op)**

- Another unrelated point is that when you pass an argument to a cuda function, then it is thread private. If you pass a pointer to a memory location allocated on the device, then the pointer is thread private (private memory) but underlying location is shared across all the threads (global memory)

- Look at code for more details
- Surprisingly the online softmax is slightly slower than the offline version (19.35us for online vs 17.14us for offline). Trying grid stride loop to see if we can make this faster.
- By using a grid stride loop instead of one element per thread reduced our overall online softmax time to 17.01us.. Breakdown

                                                         [max_denom_kernel, block_level_reduction, softmax_kernel] 
  Without grid stride loop (one element per thread)      [25.98us, 4.10us, 8.35us]
  with grid stride loop                                  [13.63us, 2.78us, 8.7us]
  
