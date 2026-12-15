- Finding max or returning index of max element is kind of simple in cpp or c. But when the values of the array are held by different threads, thats when we think about how do we do compare across threads to get to the answer
- Hierarchical or tree reduction.. is key.. 

- Initially we had x elements. We divide that amongst warps.. and its easy to think that the number of blocks we launch covers the entire array over which we have to calculate max
- First see how we can reduce /max of elements of a warp, that will reduce number of elements from x to x/number_of_warps.
- Then we see how to reduce it further by getting 1 max element per block, which will reduce the number of elements now to x/num_blocks.
- Trying to figure out how to combine not just the max , but index of max.. basically two arrays need to kind of be used in shfl_down_sync in parallel so that the index of max doesn't get lost while calculating the max..
- FIguring out how to use shfl_down_sync for calculating max was hard. This is because it returns a value of a higher thread into this particular thread (register exchange). How do you use that to calculate max or compare two variables?
- Remembering that when we make `__device__` function calls in cuda , the arguments that are passed to the function are actually thread private. They are not global, do not get confused.
- Device function calls --&gt; when calling function that is meant for warp, but returns single value per warp.

- Remember that every warp will try to execute the function together.

```
__device__ float warp_argmax(float val, int start_offset_ = 16) {
    
    for(int offset= start_offset_; offset&gt;0; offset = offset/2) {
        val = fmaxf(val,__shfl_down_sync(0xffffffff,val,offset);
    }
    return val;
} 

__global__ void fn() {
 //call func for every thread
  x= warp_argmax() 
 //Then can do a conditional store if needed
 if(global_tidx == ) {
    y = x; 
 }
}
```

 

- When declaring a `__shared__` variable, remember that its like a shared variable for all the threads in the block.
- Was a little challenging to think about how to repurpose the threads when indexing the different arrays. Example -- Initially the threads played the role of indexing into the input array using all the threads that were declared initially i.e enough number of threads were present for such indexing.

```
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
```

- But later during the same function they behave differently.
- Challenging to think about how to reduce the final array (when we have one element per block)
- Remember that there is no explicit warp sync at the end of a function call.
- Minimum float value is not FLT_MIN ( that is the minimum float positive value). _- FLT_MAX _will be the maximum negative value.
- Need to clearly understand when we declare a function call or variable in cuda ..how many threads call it and how it behaves.. 

- example- how does **declaring someting as **`__shared__` work? Imagine this to be a  place in a scratchpad type memory which can be accessed by every thread in that threadblock.
- If we declare float val in the kernel, it is a thread private variable
- When we have a function call done by all threads. Imagine 32 threads(warp) at a time executing that piece of code in unison
- Learn how to allocate different amounts of shared memory (unlike hardcoding in this kernel)
- need to make sure that ret_max_pair doesn't depend on the fact that vpair_l might always have lower index and vpair_h will always have higher index. 
- `ret_max_pair` breaks ties by trusting argument order, assuming the first argument always holds the smaller index. That's true inside your first kernel's warp shuffles, but not in the finalize kernel. There, each thread first does a strided loop, so thread t_t_ might end up holding block t+256_t_+256 while a higher lane holds block t+16_t_+16.
