- [https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/ ](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)
- TLDR concepts learnt

- Layout of threads when declaring multi dimensional blocks and grids
- Global memory coalescing
- How to use shared memory to do a task in a set of blocks
- How to avoid shared memory conflicts
- Remember that cuda blocks and grid are declared in column major order . This means that first dimension is fastest varying dimension (x) and 2nd dimension is slower (y), 3rd dimension is slowest (z)
- This means that `dim3 blocks(A,B) means A blocks along X and B blocks along Y`
- `dim3 threads(a1,b1) `means it is a 2d threadblock with a1 threads along x (columns) and b1 threads along y (rows)
- So if the 2D array is M rows X N cols, then the transpose will be N rows X M cols.  Assume we store the matrix in global memory in row major order.
- Naive solution

```
#include &lt;cuda_runtime.h&gt;
__global__ void matrix_transpose_kernel(const float* A, float* B, int M, int N) {
    // Write code here
    int col = blockIdx.x*blockDim.x + threadIdx.x;
    int row = blockIdx.y*blockDim.y + threadIdx.y; 
    if(col &lt; N &amp;&amp; row &lt; M) {
       B[col*M + row] = A[row*N+col];
    }
}
extern "C" void solve(const float* A, float* B, int M, int N) {
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    matrix_transpose_kernel&lt;&lt;&lt;blocks, threads&gt;&gt;&gt;(A, B, M, N);
    cudaDeviceSynchronize();
}
```



- Another solution with fixed number of thread blocks 

- Assumption is we launch a grid to cover the entire matrix
- Each block is TILE_DIM x TILE_DIM
- Each block is done in groups of BLOCK_ROWS, hence the for loop in the kernel.

```
__global__ void transposeNaive(float *odata, const float *idata)
{
  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;
  int width = gridDim.x * TILE_DIM;

  for (int j = 0; j &lt; TILE_DIM; j+= BLOCK_ROWS)
    odata[x*width + (y+j)] = idata[(y+j)*width + x];
}

//dim3 block(TILE_DIM, BLOCK_ROWS)
//dim3 grid(width / TILE_DIM, height / TILE_DIM)
```



- **Why do it this way (looping in units of BLOCK_ROWS till we reach TILE_DIM** ?

- If the SM can fit 1536 threads and out TILE_DIM=32, then we can fit only 1 block in the case we launch #of threads per block as TILE_DIMxTILE_DIM. but if we launc hsay TILE_DIM=32 * BLOCK_ROWS=8 = 256 threads per block, we can fit more blocks in an SM

- This will help us have latency hiding (more number of warps), instead of leaving the 1536-1024=512 threads idle.
- Since TILE_DIM and BLOCK_ROWS are compile time constants we will get unrolling from compiler , again leads to better latency hiding



---

---

---

---

---

---



- But here in both the above solutions ,we have coalesced reads for A matrix and uncoalesced writes for B matrix (stores strided by M)
- So what we do is used shared memory to break the problem into two steps 

- First we read the a block or TILE_DIMxTILE_DIM. We read from input matrix in row major order and store it in shared mem in the same row major order
- Next our job is to coalesce stores into global memory. This can again be broken down into two steps ..

- You can Imagine that a tile which we took along a particular row must itself be stored in the transposed manner (imagine moving the whole block in the new transposed location.. i.e if block location initially was (blockIdx.x,blockIdx.y), it should be stored in output at (blockdim.y, blockdim.x). So we swap out the block dimensions when storing back..
- The next step is we need to store the individual elements themselves in column major order. But now we don't have to do uncoalesced global memory reads inorder to have coalesced global memory stores for the output. 

- Doing uncoalesced or strided shared memory loads is cheaper than doing uncoalesced global memory loads and stores
- Threads within a block still remain the same , so we read along the column in shared mem and store along the row in global memory (to transpose the individual elements)
- We need to make sure this tile fits the dimensions of the shared memory which is about 64KB of shared memory (basically 96KB of memory can be broken down as 64KB shared+32KB L1 or 32KB shared and 64KB L1)

```
__global__ void transposeCoalesced(float *odata, const float *idata)
{
  __shared__ float tile[TILE_DIM][TILE_DIM];

  int x = blockIdx.x * TILE_DIM + threadIdx.x;
  int y = blockIdx.y * TILE_DIM + threadIdx.y;
  int width = gridDim.x * TILE_DIM;

  for (int j = 0; j &lt; TILE_DIM; j += BLOCK_ROWS)
     tile[threadIdx.y+j][threadIdx.x] = idata[(y+j)*width + x];
  //need syncthreads here since a different set of threads within a block will work on elements we stored in shared      //mem using a particular set of threads
  __syncthreads();

  x = blockIdx.y * TILE_DIM + threadIdx.x;  // transpose block offset
  y = blockIdx.x * TILE_DIM + threadIdx.y;

  for (int j = 0; j &lt; TILE_DIM; j += BLOCK_ROWS)
     //reading shared memory in a transposed manner (along column) inorder to do global memory coalesced stores.
     odata[(y+j)*width + x] = tile[threadIdx.x][threadIdx.y + j];
}
```



- But the problem with this approach is that the shared memory in T4 is arranged in 32 banks of 4 byte each.
- So if our tile dimension is 32*32 we are trying to read from the same shared memory bank across all the 32 threads in our warp.

- So we need to change the amount of memory we declare  in our shared array to  `__shared__ float tile[TILE_DIM][TILE_DIM+1]`
- So what this will do is provide offsets for consecutive column elements to be stored in different banks. How?

- For simplicity consider a 4*4 array stored in a 4*5 space..

```
0,1,2,3,0
 1,2,3,0,1
 2,3,0,1,2
 3,
```

- As you can see above if we just want to access the 0th column, we access 4 different banks..