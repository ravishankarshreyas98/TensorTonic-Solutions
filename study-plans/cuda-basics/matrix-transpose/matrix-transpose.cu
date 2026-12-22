#include <cuda_runtime.h>
const int TILE_DIM = 16;
__global__ void matrix_transpose_kernel(const float* A, float* B, int M, int N) {
    // Write code here
    int col = blockIdx.x*blockDim.x + threadIdx.x;
    int row = blockIdx.y*blockDim.y + threadIdx.y; 
    __shared__ float tile[TILE_DIM][TILE_DIM+1]; //to prevent shared memory conflicts
    
    if(col < N && row < M) {
        //Remember the tile is in shared memory so you don't need global indexing 
        //since each block has its own private tile 
       tile[threadIdx.y][threadIdx.x] = A[row*N+col];
    }
    __syncthreads();
    int new_col = blockIdx.y*TILE_DIM + threadIdx.x;
    int new_row = blockIdx.x*TILE_DIM + threadIdx.y;

    if(new_col < M and new_row < N) {
        B[new_row*M + new_col] = tile[threadIdx.x][threadIdx.y];
    }
}

extern "C" void solve(const float* A, float* B, int M, int N) {
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    matrix_transpose_kernel<<<blocks, threads>>>(A, B, M, N);
    cudaDeviceSynchronize();
}
