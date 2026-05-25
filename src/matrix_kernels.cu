#include "matrix_kernels.hpp"

#include <cuda_runtime.h>
#include <cstddef>

#define CUDA_BLOCK_DIM 16
#define TILE_WIDTH 16
#define COARSE_FACTOR 4

__global__ void cuda_matmul_naive(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c) 
{

    std::size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    std::size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < a_rows && col < b_cols) {
        double sum = 0.0;

        for (std::size_t i = 0; i < a_cols; i++) {
            sum += a[row * a_cols + i] * b[i * b_cols + col];
        }

        c[row * b_cols + col] = sum;
    }
}

void launch_cuda_matmul_naive(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c) 
{ 
    dim3 dim_grid((b_cols + CUDA_BLOCK_DIM - 1) / CUDA_BLOCK_DIM, (a_rows + CUDA_BLOCK_DIM - 1) / CUDA_BLOCK_DIM, 1);
    dim3 dim_block(CUDA_BLOCK_DIM, CUDA_BLOCK_DIM, 1);

    cuda_matmul_naive<<<dim_grid, dim_block>>>(a, a_rows, a_cols, b, b_rows, b_cols, c);
}

__global__ void cuda_matmul_tiled(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c) 
{
    __shared__ double a_shared[TILE_WIDTH][TILE_WIDTH];
    __shared__ double b_shared[TILE_WIDTH][TILE_WIDTH];

    std::size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    std::size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    double sum = 0.0;

    std::size_t num_tiles = (a_cols + TILE_WIDTH - 1) / TILE_WIDTH;
    
    for (std::size_t tile = 0; tile < num_tiles; tile++) {
        std::size_t a_col = tile * TILE_WIDTH + threadIdx.x;
        std::size_t b_row = tile * TILE_WIDTH + threadIdx.y;

        if (row < a_rows && a_col < a_cols) {
            a_shared[threadIdx.y][threadIdx.x] = a[row * a_cols + a_col];
        } else {
            a_shared[threadIdx.y][threadIdx.x] = 0.0;
        }

        if (col < b_cols && b_row < b_rows) {
            b_shared[threadIdx.y][threadIdx.x] = b[b_row * b_cols + col];
        } else {
            b_shared[threadIdx.y][threadIdx.x] = 0.0;
        }

        __syncthreads();

        for (std::size_t i = 0; i < TILE_WIDTH; i++) {
            sum += a_shared[threadIdx.y][i] * b_shared[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < a_rows && col < b_cols) {
        c[row * b_cols + col] = sum;
    }
}

void launch_cuda_matmul_tiled(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c) 
{ 
    dim3 dim_grid((b_cols + TILE_WIDTH - 1) / TILE_WIDTH, (a_rows + TILE_WIDTH - 1) / TILE_WIDTH, 1);
    dim3 dim_block(TILE_WIDTH, TILE_WIDTH, 1);

    cuda_matmul_tiled<<<dim_grid, dim_block>>>(a, a_rows, a_cols, b, b_rows, b_cols, c);
}

__global__ void cuda_matmul_tiled_coarse(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c) 
{
    __shared__ double a_shared[TILE_WIDTH][TILE_WIDTH];
    __shared__ double b_shared[TILE_WIDTH][TILE_WIDTH];

    std::size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    std::size_t col_start = blockIdx.x * blockDim.x * COARSE_FACTOR + threadIdx.x;

    double sum[COARSE_FACTOR];

    for (std::size_t cf = 0; cf < COARSE_FACTOR; cf++) {
        sum[cf] = 0.0;
    }

    std::size_t num_tiles = (a_cols + TILE_WIDTH - 1) / TILE_WIDTH;
    
    for (std::size_t tile = 0; tile < num_tiles; tile++) {
        std::size_t a_col = tile * TILE_WIDTH + threadIdx.x;

        if (row < a_rows && a_col < a_cols) {
            a_shared[threadIdx.y][threadIdx.x] = a[row * a_cols + a_col];
        } else {
            a_shared[threadIdx.y][threadIdx.x] = 0.0;
        }

        for (std::size_t cf = 0; cf < COARSE_FACTOR; cf++) {
            std::size_t b_row = tile * TILE_WIDTH + threadIdx.y;
            std::size_t col = col_start + cf * TILE_WIDTH;

            if (col < b_cols && b_row < b_rows) {
                b_shared[threadIdx.y][threadIdx.x] = b[b_row * b_cols + col];
            } else {
                b_shared[threadIdx.y][threadIdx.x] = 0.0;
            }

            __syncthreads();

            for (std::size_t i = 0; i < TILE_WIDTH; i++) {
                sum[cf] += a_shared[threadIdx.y][i] * b_shared[i][threadIdx.x];
            }

            __syncthreads();
        }
    }

    for (std::size_t cf = 0; cf < COARSE_FACTOR; cf++) {
        std::size_t col = col_start + cf * TILE_WIDTH;
        if (row < a_rows && col < b_cols) {
            c[row * b_cols + col] = sum[cf];
        }
    }
}

void launch_cuda_matmul_tiled_coarse(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c) 
{ 
    dim3 dim_grid((b_cols + TILE_WIDTH * COARSE_FACTOR - 1) / (TILE_WIDTH * COARSE_FACTOR), (a_rows + TILE_WIDTH - 1) / TILE_WIDTH, 1);
    dim3 dim_block(TILE_WIDTH, TILE_WIDTH, 1);

    cuda_matmul_tiled_coarse<<<dim_grid, dim_block>>>(a, a_rows, a_cols, b, b_rows, b_cols, c);
}