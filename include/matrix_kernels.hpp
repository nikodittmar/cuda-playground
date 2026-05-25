#pragma once

#include "matrix.hpp"

#include <cstddef>

void launch_cuda_matmul_naive(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c);

void launch_cuda_matmul_tiled(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c);

void launch_cuda_matmul_tiled_coarse(
    const double* a, 
    std::size_t a_rows, 
    std::size_t a_cols, 
    const double* b, 
    std::size_t b_rows, 
    std::size_t b_cols, 
    double* c);
