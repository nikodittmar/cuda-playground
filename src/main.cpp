#include <iostream>
#include <cstddef>
#include <chrono>

#include "matrix.hpp"

template<typename Function>
double run_and_time(Function&& function) {
    auto start = std::chrono::high_resolution_clock::now();
    function();
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;

    return elapsed.count();
}

int main() {
    std::cout << "Matrix Multiplication Benchmarks" << std::endl;

    const Matrix a = Matrix::sequential(2048, 1024);
    const Matrix b = Matrix::sequential(1024, 2048);

    Matrix c_cpu;
    Matrix c_cuda_naive;
    Matrix c_cuda_tiled;

    double cpu_ms = run_and_time([&]() {
        c_cpu = Matrix::cpu_matmul(a, b);
    });

    double cuda_ms_naive = run_and_time([&]() {
        Matrix a_d = a.to(Device::CUDA);
        Matrix b_d = b.to(Device::CUDA);

        Matrix c_d = Matrix::cuda_matmul_naive(a_d, b_d);

        c_cuda_naive = c_d.to(Device::CPU);
    });

    double cuda_ms_tiled = run_and_time([&]() {
        Matrix a_d = a.to(Device::CUDA);
        Matrix b_d = b.to(Device::CUDA);

        Matrix c_d = Matrix::cuda_matmul_tiled(a_d, b_d);

        c_cuda_tiled = c_d.to(Device::CPU);
    });

    std::cout << "CPU: " << cpu_ms << "ms" << std::endl;
    std::cout << "CUDA (naive): " << cuda_ms_naive << "ms" << std::endl;
    std::cout << "CUDA (tiled): " << cuda_ms_tiled << "ms" << std::endl;

    std::cout << "Naive correct: " << (c_cpu == c_cuda_naive) << std::endl;
    std::cout << "Tiled correct: " << (c_cpu == c_cuda_tiled) << std::endl;

    return 0;
}