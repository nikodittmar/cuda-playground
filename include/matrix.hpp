#pragma once

#include <cstddef>

enum class Device {
    CPU,
    CUDA
};

class Matrix {
private:
    double* data_;
    std::size_t size_;

    std::size_t rows_;
    std::size_t cols_;
    Device device_;

    static void check_compatible_shapes(const Matrix& a, const Matrix& b);
    static void check_both_cpu(const Matrix& a, const Matrix& b);
    static void check_both_cuda(const Matrix& a, const Matrix& b);

    void check_on_cpu() const;
    void release() const;
public:
    Matrix();
    Matrix(std::size_t rows, std::size_t cols, Device device = Device::CPU);
    ~Matrix();

    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;

    Matrix to(Device target_device) const;

    double& operator()(std::size_t row, std::size_t col);
    double operator()(std::size_t row, std::size_t col) const;

    bool operator==(const Matrix& other) const;
    bool operator!=(const Matrix& other) const;

    static Matrix sequential(std::size_t rows, std::size_t cols, Device device = Device::CPU);
    static Matrix identity(std::size_t size, Device device = Device::CPU);

    static Matrix cpu_matmul(const Matrix& a, const Matrix& b);
    static Matrix cuda_matmul_naive(const Matrix& a, const Matrix& b);
    static Matrix cuda_matmul_tiled(const Matrix& a, const Matrix& b);
    static Matrix cuda_matmul_tiled_coarse(const Matrix& a, const Matrix& b);

    std::size_t size() const {
        return size_;
    }

    std::size_t rows() const {
        return rows_;
    }

    std::size_t cols() const {
        return cols_;
    }

    Device device() const {
        return device_;
    }

    void print() const;
};