#include "matrix.hpp"
#include "matrix_kernels.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <iostream>
#include <cstdlib>
#include <cstring>

static void check_cuda(cudaError_t err) {
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

void Matrix::check_compatible_shapes(const Matrix& a, const Matrix& b) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Incompatible matrix shapes for matrix multiplication!");
    }
}

void Matrix::check_both_cpu(const Matrix& a, const Matrix& b) {
    if (a.device() != Device::CPU || b.device() != Device::CPU) {
        throw std::invalid_argument("Both matrices must be on the CPU!");
    }
}

void Matrix::check_both_cuda(const Matrix& a, const Matrix& b) {
    if (a.device() != Device::CUDA || b.device() != Device::CUDA) {
        throw std::invalid_argument("Both matrices must be on the GPU!");
    }
}

void Matrix::check_on_cpu() const {
    if (device() != Device::CPU) {
        throw std::invalid_argument("Matrix must be on CPU for this operation!");
    }
}

void Matrix::release() const {
    if (data_ == nullptr) {
        return;
    }

    if (device_ == Device::CPU) {
        std::free(data_);
    } else if (device_ == Device::CUDA) {
        cudaFree(data_);
    }
}

Matrix::Matrix()
    : size_(0), data_(nullptr), rows_(0), cols_(0), device_(Device::CPU) {}

Matrix::Matrix(std::size_t rows, std::size_t cols, Device device) 
    : size_(rows * cols), data_(nullptr), rows_(rows), cols_(cols), device_(device) {
    
    std::size_t bytes = size_ * sizeof(double);

    if (bytes == 0) {
        return;
    } 

    if (device == Device::CPU) {
        data_ = (double*) std::malloc(bytes);
        if (data_ == nullptr) {
            throw std::bad_alloc();
        }
    } else if (device == Device::CUDA) {
        check_cuda(cudaMalloc((void**) &data_, bytes));
    }    
}

Matrix::~Matrix() {
    release();
}

Matrix::Matrix(Matrix&& other) noexcept 
    : size_(other.size()), data_(other.data_), rows_(other.rows()), cols_(other.cols()), device_(other.device()) {
    other.data_ = nullptr;
    other.size_ = 0;
}

Matrix& Matrix::operator=(Matrix&& other) noexcept {
    if (this == &other) {
        return *this;
    }

    release();

    size_ = other.size_;
    data_ = other.data_;
    rows_ = other.rows_;
    cols_ = other.cols_;
    device_ = other.device_;

    other.data_ = nullptr;
    other.size_ = 0;

    return *this;
}

Matrix Matrix::to(Device target_device) const {
    Matrix result(rows(), cols(), target_device);

    std::size_t bytes = size() * sizeof(double);

    if (bytes == 0) {
        return result;
    }

    if (device() == Device::CPU && target_device == Device::CPU) {
        std::memcpy(result.data_, data_, bytes);
    } else if (device() == Device::CPU && target_device == Device::CUDA) { 
        check_cuda(cudaMemcpy(result.data_, data_, bytes, cudaMemcpyHostToDevice));
    } else if (device() == Device::CUDA && target_device == Device::CPU) { 
        check_cuda(cudaMemcpy(result.data_, data_, bytes, cudaMemcpyDeviceToHost));
    } else if (device() == Device::CUDA && target_device == Device::CUDA) { 
        check_cuda(cudaMemcpy(result.data_, data_, bytes, cudaMemcpyDeviceToDevice));
    }

    return result;
}

double& Matrix::operator()(std::size_t row, std::size_t col) {
    check_on_cpu();

    std::size_t i = row * cols() + col;

    if (i >= size()) {
        throw std::out_of_range("Index out of range!");
    }

    return data_[i];
}

double Matrix::operator()(std::size_t row, std::size_t col) const {
    check_on_cpu();

    std::size_t i = row * cols() + col;

    if (i >= size()) {
        throw std::out_of_range("Index out of range!");
    }

    return data_[i];
}  

bool Matrix::operator==(const Matrix& other) const {
    check_both_cpu(*this, other);

    if (cols() != other.cols() || rows() != other.rows()) {
        return false;
    }

    for (std::size_t i = 0; i < size(); i++) {
        if (data_[i] != other.data_[i]) {
            return false;
        }
    }

    return true;
}

bool Matrix::operator!=(const Matrix& other) const {
    return !(*this == other);
}

Matrix Matrix::sequential(std::size_t rows, std::size_t cols, Device device) {
    Matrix result(rows, cols, Device::CPU);

    for (std::size_t i = 0; i < result.size(); i++) {
        result.data_[i] = static_cast<double>(i + 1);
    }
    
    if (device != Device::CPU) {
        return result.to(device);
    } else {
        return result;
    }
}

Matrix Matrix::identity(std::size_t size, Device device) {
    Matrix result(size, size, Device::CPU);

    for (std::size_t row = 0; row < result.rows(); row++) {
        for (std::size_t col = 0; col < result.cols(); col++) { 
            result(row, col) = row == col ? 1.0 : 0.0;
        }
    }

    if (device != Device::CPU) {
        return result.to(device);
    } else {
        return result;
    }
}

Matrix Matrix::cpu_matmul(const Matrix& a, const Matrix& b) {
    check_both_cpu(a, b);
    check_compatible_shapes(a, b);

    Matrix c(a.rows(), b.cols(), Device::CPU);
    
    for (std::size_t row = 0; row < c.rows(); row++) {
        for (std::size_t col = 0; col < c.cols(); col++) {
            double sum = 0;

            for (std::size_t i = 0; i < a.cols(); i++) {
                sum += a(row, i) * b(i, col);
            }

            c(row, col) = sum;
        }
    }

    return c;
}

Matrix Matrix::cuda_matmul_naive(const Matrix& a, const Matrix& b) {
    check_both_cuda(a, b);
    check_compatible_shapes(a, b);

    Matrix c(a.rows(), b.cols(), Device::CUDA);

    launch_cuda_matmul_naive(a.data_, a.rows(), a.cols(), b.data_, b.rows(), b.cols(), c.data_);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());

    return c;
}

Matrix Matrix::cuda_matmul_tiled(const Matrix& a, const Matrix& b) {
    check_both_cuda(a, b);
    check_compatible_shapes(a, b);

    Matrix c(a.rows(), b.cols(), Device::CUDA);

    launch_cuda_matmul_tiled(a.data_, a.rows(), a.cols(), b.data_, b.rows(), b.cols(), c.data_);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());

    return c;
}

Matrix Matrix::cuda_matmul_tiled_coarse(const Matrix& a, const Matrix& b) {
    check_both_cuda(a, b);
    check_compatible_shapes(a, b);

    Matrix c(a.rows(), b.cols(), Device::CUDA);

    launch_cuda_matmul_tiled_coarse(a.data_, a.rows(), a.cols(), b.data_, b.rows(), b.cols(), c.data_);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());

    return c;
}

void Matrix::print() const {
    check_on_cpu();

    for (std::size_t row = 0; row < rows(); row++) {
        for (std::size_t col = 0; col < cols(); col++) {
            std::cout << (*this)(row, col) << " ";
        }
        std::cout << std::endl;
    }
}