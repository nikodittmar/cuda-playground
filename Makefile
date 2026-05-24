CXX  := g++
NVCC := nvcc

TARGET := benchmark

SRC_DIR := src
INC_DIR := include
BUILD_DIR := build

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -I$(INC_DIR)
NVCCFLAGS := -std=c++17 -O3 -I$(INC_DIR)

CPP_SRCS := $(SRC_DIR)/main.cpp
CUDA_CPP_SRCS := $(SRC_DIR)/matrix.cpp
CU_SRCS  := $(SRC_DIR)/matrix_kernels.cu

CPP_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
CUDA_CPP_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(CUDA_CPP_SRCS))
CU_OBJS  := $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(CU_SRCS))

OBJS := $(CPP_OBJS) $(CUDA_CPP_OBJS) $(CU_OBJS)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

$(BUILD_DIR)/main.o: $(SRC_DIR)/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/matrix.o: $(SRC_DIR)/matrix.cpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -x cu -c $< -o $@

$(BUILD_DIR)/matrix_kernels.o: $(SRC_DIR)/matrix_kernels.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

.PHONY: all run clean