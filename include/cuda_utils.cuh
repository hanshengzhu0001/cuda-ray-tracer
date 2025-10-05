#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <iostream>
#include <chrono>

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(error) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while(0)

// Profiling timer class
class CUDATimer {
private:
    cudaEvent_t start_event, stop_event;
    std::string name;

public:
    CUDATimer(const std::string& timer_name) : name(timer_name) {
        CUDA_CHECK(cudaEventCreate(&start_event));
        CUDA_CHECK(cudaEventCreate(&stop_event));
    }

    ~CUDATimer() {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    void start() {
        CUDA_CHECK(cudaEventRecord(start_event, 0));
    }

    float stop() {
        CUDA_CHECK(cudaEventRecord(stop_event, 0));
        CUDA_CHECK(cudaEventSynchronize(stop_event));
        float elapsed_time;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_time, start_event, stop_event));
        std::cout << "[" << name << "] Elapsed time: " << elapsed_time << " ms" << std::endl;
        return elapsed_time;
    }
};

// Initialize random states for each thread
__global__ void init_random_states(curandState* states, unsigned long seed, int num_pixels);

// Get optimal block size for kernel launch
inline dim3 get_optimal_block_size() {
    return dim3(16, 16);
}

inline dim3 get_grid_size(int width, int height, dim3 block_size) {
    return dim3((width + block_size.x - 1) / block_size.x,
                (height + block_size.y - 1) / block_size.y);
}

// Memory bandwidth tester
void test_memory_bandwidth();

// Device query utility
void print_device_info();

#endif // CUDA_UTILS_CUH

