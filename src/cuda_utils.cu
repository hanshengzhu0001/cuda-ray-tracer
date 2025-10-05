#include "cuda_utils.cuh"

__global__ void init_random_states(curandState* states, unsigned long seed, int num_pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_pixels) {
        curand_init(seed + idx, idx, 0, &states[idx]);
    }
}

void print_device_info() {
    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    
    std::cout << "\n=== CUDA Device Information ===" << std::endl;
    std::cout << "Number of CUDA devices: " << device_count << std::endl;
    
    for (int i = 0; i < device_count; i++) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        
        std::cout << "\nDevice " << i << ": " << prop.name << std::endl;
        std::cout << "  Compute Capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "  Total Global Memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB" << std::endl;
        std::cout << "  Shared Memory per Block: " << prop.sharedMemPerBlock / 1024 << " KB" << std::endl;
        std::cout << "  Registers per Block: " << prop.regsPerBlock << std::endl;
        std::cout << "  Warp Size: " << prop.warpSize << std::endl;
        std::cout << "  Max Threads per Block: " << prop.maxThreadsPerBlock << std::endl;
        std::cout << "  Max Threads per MP: " << prop.maxThreadsPerMultiProcessor << std::endl;
        std::cout << "  Number of SMs: " << prop.multiProcessorCount << std::endl;
        std::cout << "  Max Grid Size: " << prop.maxGridSize[0] << " x " 
                  << prop.maxGridSize[1] << " x " << prop.maxGridSize[2] << std::endl;
        std::cout << "  Clock Rate: " << prop.clockRate / 1000 << " MHz" << std::endl;
        std::cout << "  Memory Clock Rate: " << prop.memoryClockRate / 1000 << " MHz" << std::endl;
        std::cout << "  Memory Bus Width: " << prop.memoryBusWidth << " bits" << std::endl;
        std::cout << "  L2 Cache Size: " << prop.l2CacheSize / 1024 << " KB" << std::endl;
        std::cout << "  Concurrent Kernels: " << (prop.concurrentKernels ? "Yes" : "No") << std::endl;
    }
    std::cout << "==============================\n" << std::endl;
}

// Simple memory bandwidth test kernel
__global__ void memory_copy_kernel(float* dst, const float* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

void test_memory_bandwidth() {
    const int size = 100 * 1024 * 1024; // 100M floats = 400 MB
    const int bytes = size * sizeof(float);
    
    float *h_data = new float[size];
    float *d_src, *d_dst;
    
    // Initialize host data
    for (int i = 0; i < size; i++) {
        h_data[i] = static_cast<float>(i);
    }
    
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    
    std::cout << "\n=== Memory Bandwidth Test ===" << std::endl;
    
    // Host to Device
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_src, h_data, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float h2d_time;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_time, start, stop));
    float h2d_bandwidth = (bytes / (1024.0f * 1024.0f * 1024.0f)) / (h2d_time / 1000.0f);
    std::cout << "Host to Device: " << h2d_bandwidth << " GB/s" << std::endl;
    
    // Device to Device
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    
    CUDA_CHECK(cudaEventRecord(start));
    memory_copy_kernel<<<grid_size, block_size>>>(d_dst, d_src, size);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float d2d_time;
    CUDA_CHECK(cudaEventElapsedTime(&d2d_time, start, stop));
    float d2d_bandwidth = (bytes / (1024.0f * 1024.0f * 1024.0f)) / (d2d_time / 1000.0f);
    std::cout << "Device to Device: " << d2d_bandwidth << " GB/s" << std::endl;
    
    // Device to Host
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(h_data, d_dst, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float d2h_time;
    CUDA_CHECK(cudaEventElapsedTime(&d2h_time, start, stop));
    float d2h_bandwidth = (bytes / (1024.0f * 1024.0f * 1024.0f)) / (d2h_time / 1000.0f);
    std::cout << "Device to Host: " << d2h_bandwidth << " GB/s" << std::endl;
    std::cout << "============================\n" << std::endl;
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    delete[] h_data;
}

