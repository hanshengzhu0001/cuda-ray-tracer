cmake_minimum_required(VERSION 3.18)
project(CUDARayTracer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# CUDA architecture - modify based on your GPU
# For AWS EC2 g4dn instances (T4 GPU): compute_75
# For AWS EC2 g5 instances (A10G GPU): compute_86
# For AWS EC2 p3 instances (V100 GPU): compute_70
set(CMAKE_CUDA_ARCHITECTURES 75 86)

# Optimization flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")

# Add profiling support
option(ENABLE_PROFILING "Enable CUDA profiling" ON)
if(ENABLE_PROFILING)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CUDAToolkit_INCLUDE_DIRS})

# Source files
set(CUDA_SOURCES
    src/ray_tracer.cu
    src/scene.cu
    src/materials.cu
    src/cuda_utils.cu
)

set(CPP_SOURCES
    src/main.cpp
    src/image_writer.cpp
    src/profiler.cpp
)

# Create executable
add_executable(cuda_raytracer ${CUDA_SOURCES} ${CPP_SOURCES})

# Link CUDA libraries
target_link_libraries(cuda_raytracer CUDA::cudart CUDA::cuda_driver)

# Set CUDA properties
set_target_properties(cuda_raytracer PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Optional: Add performance benchmark executable
add_executable(benchmark_raytracer src/benchmark.cpp ${CUDA_SOURCES})
target_link_libraries(benchmark_raytracer CUDA::cudart CUDA::cuda_driver)
set_target_properties(benchmark_raytracer PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

