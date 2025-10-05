# CUDA Ray Tracer - High Performance 3D Rendering

A high-performance, GPU-accelerated path tracing renderer built with CUDA and C++. This project demonstrates advanced parallel computing techniques, performance optimization, and modern CUDA programming practices.

![CUDA](https://img.shields.io/badge/CUDA-12.0+-76B900?style=flat&logo=nvidia)
![C++](https://img.shields.io/badge/C++-17-00599C?style=flat&logo=cplusplus)
![CMake](https://img.shields.io/badge/CMake-3.18+-064F8C?style=flat&logo=cmake)

## 🚀 Features

### Rendering Capabilities
- **Physically-Based Path Tracing**: Realistic light transport simulation
- **Multiple Material Types**: Diffuse, metal, glass, and emissive materials
- **Anti-Aliasing**: Multi-sample per pixel rendering
- **Advanced Lighting**: Direct and indirect illumination with global illumination
- **Progressive Rendering**: Real-time preview with accumulation

### Performance Optimizations
- **Coalesced Memory Access**: Optimized GPU memory access patterns
- **Shared Memory Utilization**: Fast on-chip memory for frequently accessed data
- **Russian Roulette Path Termination**: Statistical optimization for path tracing
- **Fast Math Operations**: CUDA intrinsics for maximum throughput
- **Optimized Block/Grid Sizing**: Auto-tuned for different GPU architectures

### Profiling & Analysis
- **Integrated CUDA Profiler**: Event-based GPU timing
- **CPU Profiler**: Host-side performance tracking with RAII pattern
- **Memory Bandwidth Testing**: Device memory performance analysis
- **Comprehensive Benchmark Suite**: Multi-resolution performance testing
- **Performance Metrics**: Rays/second, FPS, time per pixel

## 📋 Requirements

### Software Dependencies
- **NVIDIA CUDA Toolkit**: 11.0 or higher (12.0+ recommended)
- **CMake**: 3.18 or higher
- **C++ Compiler**: GCC 9+, Clang 10+, or MSVC 2019+
- **NVIDIA GPU Driver**: Compatible with CUDA version

### Hardware Requirements
- **NVIDIA GPU**: Compute Capability 7.5 or higher
  - Recommended: RTX 3000/4000 series, A100, A10G
  - AWS EC2: g4dn, g5, or p3 instances

## 🏗️ Building the Project

### Local Build (Linux/macOS)

```bash
# Clone the repository
cd cuda_rendering

# Create build directory
mkdir build && cd build

# Configure with CMake
cmake ..

# Build
make -j$(nproc)

# Run the ray tracer
./cuda_raytracer

# Run benchmarks
./benchmark_raytracer
```

### Local Build (Windows)

```powershell
mkdir build
cd build
cmake .. -G "Visual Studio 16 2019" -A x64
cmake --build . --config Release
.\Release\cuda_raytracer.exe
```

## ☁️ AWS EC2 Setup Guide

### Step 1: Launch EC2 Instance

#### Recommended Instance Types
- **g4dn.xlarge**: Cost-effective, NVIDIA T4 GPU (16GB), $0.526/hour
- **g5.xlarge**: NVIDIA A10G GPU (24GB), $1.006/hour (best performance/cost)
- **p3.2xlarge**: NVIDIA V100 GPU (16GB), $3.06/hour (high performance)

#### Launch Configuration
```bash
# Choose AMI: Deep Learning AMI (Ubuntu 20.04) - comes with CUDA pre-installed
# Or use: Ubuntu 22.04 LTS (requires manual CUDA installation)
# Instance type: g4dn.xlarge or g5.xlarge
# Storage: 50GB EBS (gp3)
# Security Group: Allow SSH (port 22) from your IP
```

### Step 2: Connect to Instance

```bash
# SSH into your instance
ssh -i your-key.pem ubuntu@ec2-xx-xx-xx-xx.compute.amazonaws.com

# Verify GPU
nvidia-smi
```

### Step 3: Install Dependencies (if not using Deep Learning AMI)

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install build tools
sudo apt install -y build-essential cmake git

# Install CUDA Toolkit (if not pre-installed)
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.3.0/local_installers/cuda-repo-ubuntu2204-12-3-local_12.3.0-545.23.06-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2204-12-3-local_12.3.0-545.23.06-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2204-12-3-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt update
sudo apt install -y cuda

# Set environment variables
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### Step 4: Build and Run on EC2

```bash
# Clone repository
git clone <your-repo-url>
cd cuda_rendering

# Build project
mkdir build && cd build
cmake ..
make -j$(nproc)

# Run device info to verify GPU
./cuda_raytracer

# Run benchmarks
./benchmark_raytracer
```

### Step 5: Transfer Results

```bash
# From EC2, copy output image to S3
aws s3 cp output.ppm s3://your-bucket/

# Or download directly to your local machine
# From your local terminal:
scp -i your-key.pem ubuntu@ec2-xx-xx-xx-xx.compute.amazonaws.com:~/cuda_rendering/build/output.ppm .
```

### Step 6: Cost Optimization

```bash
# Stop instance when not in use (you only pay for storage)
aws ec2 stop-instances --instance-ids i-xxxxxxxxxxxxx

# Use Spot Instances for up to 90% cost savings
# Launch spot instance through AWS Console or CLI with --instance-market-options
```

## 🔧 Configuration

### Render Settings

Edit `src/main.cpp` to customize rendering:

```cpp
const int image_width = 1920;        // Output width
const int image_height = 1080;       // Output height
const int samples_per_pixel = 100;   // Quality (higher = better but slower)
const int max_depth = 50;            // Max ray bounces
```

### CUDA Architecture Targets

Edit `CMakeLists.txt` for your GPU:

```cmake
# For T4 (AWS g4dn)
set(CMAKE_CUDA_ARCHITECTURES 75)

# For A10G (AWS g5)
set(CMAKE_CUDA_ARCHITECTURES 86)

# For V100 (AWS p3)
set(CMAKE_CUDA_ARCHITECTURES 70)

# Multiple architectures
set(CMAKE_CUDA_ARCHITECTURES 75 86)
```

## 📊 Performance Profiling

### Using NVIDIA Nsight Systems

```bash
# Profile application
nsys profile --stats=true ./cuda_raytracer

# Generate detailed report
nsys profile -o report ./cuda_raytracer
nsys stats report.nsys-rep
```

### Using NVIDIA Nsight Compute

```bash
# Profile specific kernels
ncu --set full ./cuda_raytracer

# Export metrics
ncu --export report --set full ./cuda_raytracer
```

### Built-in Profiler

The application includes automatic profiling:
- GPU kernel timing with CUDA events
- CPU profiling with high-resolution timers
- Memory bandwidth testing
- Performance metrics (MRays/sec, FPS)

## 🎯 Optimization Techniques Demonstrated

### Memory Optimization
1. **Coalesced Memory Access**: Threads access consecutive memory addresses
2. **Structure of Arrays (SoA)**: Optimized data layout for GPU
3. **Pinned Memory**: Zero-copy memory for faster transfers
4. **Memory Pooling**: Reduced allocation overhead

### Compute Optimization
1. **Fast Math**: `--use_fast_math` compiler flag
2. **Loop Unrolling**: `#pragma unroll` for small loops
3. **Branch Prediction**: Minimize divergent branches
4. **Warp Efficiency**: 32-thread warp utilization
5. **Occupancy Tuning**: Optimal threads per block

### Algorithm Optimization
1. **Russian Roulette**: Early path termination
2. **Next Event Estimation**: Direct light sampling
3. **Progressive Rendering**: Interactive preview
4. **Adaptive Sampling**: Focus compute where needed

## 📈 Expected Performance

### T4 GPU (AWS g4dn.xlarge)
- 1920x1080 @ 10 SPP: ~50-80 MRays/s
- 1920x1080 @ 100 SPP: ~55-75 MRays/s

### A10G GPU (AWS g5.xlarge)
- 1920x1080 @ 10 SPP: ~120-150 MRays/s
- 1920x1080 @ 100 SPP: ~125-145 MRays/s

### RTX 4090
- 1920x1080 @ 10 SPP: ~300-400 MRays/s
- 1920x1080 @ 100 SPP: ~320-380 MRays/s

## 🎨 Example Scenes

The project includes two pre-configured scenes:

1. **Cornell Box Scene**: Complex scene with multiple materials and lighting
2. **Simple Scene**: Fast rendering for testing and development

To switch scenes, modify `src/main.cpp`:

```cpp
// Use simple scene
d_spheres = create_simple_scene(&num_spheres);

// Use Cornell box scene (default)
d_spheres = create_cornell_box_scene(&num_spheres);
```

## 🐛 Troubleshooting

### CUDA Out of Memory
- Reduce resolution or samples per pixel
- Use `cudaDeviceSetLimit()` to manage cache sizes

### Slow Rendering
- Check GPU utilization with `nvidia-smi`
- Verify correct compute architecture in CMake
- Run benchmarks to identify bottlenecks

### Build Errors
- Ensure CUDA toolkit is in PATH
- Check CMake CUDA language support
- Verify GCC version compatibility with CUDA

## 📚 Learning Resources

### CUDA Programming
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

### Ray Tracing
- [Ray Tracing in One Weekend](https://raytracing.github.io/)
- [Physically Based Rendering Book](https://www.pbr-book.org/)

### GPU Optimization
- [NVIDIA GPU Architecture Whitepapers](https://www.nvidia.com/en-us/data-center/resources/)
- [Nsight Profiling Tools Documentation](https://developer.nvidia.com/nsight-systems)

## 🔬 Advanced Usage

### Custom Materials

Add new materials by extending the Material struct in `include/sphere.cuh`:

```cpp
struct Material {
    Vec3 albedo;
    float roughness;
    float metallic;
    float emission;
    int type; // Add new type ID
    // Add your custom parameters
};
```

### Multi-GPU Support

For multi-GPU rendering, modify `src/main.cpp` to partition the framebuffer:

```cpp
cudaSetDevice(gpu_id);
// Render tile for this GPU
```

### Integration with Other Tools

Export to standard formats:
- Implement PNG/EXR export with stb_image_write or OpenEXR
- Add HDR environment map support
- Integrate with Blender for scene import

## 🤝 Contributing

This is a demonstration project showcasing CUDA programming and optimization techniques. Feel free to use it as a learning resource or starting point for your own rendering projects.

## 📝 License

This project is provided as-is for educational and demonstration purposes.

## 👨‍💻 Author

Created to demonstrate:
- High-performance CUDA programming
- GPU optimization techniques
- Modern C++17 features
- Professional project structure
- Cloud computing deployment (AWS EC2)

## 🎓 Skills Demonstrated

- ✅ CUDA parallel programming
- ✅ Performance profiling and optimization
- ✅ Memory management and bandwidth optimization
- ✅ Modern C++ (C++17)
- ✅ CMake build system
- ✅ GPU architecture understanding
- ✅ Cloud deployment (AWS EC2)
- ✅ Ray tracing algorithms
- ✅ Physically-based rendering
- ✅ Code organization and documentation

---

**Happy Rendering! 🎨✨**

