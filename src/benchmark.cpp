#include "cuda_utils.cuh"
#include "vec3.cuh"
#include "ray.cuh"
#include "sphere.cuh"
#include "camera.cuh"
#include <curand_kernel.h>
#include <iostream>
#include <vector>
#include <ctime>
#include <iomanip>

extern "C" {
    void launch_render(float* d_output, int width, int height, int samples_per_pixel,
                      Camera camera, Sphere* d_spheres, int num_spheres,
                      curandState* d_rand_states, int max_depth);
    
    Sphere* create_simple_scene(int* num_spheres);
}

struct BenchmarkResult {
    int width;
    int height;
    int samples;
    float time_ms;
    float mrays_per_sec;
};

void run_benchmark(int width, int height, int samples, int max_depth,
                  Sphere* d_spheres, int num_spheres,
                  BenchmarkResult& result) {
    const int num_pixels = width * height;
    
    // Setup camera
    Vec3 lookfrom(3, 3, 2);
    Vec3 lookat(0, 0, -1);
    Vec3 vup(0, 1, 0);
    float aspect_ratio = static_cast<float>(width) / height;
    Camera camera(lookfrom, lookat, vup, 20.0f, aspect_ratio);
    
    // Allocate memory
    float* d_output;
    curandState* d_rand_states;
    CUDA_CHECK(cudaMalloc(&d_output, num_pixels * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rand_states, num_pixels * sizeof(curandState)));
    
    // Initialize random states
    int block_size = 256;
    int grid_size = (num_pixels + block_size - 1) / block_size;
    init_random_states<<<grid_size, block_size>>>(d_rand_states, time(nullptr), num_pixels);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark rendering
    CUDATimer timer("Benchmark");
    timer.start();
    launch_render(d_output, width, height, samples, camera, d_spheres, 
                 num_spheres, d_rand_states, max_depth);
    float elapsed = timer.stop();
    
    // Calculate metrics
    long long total_rays = static_cast<long long>(num_pixels) * samples;
    float rays_per_sec = total_rays / (elapsed / 1000.0f);
    
    result.width = width;
    result.height = height;
    result.samples = samples;
    result.time_ms = elapsed;
    result.mrays_per_sec = rays_per_sec / 1000000.0f;
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_rand_states));
}

int main() {
    std::cout << "╔═══════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║          CUDA Ray Tracer - Performance Benchmark         ║" << std::endl;
    std::cout << "╚═══════════════════════════════════════════════════════════╝\n" << std::endl;

    print_device_info();
    
    // Create simple scene
    int num_spheres;
    Sphere* d_spheres = create_simple_scene(&num_spheres);
    std::cout << "Benchmark scene: " << num_spheres << " objects\n" << std::endl;
    
    // Define benchmark configurations
    struct Config {
        int width, height, samples;
    };
    
    std::vector<Config> configs = {
        {640, 480, 10},
        {800, 600, 10},
        {1280, 720, 10},
        {1920, 1080, 10},
        {1920, 1080, 50},
        {1920, 1080, 100},
        {2560, 1440, 10},
        {3840, 2160, 10}, // 4K
    };
    
    const int max_depth = 50;
    std::vector<BenchmarkResult> results;
    
    std::cout << "Running benchmarks..." << std::endl;
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" << std::endl;
    
    for (const auto& config : configs) {
        std::cout << "Testing " << config.width << "x" << config.height 
                  << " @ " << config.samples << " SPP... " << std::flush;
        
        BenchmarkResult result;
        run_benchmark(config.width, config.height, config.samples, max_depth,
                     d_spheres, num_spheres, result);
        results.push_back(result);
        
        std::cout << "✓" << std::endl;
    }
    
    // Print results table
    std::cout << "\n╔═══════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║                    Benchmark Results                      ║" << std::endl;
    std::cout << "╠═══════════════════════════════════════════════════════════╣" << std::endl;
    std::cout << "║ Resolution    │ SPP  │ Time (ms)  │  MRays/s  │  FPS    ║" << std::endl;
    std::cout << "╠═══════════════════════════════════════════════════════════╣" << std::endl;
    
    for (const auto& r : results) {
        float fps = 1000.0f / r.time_ms;
        
        std::cout << "║ " << std::setw(4) << r.width << "x" << std::setw(4) << r.height 
                  << "     │ " << std::setw(4) << r.samples
                  << " │ " << std::setw(10) << std::fixed << std::setprecision(2) << r.time_ms
                  << " │ " << std::setw(9) << std::fixed << std::setprecision(2) << r.mrays_per_sec
                  << " │ " << std::setw(7) << std::fixed << std::setprecision(3) << fps
                  << " ║" << std::endl;
    }
    
    std::cout << "╚═══════════════════════════════════════════════════════════╝" << std::endl;
    
    // Find best performing configuration
    auto best = std::max_element(results.begin(), results.end(),
        [](const BenchmarkResult& a, const BenchmarkResult& b) {
            return a.mrays_per_sec < b.mrays_per_sec;
        });
    
    std::cout << "\n🏆 Best Performance: " << best->width << "x" << best->height 
              << " @ " << best->samples << " SPP" << std::endl;
    std::cout << "   " << best->mrays_per_sec << " MRays/s" << std::endl;
    
    // Performance recommendations
    std::cout << "\n📊 Performance Analysis:" << std::endl;
    std::cout << "   - For real-time preview (>30 FPS): Use lower SPP (1-4) or smaller resolution" << std::endl;
    std::cout << "   - For production quality: 100+ SPP recommended" << std::endl;
    std::cout << "   - GPU utilization is optimal at higher resolutions" << std::endl;
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_spheres));
    
    std::cout << "\n✓ Benchmark complete!" << std::endl;
    
    return 0;
}

