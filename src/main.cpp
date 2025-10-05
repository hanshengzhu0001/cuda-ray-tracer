#include "cuda_utils.cuh"
#include "vec3.cuh"
#include "ray.cuh"
#include "sphere.cuh"
#include "camera.cuh"
#include "image_writer.h"
#include "profiler.h"
#include <curand_kernel.h>
#include <iostream>
#include <vector>
#include <ctime>

// External CUDA functions
extern "C" {
    void launch_render(float* d_output, int width, int height, int samples_per_pixel,
                      Camera camera, Sphere* d_spheres, int num_spheres,
                      curandState* d_rand_states, int max_depth);
    
    Sphere* create_cornell_box_scene(int* num_spheres);
    Sphere* create_simple_scene(int* num_spheres);
}

int main(int argc, char** argv) {
    PROFILE_SCOPE("Total Execution Time");
    
    std::cout << "╔═══════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║        CUDA Ray Tracer - High Performance Rendering      ║" << std::endl;
    std::cout << "╚═══════════════════════════════════════════════════════════╝\n" << std::endl;

    // Print device information
    {
        PROFILE_SCOPE("Device Query");
        print_device_info();
    }

    // Run memory bandwidth test
    {
        PROFILE_SCOPE("Memory Bandwidth Test");
        test_memory_bandwidth();
    }

    // Rendering configuration
    const int image_width = 1920;
    const int image_height = 1080;
    const int samples_per_pixel = 100;
    const int max_depth = 50;
    const float aspect_ratio = static_cast<float>(image_width) / image_height;

    std::cout << "Render Settings:" << std::endl;
    std::cout << "  Resolution: " << image_width << "x" << image_height << std::endl;
    std::cout << "  Samples per pixel: " << samples_per_pixel << std::endl;
    std::cout << "  Max ray depth: " << max_depth << std::endl;
    std::cout << "  Total pixels: " << (image_width * image_height) << std::endl;
    std::cout << "  Total rays: " << (image_width * image_height * samples_per_pixel) << " (approximate)\n" << std::endl;

    // Setup camera
    Vec3 lookfrom(13, 2, 3);
    Vec3 lookat(0, 0, 0);
    Vec3 vup(0, 1, 0);
    float vfov = 20.0f;
    Camera camera(lookfrom, lookat, vup, vfov, aspect_ratio);

    // Create scene
    int num_spheres;
    Sphere* d_spheres;
    {
        PROFILE_SCOPE("Scene Creation");
        d_spheres = create_cornell_box_scene(&num_spheres);
        std::cout << "Scene created with " << num_spheres << " objects\n" << std::endl;
    }

    // Allocate device memory for output
    const int num_pixels = image_width * image_height;
    float* d_output;
    {
        PROFILE_SCOPE("Device Memory Allocation");
        CUDA_CHECK(cudaMalloc(&d_output, num_pixels * 3 * sizeof(float)));
    }

    // Initialize random states
    curandState* d_rand_states;
    {
        PROFILE_SCOPE("Random State Initialization");
        CUDA_CHECK(cudaMalloc(&d_rand_states, num_pixels * sizeof(curandState)));
        
        int block_size = 256;
        int grid_size = (num_pixels + block_size - 1) / block_size;
        
        CUDATimer timer("Random State Init Kernel");
        timer.start();
        init_random_states<<<grid_size, block_size>>>(d_rand_states, time(nullptr), num_pixels);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        timer.stop();
    }

    // Render scene
    {
        PROFILE_SCOPE("CUDA Rendering");
        std::cout << "Starting render..." << std::endl;
        
        CUDATimer timer("Main Render Kernel");
        timer.start();
        launch_render(d_output, image_width, image_height, samples_per_pixel,
                     camera, d_spheres, num_spheres, d_rand_states, max_depth);
        float render_time = timer.stop();
        
        // Calculate performance metrics
        long long total_rays = static_cast<long long>(num_pixels) * samples_per_pixel;
        float rays_per_second = (total_rays / (render_time / 1000.0f));
        float mrays_per_second = rays_per_second / 1000000.0f;
        
        std::cout << "\nPerformance Metrics:" << std::endl;
        std::cout << "  Total rays traced: " << total_rays << std::endl;
        std::cout << "  Rays per second: " << static_cast<long long>(rays_per_second) << std::endl;
        std::cout << "  Million rays/sec: " << mrays_per_second << " MRays/s" << std::endl;
        std::cout << "  Time per pixel: " << (render_time / num_pixels) << " ms" << std::endl;
    }

    // Copy result back to host
    std::vector<float> h_output(num_pixels * 3);
    {
        PROFILE_SCOPE("Device to Host Transfer");
        CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 
                             num_pixels * 3 * sizeof(float), 
                             cudaMemcpyDeviceToHost));
    }

    // Save image
    {
        PROFILE_SCOPE("Image Export");
        ImageWriter::write_ppm("output.ppm", h_output, image_width, image_height);
    }

    // Cleanup
    {
        PROFILE_SCOPE("Cleanup");
        CUDA_CHECK(cudaFree(d_output));
        CUDA_CHECK(cudaFree(d_rand_states));
        CUDA_CHECK(cudaFree(d_spheres));
    }

    // Print profiling report
    Profiler::getInstance().print_report();

    std::cout << "\n✓ Rendering complete!" << std::endl;
    std::cout << "╔═══════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║              Output saved to: output.ppm                  ║" << std::endl;
    std::cout << "╚═══════════════════════════════════════════════════════════╝" << std::endl;

    return 0;
}

