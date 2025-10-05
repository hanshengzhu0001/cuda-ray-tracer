#include "sphere.cuh"
#include "cuda_utils.cuh"
#include <vector>

// Create a sample scene with various materials
extern "C" Sphere* create_cornell_box_scene(int* num_spheres) {
    std::vector<Sphere> spheres;

    // Ground
    Material ground_mat = {Vec3(0.5f, 0.5f, 0.5f), 1.0f, 0.0f, 0.0f, 0};
    spheres.push_back(Sphere(Vec3(0, -1000, 0), 1000, ground_mat));

    // Large spheres
    Material glass_mat = {Vec3(1.0f, 1.0f, 1.0f), 0.0f, 0.0f, 0.0f, 2};
    spheres.push_back(Sphere(Vec3(0, 1, 0), 1.0f, glass_mat));

    Material diffuse_mat = {Vec3(0.4f, 0.2f, 0.1f), 0.0f, 0.0f, 0.0f, 0};
    spheres.push_back(Sphere(Vec3(-4, 1, 0), 1.0f, diffuse_mat));

    Material metal_mat = {Vec3(0.7f, 0.6f, 0.5f), 0.0f, 1.0f, 0.0f, 1};
    spheres.push_back(Sphere(Vec3(4, 1, 0), 1.0f, metal_mat));

    // Random small spheres
    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            float choose_mat = static_cast<float>(rand()) / RAND_MAX;
            Vec3 center(a + 0.9f * static_cast<float>(rand()) / RAND_MAX, 
                       0.2f, 
                       b + 0.9f * static_cast<float>(rand()) / RAND_MAX);

            if ((center - Vec3(4, 0.2f, 0)).length() > 0.9f) {
                Material sphere_material;

                if (choose_mat < 0.8f) {
                    // Diffuse
                    Vec3 albedo(static_cast<float>(rand()) / RAND_MAX * static_cast<float>(rand()) / RAND_MAX,
                               static_cast<float>(rand()) / RAND_MAX * static_cast<float>(rand()) / RAND_MAX,
                               static_cast<float>(rand()) / RAND_MAX * static_cast<float>(rand()) / RAND_MAX);
                    sphere_material = {albedo, 0.0f, 0.0f, 0.0f, 0};
                } else if (choose_mat < 0.95f) {
                    // Metal
                    Vec3 albedo(0.5f + 0.5f * static_cast<float>(rand()) / RAND_MAX,
                               0.5f + 0.5f * static_cast<float>(rand()) / RAND_MAX,
                               0.5f + 0.5f * static_cast<float>(rand()) / RAND_MAX);
                    float roughness = 0.5f * static_cast<float>(rand()) / RAND_MAX;
                    sphere_material = {albedo, roughness, 1.0f, 0.0f, 1};
                } else {
                    // Glass
                    sphere_material = {Vec3(1.0f, 1.0f, 1.0f), 0.0f, 0.0f, 0.0f, 2};
                }

                spheres.push_back(Sphere(center, 0.2f, sphere_material));
            }
        }
    }

    // Light source
    Material light_mat = {Vec3(1.0f, 1.0f, 1.0f), 0.0f, 0.0f, 10.0f, 3};
    spheres.push_back(Sphere(Vec3(0, 10, 0), 2.0f, light_mat));

    *num_spheres = spheres.size();

    // Allocate device memory
    Sphere* d_spheres;
    CUDA_CHECK(cudaMalloc(&d_spheres, spheres.size() * sizeof(Sphere)));
    CUDA_CHECK(cudaMemcpy(d_spheres, spheres.data(), 
                         spheres.size() * sizeof(Sphere), 
                         cudaMemcpyHostToDevice));

    return d_spheres;
}

// Simple scene for quick testing
extern "C" Sphere* create_simple_scene(int* num_spheres) {
    std::vector<Sphere> spheres;

    // Ground
    Material ground_mat = {Vec3(0.8f, 0.8f, 0.0f), 0.0f, 0.0f, 0.0f, 0};
    spheres.push_back(Sphere(Vec3(0, -100.5f, -1), 100, ground_mat));

    // Center sphere - diffuse
    Material center_mat = {Vec3(0.1f, 0.2f, 0.5f), 0.0f, 0.0f, 0.0f, 0};
    spheres.push_back(Sphere(Vec3(0, 0, -1), 0.5f, center_mat));

    // Left sphere - metal
    Material left_mat = {Vec3(0.8f, 0.8f, 0.8f), 0.3f, 1.0f, 0.0f, 1};
    spheres.push_back(Sphere(Vec3(-1, 0, -1), 0.5f, left_mat));

    // Right sphere - glass
    Material right_mat = {Vec3(1.0f, 1.0f, 1.0f), 0.0f, 0.0f, 0.0f, 2};
    spheres.push_back(Sphere(Vec3(1, 0, -1), 0.5f, right_mat));

    // Light
    Material light_mat = {Vec3(1.0f, 1.0f, 1.0f), 0.0f, 0.0f, 5.0f, 3};
    spheres.push_back(Sphere(Vec3(0, 5, -1), 1.0f, light_mat));

    *num_spheres = spheres.size();

    Sphere* d_spheres;
    CUDA_CHECK(cudaMalloc(&d_spheres, spheres.size() * sizeof(Sphere)));
    CUDA_CHECK(cudaMemcpy(d_spheres, spheres.data(), 
                         spheres.size() * sizeof(Sphere), 
                         cudaMemcpyHostToDevice));

    return d_spheres;
}

