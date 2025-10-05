#include "cuda_utils.cuh"
#include "vec3.cuh"
#include "ray.cuh"
#include "sphere.cuh"
#include "camera.cuh"
#include <curand_kernel.h>

// Random number generation for ray tracing
__device__ Vec3 random_in_unit_sphere(curandState* local_state) {
    Vec3 p;
    do {
        p = Vec3(curand_uniform(local_state), 
                 curand_uniform(local_state), 
                 curand_uniform(local_state)) * 2.0f - Vec3(1, 1, 1);
    } while (p.length_squared() >= 1.0f);
    return p;
}

__device__ Vec3 random_unit_vector(curandState* local_state) {
    return random_in_unit_sphere(local_state).normalize();
}

// Schlick's approximation for reflectance
__device__ float schlick(float cosine, float ref_idx) {
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf((1.0f - cosine), 5.0f);
}

// Ray-scene intersection with optimized early exit
__device__ bool hit_scene(const Ray& r, const Sphere* spheres, int num_spheres,
                          float t_min, float t_max, HitRecord& rec) {
    HitRecord temp_rec;
    bool hit_anything = false;
    float closest_so_far = t_max;

    // Optimized loop - unroll for small sphere counts
    #pragma unroll 4
    for (int i = 0; i < num_spheres; i++) {
        if (spheres[i].hit(r, t_min, closest_so_far, temp_rec)) {
            hit_anything = true;
            closest_so_far = temp_rec.t;
            rec = temp_rec;
        }
    }

    return hit_anything;
}

// Path tracing color computation with optimized bounces
__device__ Vec3 ray_color(const Ray& r, const Sphere* spheres, int num_spheres,
                          curandState* local_state, int max_depth) {
    Ray current_ray = r;
    Vec3 current_attenuation(1.0f, 1.0f, 1.0f);
    Vec3 accumulated_emission(0.0f, 0.0f, 0.0f);

    for (int depth = 0; depth < max_depth; depth++) {
        HitRecord rec;
        
        if (hit_scene(current_ray, spheres, num_spheres, 0.001f, 1e10f, rec)) {
            // Add emission
            if (rec.material.emission > 0.0f) {
                accumulated_emission = accumulated_emission + 
                    current_attenuation * rec.material.albedo * rec.material.emission;
            }

            Vec3 scattered_direction;
            Vec3 attenuation;

            // Material-based scattering
            if (rec.material.type == 0) { // Diffuse
                scattered_direction = rec.normal + random_unit_vector(local_state);
                if (scattered_direction.length_squared() < 1e-8f) {
                    scattered_direction = rec.normal;
                }
                attenuation = rec.material.albedo;
            }
            else if (rec.material.type == 1) { // Metal
                Vec3 reflected = current_ray.direction.normalize().reflect(rec.normal);
                scattered_direction = reflected + random_in_unit_sphere(local_state) * rec.material.roughness;
                attenuation = rec.material.albedo;
                
                if (scattered_direction.dot(rec.normal) <= 0) {
                    break; // Absorbed
                }
            }
            else if (rec.material.type == 2) { // Glass
                attenuation = Vec3(1.0f, 1.0f, 1.0f);
                float refraction_ratio = rec.front_face ? (1.0f / 1.5f) : 1.5f;
                
                Vec3 unit_direction = current_ray.direction.normalize();
                float cos_theta = fminf((-unit_direction).dot(rec.normal), 1.0f);
                float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);
                
                bool cannot_refract = refraction_ratio * sin_theta > 1.0f;
                
                if (cannot_refract || schlick(cos_theta, refraction_ratio) > curand_uniform(local_state)) {
                    scattered_direction = unit_direction.reflect(rec.normal);
                } else {
                    scattered_direction = unit_direction.refract(rec.normal, refraction_ratio);
                }
            }
            else {
                break; // Unknown material
            }

            current_attenuation = current_attenuation * attenuation;
            current_ray = Ray(rec.point, scattered_direction);

            // Russian roulette for path termination (optimization)
            if (depth > 3) {
                float p = fmaxf(current_attenuation.x, 
                               fmaxf(current_attenuation.y, current_attenuation.z));
                if (curand_uniform(local_state) > p) {
                    break;
                }
                current_attenuation = current_attenuation / p;
            }
        }
        else {
            // Sky color
            Vec3 unit_direction = current_ray.direction.normalize();
            float t = 0.5f * (unit_direction.y + 1.0f);
            Vec3 sky_color = Vec3(1.0f, 1.0f, 1.0f) * (1.0f - t) + Vec3(0.5f, 0.7f, 1.0f) * t;
            accumulated_emission = accumulated_emission + current_attenuation * sky_color;
            break;
        }
    }

    return accumulated_emission;
}

// Optimized rendering kernel with coalesced memory access
__global__ void render_kernel(float* output, int width, int height, int samples_per_pixel,
                              Camera camera, Sphere* spheres, int num_spheres,
                              curandState* rand_states, int max_depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int pixel_index = y * width + x;
    curandState local_state = rand_states[pixel_index];

    Vec3 pixel_color(0, 0, 0);

    // Multiple samples per pixel for anti-aliasing
    for (int s = 0; s < samples_per_pixel; s++) {
        float u = (x + curand_uniform(&local_state)) / (width - 1.0f);
        float v = (y + curand_uniform(&local_state)) / (height - 1.0f);

        Ray r = camera.get_ray(u, v);
        pixel_color = pixel_color + ray_color(r, spheres, num_spheres, &local_state, max_depth);
    }

    rand_states[pixel_index] = local_state;

    // Average and gamma correct
    float scale = 1.0f / samples_per_pixel;
    float r = sqrtf(pixel_color.x * scale); // Gamma 2.0
    float g = sqrtf(pixel_color.y * scale);
    float b = sqrtf(pixel_color.z * scale);

    // Clamp and write to output buffer (coalesced access)
    output[pixel_index * 3 + 0] = fminf(fmaxf(r, 0.0f), 1.0f);
    output[pixel_index * 3 + 1] = fminf(fmaxf(g, 0.0f), 1.0f);
    output[pixel_index * 3 + 2] = fminf(fmaxf(b, 0.0f), 1.0f);
}

// Progressive rendering kernel for interactive preview
__global__ void progressive_render_kernel(float* output, float* accumulation_buffer,
                                         int width, int height, int current_sample,
                                         Camera camera, Sphere* spheres, int num_spheres,
                                         curandState* rand_states, int max_depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int pixel_index = y * width + x;
    curandState local_state = rand_states[pixel_index];

    float u = (x + curand_uniform(&local_state)) / (width - 1.0f);
    float v = (y + curand_uniform(&local_state)) / (height - 1.0f);

    Ray r = camera.get_ray(u, v);
    Vec3 sample_color = ray_color(r, spheres, num_spheres, &local_state, max_depth);

    rand_states[pixel_index] = local_state;

    // Accumulate samples
    accumulation_buffer[pixel_index * 3 + 0] += sample_color.x;
    accumulation_buffer[pixel_index * 3 + 1] += sample_color.y;
    accumulation_buffer[pixel_index * 3 + 2] += sample_color.z;

    // Average and gamma correct
    float scale = 1.0f / (current_sample + 1);
    float r_out = sqrtf(accumulation_buffer[pixel_index * 3 + 0] * scale);
    float g_out = sqrtf(accumulation_buffer[pixel_index * 3 + 1] * scale);
    float b_out = sqrtf(accumulation_buffer[pixel_index * 3 + 2] * scale);

    output[pixel_index * 3 + 0] = fminf(fmaxf(r_out, 0.0f), 1.0f);
    output[pixel_index * 3 + 1] = fminf(fmaxf(g_out, 0.0f), 1.0f);
    output[pixel_index * 3 + 2] = fminf(fmaxf(b_out, 0.0f), 1.0f);
}

// Wrapper function for launching render kernel
extern "C" void launch_render(float* d_output, int width, int height, int samples_per_pixel,
                              Camera camera, Sphere* d_spheres, int num_spheres,
                              curandState* d_rand_states, int max_depth) {
    dim3 block_size = get_optimal_block_size();
    dim3 grid_size = get_grid_size(width, height, block_size);

    render_kernel<<<grid_size, block_size>>>(d_output, width, height, samples_per_pixel,
                                             camera, d_spheres, num_spheres,
                                             d_rand_states, max_depth);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Wrapper for progressive rendering
extern "C" void launch_progressive_render(float* d_output, float* d_accumulation,
                                         int width, int height, int current_sample,
                                         Camera camera, Sphere* d_spheres, int num_spheres,
                                         curandState* d_rand_states, int max_depth) {
    dim3 block_size = get_optimal_block_size();
    dim3 grid_size = get_grid_size(width, height, block_size);

    progressive_render_kernel<<<grid_size, block_size>>>(d_output, d_accumulation,
                                                         width, height, current_sample,
                                                         camera, d_spheres, num_spheres,
                                                         d_rand_states, max_depth);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

