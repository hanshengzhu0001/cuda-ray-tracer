#ifndef CAMERA_CUH
#define CAMERA_CUH

#include "vec3.cuh"
#include "ray.cuh"

class Camera {
public:
    Vec3 origin;
    Vec3 lower_left_corner;
    Vec3 horizontal;
    Vec3 vertical;

    __host__ __device__ Camera() {}

    __host__ __device__ Camera(Vec3 lookfrom, Vec3 lookat, Vec3 vup, 
                               float vfov, float aspect_ratio) {
        float theta = vfov * 3.14159265359f / 180.0f;
        float h = tanf(theta / 2.0f);
        float viewport_height = 2.0f * h;
        float viewport_width = aspect_ratio * viewport_height;

        Vec3 w = (lookfrom - lookat).normalize();
        Vec3 u = vup.cross(w).normalize();
        Vec3 v = w.cross(u);

        origin = lookfrom;
        horizontal = u * viewport_width;
        vertical = v * viewport_height;
        lower_left_corner = origin - horizontal / 2.0f - vertical / 2.0f - w;
    }

    __device__ Ray get_ray(float u, float v) const {
        return Ray(origin, lower_left_corner + horizontal * u + vertical * v - origin);
    }
};

#endif // CAMERA_CUH

