#ifndef VEC3_CUH
#define VEC3_CUH

#include <cuda_runtime.h>
#include <cmath>

// 3D vector class optimized for CUDA
class Vec3 {
public:
    float x, y, z;

    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float x, float y, float z) : x(x), y(y), z(z) {}

    __host__ __device__ inline Vec3 operator+(const Vec3& v) const {
        return Vec3(x + v.x, y + v.y, z + v.z);
    }

    __host__ __device__ inline Vec3 operator-(const Vec3& v) const {
        return Vec3(x - v.x, y - v.y, z - v.z);
    }

    __host__ __device__ inline Vec3 operator*(float t) const {
        return Vec3(x * t, y * t, z * t);
    }

    __host__ __device__ inline Vec3 operator*(const Vec3& v) const {
        return Vec3(x * v.x, y * v.y, z * v.z);
    }

    __host__ __device__ inline Vec3 operator/(float t) const {
        return Vec3(x / t, y / t, z / t);
    }

    __host__ __device__ inline float dot(const Vec3& v) const {
        return x * v.x + y * v.y + z * v.z;
    }

    __host__ __device__ inline Vec3 cross(const Vec3& v) const {
        return Vec3(
            y * v.z - z * v.y,
            z * v.x - x * v.z,
            x * v.y - y * v.x
        );
    }

    __host__ __device__ inline float length() const {
        return sqrtf(x * x + y * y + z * z);
    }

    __host__ __device__ inline float length_squared() const {
        return x * x + y * y + z * z;
    }

    __host__ __device__ inline Vec3 normalize() const {
        float len = length();
        return Vec3(x / len, y / len, z / len);
    }

    __host__ __device__ inline Vec3 reflect(const Vec3& normal) const {
        return *this - normal * (2.0f * dot(normal));
    }

    __host__ __device__ inline Vec3 refract(const Vec3& normal, float eta) const {
        float cos_theta = fminf((-*this).dot(normal), 1.0f);
        Vec3 r_out_perp = (*this + normal * cos_theta) * eta;
        Vec3 r_out_parallel = normal * (-sqrtf(fabsf(1.0f - r_out_perp.length_squared())));
        return r_out_perp + r_out_parallel;
    }
};

__host__ __device__ inline Vec3 operator*(float t, const Vec3& v) {
    return Vec3(t * v.x, t * v.y, t * v.z);
}

#endif // VEC3_CUH

