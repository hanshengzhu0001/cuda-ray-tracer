#ifndef SPHERE_CUH
#define SPHERE_CUH

#include "vec3.cuh"
#include "ray.cuh"

struct Material {
    Vec3 albedo;
    float roughness;
    float metallic;
    float emission;
    int type; // 0: diffuse, 1: metal, 2: glass, 3: emissive
};

struct HitRecord {
    Vec3 point;
    Vec3 normal;
    float t;
    bool front_face;
    Material material;

    __device__ inline void set_face_normal(const Ray& r, const Vec3& outward_normal) {
        front_face = r.direction.dot(outward_normal) < 0;
        normal = front_face ? outward_normal : outward_normal * -1.0f;
    }
};

class Sphere {
public:
    Vec3 center;
    float radius;
    Material material;

    __host__ __device__ Sphere() {}
    __host__ __device__ Sphere(const Vec3& center, float radius, const Material& mat)
        : center(center), radius(radius), material(mat) {}

    __device__ bool hit(const Ray& r, float t_min, float t_max, HitRecord& rec) const {
        Vec3 oc = r.origin - center;
        float a = r.direction.length_squared();
        float half_b = oc.dot(r.direction);
        float c = oc.length_squared() - radius * radius;
        float discriminant = half_b * half_b - a * c;

        if (discriminant < 0) return false;

        float sqrtd = sqrtf(discriminant);
        float root = (-half_b - sqrtd) / a;

        if (root < t_min || t_max < root) {
            root = (-half_b + sqrtd) / a;
            if (root < t_min || t_max < root)
                return false;
        }

        rec.t = root;
        rec.point = r.at(rec.t);
        Vec3 outward_normal = (rec.point - center) / radius;
        rec.set_face_normal(r, outward_normal);
        rec.material = material;

        return true;
    }
};

#endif // SPHERE_CUH

