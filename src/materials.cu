#include "sphere.cuh"
#include "vec3.cuh"

// Material utility functions

__device__ Vec3 get_emission(const Material& mat) {
    return mat.albedo * mat.emission;
}

__device__ bool is_emissive(const Material& mat) {
    return mat.emission > 0.0f;
}

__device__ float fresnel_schlick(float cosine, float ior) {
    float r0 = (1.0f - ior) / (1.0f + ior);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf((1.0f - cosine), 5.0f);
}

// PBR-inspired BRDF evaluation
__device__ Vec3 eval_brdf(const Vec3& wo, const Vec3& wi, const Vec3& normal, const Material& mat) {
    Vec3 h = (wo + wi).normalize();
    float ndoth = fmaxf(normal.dot(h), 0.0f);
    float ndotl = fmaxf(normal.dot(wi), 0.0f);
    float ndotv = fmaxf(normal.dot(wo), 0.0f);
    
    if (ndotl <= 0.0f || ndotv <= 0.0f) {
        return Vec3(0, 0, 0);
    }
    
    // Simple GGX-like distribution
    float alpha = mat.roughness * mat.roughness;
    float alpha2 = alpha * alpha;
    float denom = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    float D = alpha2 / (3.14159265359f * denom * denom);
    
    // Fresnel term
    float F = fresnel_schlick(h.dot(wi), 1.5f);
    
    // Geometry term (simplified)
    float k = alpha / 2.0f;
    float G1 = ndotl / (ndotl * (1.0f - k) + k);
    float G2 = ndotv / (ndotv * (1.0f - k) + k);
    float G = G1 * G2;
    
    // Specular contribution
    Vec3 specular = mat.albedo * (D * F * G / (4.0f * ndotl * ndotv + 1e-6f));
    
    // Diffuse contribution
    Vec3 diffuse = mat.albedo * (1.0f - mat.metallic) * (1.0f - F) / 3.14159265359f;
    
    return (diffuse + specular) * ndotl;
}

