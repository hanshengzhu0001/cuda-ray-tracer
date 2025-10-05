#include "image_writer.h"
#include <fstream>
#include <iostream>

bool ImageWriter::write_ppm(const std::string& filename, 
                            const std::vector<float>& pixels,
                            int width, int height) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return false;
    }

    file << "P3\n" << width << " " << height << "\n255\n";

    for (int j = height - 1; j >= 0; j--) {
        for (int i = 0; i < width; i++) {
            int idx = (j * width + i) * 3;
            int r = static_cast<int>(255.999f * pixels[idx + 0]);
            int g = static_cast<int>(255.999f * pixels[idx + 1]);
            int b = static_cast<int>(255.999f * pixels[idx + 2]);
            
            file << r << " " << g << " " << b << "\n";
        }
    }

    file.close();
    std::cout << "Image saved to " << filename << std::endl;
    return true;
}

bool ImageWriter::write_png(const std::string& filename,
                            const std::vector<float>& pixels,
                            int width, int height) {
    // Note: For simplicity, we'll use PPM format
    // To use PNG, you would need to link against libpng or stb_image_write
    std::string ppm_filename = filename;
    size_t pos = ppm_filename.find(".png");
    if (pos != std::string::npos) {
        ppm_filename.replace(pos, 4, ".ppm");
    }
    
    std::cout << "PNG export not implemented. Saving as PPM instead." << std::endl;
    return write_ppm(ppm_filename, pixels, width, height);
}

