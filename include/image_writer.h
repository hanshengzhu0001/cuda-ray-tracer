#ifndef IMAGE_WRITER_H
#define IMAGE_WRITER_H

#include <string>
#include <vector>

class ImageWriter {
public:
    static bool write_ppm(const std::string& filename, 
                          const std::vector<float>& pixels,
                          int width, int height);
    
    static bool write_png(const std::string& filename,
                          const std::vector<float>& pixels,
                          int width, int height);
};

#endif // IMAGE_WRITER_H

