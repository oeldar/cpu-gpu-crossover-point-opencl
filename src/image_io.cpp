#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "image_io.hpp"
#include "../external/stb_image.h"
#include "../external/stb_image_write.h"

#include <stdexcept>

Image load_grayscale_png(const std::string& path) {
    int w, h, channels; 
    unsigned char* img = stbi_load(path.c_str(), &w, &h, &channels, 1);
    if (!img)
        throw std::runtime_error("Failed to load image");

    Image result;
    result.width = w;
    result.height = h;
    result.data.assign(img, img + w * h);

    stbi_image_free(img);
    return result;
}

void save_grayscale_png(const std::string& path, const Image& img) {
    stbi_write_png(
        path.c_str(),
        img.width,
        img.height,
        1,
        img.data.data(),
        img.width
    );
}
