#pragma once
#include <vector>
#include <string>
#include <cstdint>

struct Image {
    int width;
    int height;
    std::vector<uint8_t> data; // grayscale
};

Image load_grayscale_png(const std::string& path);
void save_grayscale_png(const std::string& path, const Image& img);
