#include "cpu_filters.hpp"
#include <cmath>

Image cpu_box_blur(const Image& input) {
    Image output;
    output.width  = input.width;
    output.height = input.height;
    output.data.resize(input.width * input.height);

    int w = input.width;
    int h = input.height;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {

            int sum = 0;
            int count = 0;

            for (int ky = -2; ky <= 2; ++ky) {
                for (int kx = -2; kx <= 2; ++kx) {
                    int nx = x + kx;
                    int ny = y + ky;

                    if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                        sum += input.data[ny * w + nx];
                        count++;
                    }
                }
            }

            output.data[y * w + x] = static_cast<uint8_t>(sum / count);
        }
    }

    return output;
}

Image cpu_sobel(const Image& input) {
    Image output;
    output.width = input.width;
    output.height = input.height;
    output.data.resize(input.width * input.height);

    int w = input.width;
    int h = input.height;

    int Gx[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    int Gy[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            int sx = 0, sy = 0;

            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    int val = input.data[(y + ky) * w + (x + kx)];
                    sx += val * Gx[ky + 1][kx + 1];
                    sy += val * Gy[ky + 1][kx + 1];
                }
            }

            int mag = static_cast<int>(std::sqrt(sx * sx + sy * sy));
            if (mag > 255) mag = 255;

            output.data[y * w + x] = static_cast<uint8_t>(mag);
        }
    }

    return output;
}
