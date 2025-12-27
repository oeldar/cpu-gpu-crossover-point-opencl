__kernel void sobel(
    __global const uchar* input,
    __global uchar* output,
    const int width,
    const int height
) {
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1)
        return;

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

    int sx = 0;
    int sy = 0;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int val = input[(y + ky) * width + (x + kx)];
            sx += val * Gx[ky + 1][kx + 1];
            sy += val * Gy[ky + 1][kx + 1];
        }
    }

    int mag = (int)sqrt((float)(sx * sx + sy * sy));
    if (mag > 255) mag = 255;

    output[y * width + x] = (uchar)mag;
}
