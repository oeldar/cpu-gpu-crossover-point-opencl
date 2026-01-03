#pragma once
#include "image_io.hpp"

// Detailed timing information for a single GPU execution.
// All values are in milliseconds.
struct GpuTimings {
    double initMs{0.0};    // OpenCL platform/device/context/queue + program build + kernel creation
    double memMs{0.0};     // buffer creation + host->device + device->host transfers
    double kernelMs{0.0};  // kernel execution time (OpenCL event profiling)
    double totalMs{0.0};   // end-to-end time (host-side wall clock)
    double otherMs{0.0};   // total - init - mem - kernel (should be small)
};

Image gpu_box_blur(const Image& input, double* kernelMs = nullptr);
Image gpu_sobel(const Image& input, double* kernelMs = nullptr);

// API: measures init/mem/kernel/total each call.
// If outImage is nullptr, output is still read back (into a temporary buffer)
// so that memory transfer costs are included in the timings.
GpuTimings gpu_box_blur_detailed(const Image& input, Image* outImage = nullptr);
GpuTimings gpu_sobel_detailed(const Image& input, Image* outImage = nullptr);
