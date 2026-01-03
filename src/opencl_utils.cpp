#include "opencl_utils.hpp"

#include <CL/cl.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;

void cl_check(cl_int err, const char* msg) {
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (OpenCL error: " + std::to_string(err) + ")");
    }
}

std::string load_kernel_source(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Failed to open kernel file: " + path);
    }
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

double event_kernel_time_ms(cl_event event) {
    cl_ulong start = 0, end = 0;
    cl_check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr),
             "clGetEventProfilingInfo(START) failed");
    cl_check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr),
             "clGetEventProfilingInfo(END) failed");
    return (end - start) * 1e-6;  // ns -> ms
}

std::string get_build_log(cl_program program, cl_device_id device) {
    size_t logSize = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
    std::string log(logSize, '\0');
    if (logSize > 0) {
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
    }
    return log;
}

struct ClObjects {
    cl_platform_id platform{nullptr};
    cl_device_id device{nullptr};
    cl_context context{nullptr};
    cl_command_queue queue{nullptr};
    cl_program program{nullptr};
    cl_kernel kernel{nullptr};
};

void release_all(ClObjects& o) {
    if (o.kernel) clReleaseKernel(o.kernel);
    if (o.program) clReleaseProgram(o.program);
    if (o.queue) clReleaseCommandQueue(o.queue);
    if (o.context) clReleaseContext(o.context);
    o = {};
}

ClObjects init_opencl_and_build(const std::string& kernelPath, const std::string& kernelName) {
    ClObjects o;
    cl_int err = CL_SUCCESS;

    // Platform
    cl_uint numPlatforms = 0;
    cl_check(clGetPlatformIDs(0, nullptr, &numPlatforms), "clGetPlatformIDs(count) failed");
    if (numPlatforms == 0) {
        throw std::runtime_error("No OpenCL platforms found");
    }
    cl_check(clGetPlatformIDs(1, &o.platform, nullptr), "clGetPlatformIDs failed");

    // Device (prefer GPU; fallback to default)
    err = clGetDeviceIDs(o.platform, CL_DEVICE_TYPE_GPU, 1, &o.device, nullptr);
    if (err != CL_SUCCESS) {
        cl_check(clGetDeviceIDs(o.platform, CL_DEVICE_TYPE_DEFAULT, 1, &o.device, nullptr),
                 "clGetDeviceIDs(default) failed");
    }

    // Context
    o.context = clCreateContext(nullptr, 1, &o.device, nullptr, nullptr, &err);
    cl_check(err, "clCreateContext failed");

    // Queue (profiling enabled for kernel timing)
    o.queue = clCreateCommandQueue(o.context, o.device, CL_QUEUE_PROFILING_ENABLE, &err);
    cl_check(err, "clCreateCommandQueue failed");

    // Program
    std::string source = load_kernel_source(kernelPath);
    const char* src = source.c_str();
    const size_t len = source.size();
    o.program = clCreateProgramWithSource(o.context, 1, &src, &len, &err);
    cl_check(err, "clCreateProgramWithSource failed");

    err = clBuildProgram(o.program, 1, &o.device, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::string log = get_build_log(o.program, o.device);
        release_all(o);
        throw std::runtime_error("clBuildProgram failed. Build log:\n" + log);
    }

    o.kernel = clCreateKernel(o.program, kernelName.c_str(), &err);
    cl_check(err, "clCreateKernel failed");

    return o;
}

GpuTimings run_2d_u8_kernel(const Image& input,
                            const std::string& kernelPath,
                            const std::string& kernelName,
                            Image* outImage) {
    const auto totalStart = Clock::now();
    GpuTimings t;

    // Init (platform/device/context/queue + program build + kernel create)
    const auto initStart = Clock::now();
    ClObjects o = init_opencl_and_build(kernelPath, kernelName);
    const auto initEnd = Clock::now();
    t.initMs = std::chrono::duration<double, std::milli>(initEnd - initStart).count();

    cl_int err = CL_SUCCESS;
    const size_t imageSize = static_cast<size_t>(input.width) * static_cast<size_t>(input.height);

    // Memory (buffers + H2D + D2H)
    const auto memStart = Clock::now();

    cl_mem inputBuf = clCreateBuffer(o.context, CL_MEM_READ_ONLY, imageSize, nullptr, &err);
    cl_check(err, "clCreateBuffer(input) failed");
    cl_mem outputBuf = clCreateBuffer(o.context, CL_MEM_WRITE_ONLY, imageSize, nullptr, &err);
    cl_check(err, "clCreateBuffer(output) failed");

    cl_check(clEnqueueWriteBuffer(o.queue, inputBuf, CL_TRUE, 0, imageSize,
                                  input.data.data(), 0, nullptr, nullptr),
             "clEnqueueWriteBuffer failed");

    // Set args (not counted as kernel time; kept outside kernel profiling)
    cl_check(clSetKernelArg(o.kernel, 0, sizeof(cl_mem), &inputBuf), "clSetKernelArg(0) failed");
    cl_check(clSetKernelArg(o.kernel, 1, sizeof(cl_mem), &outputBuf), "clSetKernelArg(1) failed");
    cl_check(clSetKernelArg(o.kernel, 2, sizeof(int), &input.width), "clSetKernelArg(2) failed");
    cl_check(clSetKernelArg(o.kernel, 3, sizeof(int), &input.height), "clSetKernelArg(3) failed");

    // Kernel
    size_t globalSize[2] = {static_cast<size_t>(input.width), static_cast<size_t>(input.height)};
    cl_event kernelEvent = nullptr;
    cl_check(clEnqueueNDRangeKernel(o.queue, o.kernel, 2, nullptr, globalSize, nullptr,
                                    0, nullptr, &kernelEvent),
             "clEnqueueNDRangeKernel failed");
    cl_check(clFinish(o.queue), "clFinish failed");
    t.kernelMs = event_kernel_time_ms(kernelEvent);

    // Read-back (included into mem time)
    std::vector<unsigned char> tmp;
    unsigned char* dst = nullptr;
    if (outImage) {
        outImage->width = input.width;
        outImage->height = input.height;
        outImage->data.resize(imageSize);
        dst = outImage->data.data();
    } else {
        tmp.resize(imageSize);
        dst = tmp.data();
    }

    cl_check(clEnqueueReadBuffer(o.queue, outputBuf, CL_TRUE, 0, imageSize, dst,
                                 0, nullptr, nullptr),
             "clEnqueueReadBuffer failed");

    const auto memEnd = Clock::now();
    t.memMs = std::chrono::duration<double, std::milli>(memEnd - memStart).count();

    // Cleanup
    if (kernelEvent) clReleaseEvent(kernelEvent);
    clReleaseMemObject(inputBuf);
    clReleaseMemObject(outputBuf);
    release_all(o);

    const auto totalEnd = Clock::now();
    t.totalMs = std::chrono::duration<double, std::milli>(totalEnd - totalStart).count();
    t.otherMs = t.totalMs - (t.initMs + t.memMs + t.kernelMs);
    return t;
}

} // namespace

GpuTimings gpu_box_blur_detailed(const Image& input, Image* outImage) {
    return run_2d_u8_kernel(input, "../kernels/blur.cl", "box_blur", outImage);
}

GpuTimings gpu_sobel_detailed(const Image& input, Image* outImage) {
    return run_2d_u8_kernel(input, "../kernels/sobel.cl", "sobel", outImage);
}

Image gpu_box_blur(const Image& input, double* kernelMs) {
    Image out;
    GpuTimings t = gpu_box_blur_detailed(input, &out);
    if (kernelMs) *kernelMs = t.kernelMs;
    return out;
}

Image gpu_sobel(const Image& input, double* kernelMs) {
    Image out;
    GpuTimings t = gpu_sobel_detailed(input, &out);
    if (kernelMs) *kernelMs = t.kernelMs;
    return out;
}
