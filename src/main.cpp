#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "cpu_filters.hpp"
#include "image_io.hpp"
#include "opencl_utils.hpp"

namespace {

using Clock = std::chrono::high_resolution_clock;

double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const double s = std::accumulate(v.begin(), v.end(), 0.0);
    return s / static_cast<double>(v.size());
}

double stddev_sample(const std::vector<double>& v) {
    // Sample standard deviation (N-1) for reporting measurement variability.
    if (v.size() < 2) return 0.0;
    const double m = mean(v);
    double acc = 0.0;
    for (double x : v) {
        const double d = x - m;
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(v.size() - 1));
}

struct Stats {
    double mu{0.0};
    double sigma{0.0};
};

Stats summarize(const std::vector<double>& v) {
    return Stats{mean(v), stddev_sample(v)};
}

double cpu_time_blur_ms(const Image& img) {
    const auto s = Clock::now();
    (void)cpu_box_blur(img);
    const auto e = Clock::now();
    return std::chrono::duration<double, std::milli>(e - s).count();
}

double cpu_time_sobel_ms(const Image& img) {
    const auto s = Clock::now();
    (void)cpu_sobel(img);
    const auto e = Clock::now();
    return std::chrono::duration<double, std::milli>(e - s).count();
}

}  // namespace

int main() {
    // Quick sanity run on a single image
    Image img = load_grayscale_png("../images/input.png");

    // CPU outputs
    Image cpuBlur = cpu_box_blur(img);
    save_grayscale_png("../results/cpu_blur.png", cpuBlur);
    Image cpuSobel = cpu_sobel(img);
    save_grayscale_png("../results/cpu_sobel.png", cpuSobel);

    // GPU outputs + detailed timings
    Image gpuBlurOut;
    GpuTimings blurT = gpu_box_blur_detailed(img, &gpuBlurOut);
    save_grayscale_png("../results/gpu_blur.png", gpuBlurOut);

    Image gpuSobelOut;
    GpuTimings sobelT = gpu_sobel_detailed(img, &gpuSobelOut);
    save_grayscale_png("../results/gpu_sobel.png", gpuSobelOut);

    std::cout << "=== SINGLE RUN (for verification) ===\n";
    std::cout << "BLUR GPU: init=" << blurT.initMs << " ms, mem=" << blurT.memMs
              << " ms, kernel=" << blurT.kernelMs << " ms, total=" << blurT.totalMs << " ms\n";
    std::cout << "SOBEL GPU: init=" << sobelT.initMs << " ms, mem=" << sobelT.memMs
              << " ms, kernel=" << sobelT.kernelMs << " ms, total=" << sobelT.totalMs << " ms\n\n";

    // Experiment configuration
    const int REPEATS = 30;      // measurement repeats
    const int WARMUP_RUNS = 1;   // discarded runs to reduce one-time effects

    std::vector<std::string> testImages = {
        "../images/input_16.png",   "../images/input_32.png",   "../images/input_64.png",
        "../images/input_128.png",  "../images/input_256.png",  "../images/input_512.png",
        "../images/input_1024.png", "../images/input_2048.png", "../images/input_4096.png"};

    // CSV for plotting/analysis
    std::ofstream csv("../results/timings.csv");
    csv << "algorithm,width,height,N,"
           "cpu_mean_ms,cpu_std_ms,"
           "gpu_init_mean_ms,gpu_init_std_ms,"
           "gpu_mem_mean_ms,gpu_mem_std_ms,"
           "gpu_kernel_mean_ms,gpu_kernel_std_ms,"
           "gpu_total_mean_ms,gpu_total_std_ms,"
           "gpu_other_mean_ms,gpu_other_std_ms\n";

    for (const auto& path : testImages) {
        Image testImg = load_grayscale_png(path);
        const std::size_t N = static_cast<std::size_t>(testImg.width) * static_cast<std::size_t>(testImg.height);

        // BLUR
        for (int i = 0; i < WARMUP_RUNS; ++i) {
            (void)cpu_box_blur(testImg);
            (void)gpu_box_blur_detailed(testImg, nullptr);
        }

        std::vector<double> cpuTimes, gpuInit, gpuMem, gpuKernel, gpuTotal, gpuOther;
        cpuTimes.reserve(REPEATS);
        gpuInit.reserve(REPEATS);
        gpuMem.reserve(REPEATS);
        gpuKernel.reserve(REPEATS);
        gpuTotal.reserve(REPEATS);
        gpuOther.reserve(REPEATS);

        for (int r = 0; r < REPEATS; ++r) {
            cpuTimes.push_back(cpu_time_blur_ms(testImg));
            GpuTimings t = gpu_box_blur_detailed(testImg, nullptr);
            gpuInit.push_back(t.initMs);
            gpuMem.push_back(t.memMs);
            gpuKernel.push_back(t.kernelMs);
            gpuTotal.push_back(t.totalMs);
            gpuOther.push_back(t.otherMs);
        }

        const Stats cpuS = summarize(cpuTimes);
        const Stats initS = summarize(gpuInit);
        const Stats memS = summarize(gpuMem);
        const Stats kerS = summarize(gpuKernel);
        const Stats totS = summarize(gpuTotal);
        const Stats othS = summarize(gpuOther);

        csv << "blur," << testImg.width << ',' << testImg.height << ',' << N << ','
            << cpuS.mu << ',' << cpuS.sigma << ','
            << initS.mu << ',' << initS.sigma << ','
            << memS.mu << ',' << memS.sigma << ','
            << kerS.mu << ',' << kerS.sigma << ','
            << totS.mu << ',' << totS.sigma << ','
            << othS.mu << ',' << othS.sigma << '\n';

        // SOBEL
        for (int i = 0; i < WARMUP_RUNS; ++i) {
            (void)cpu_sobel(testImg);
            (void)gpu_sobel_detailed(testImg, nullptr);
        }

        cpuTimes.clear();
        gpuInit.clear();
        gpuMem.clear();
        gpuKernel.clear();
        gpuTotal.clear();
        gpuOther.clear();

        for (int r = 0; r < REPEATS; ++r) {
            cpuTimes.push_back(cpu_time_sobel_ms(testImg));
            GpuTimings t = gpu_sobel_detailed(testImg, nullptr);
            gpuInit.push_back(t.initMs);
            gpuMem.push_back(t.memMs);
            gpuKernel.push_back(t.kernelMs);
            gpuTotal.push_back(t.totalMs);
            gpuOther.push_back(t.otherMs);
        }

        const Stats cpuS2 = summarize(cpuTimes);
        const Stats initS2 = summarize(gpuInit);
        const Stats memS2 = summarize(gpuMem);
        const Stats kerS2 = summarize(gpuKernel);
        const Stats totS2 = summarize(gpuTotal);
        const Stats othS2 = summarize(gpuOther);

        csv << "sobel," << testImg.width << ',' << testImg.height << ',' << N << ','
            << cpuS2.mu << ',' << cpuS2.sigma << ','
            << initS2.mu << ',' << initS2.sigma << ','
            << memS2.mu << ',' << memS2.sigma << ','
            << kerS2.mu << ',' << kerS2.sigma << ','
            << totS2.mu << ',' << totS2.sigma << ','
            << othS2.mu << ',' << othS2.sigma << '\n';

        std::cout << "[CSV] " << testImg.width << "x" << testImg.height << " OK\n";
    }

    csv.close();
    std::cout << "\nCSV saved in results/timings.csv\n";
    return 0;
}