# GPU Image Processing (OpenCL)

This project demonstrates the use of GPU computing for image processing using the OpenCL programming model. The implemented algorithms include image blurring (box blur) and edge detection (Sobel operator), together with a performance comparison between sequential CPU implementations and parallel GPU implementations.

## Project Structure
```
gpu-image-processing/
├── CMakeLists.txt        # Project CMake configuration
├── images/               # Input test images (PNG)
├── kernels/              # OpenCL kernel files (.cl)
│   ├── blur.cl
│   └── sobel.cl
├── results/              # Generated results (images, CSV files)
├── src/                  # C++ source code
│   ├── main.cpp
│   ├── image_io.cpp
│   ├── image_io.hpp
│   ├── cpu_filters.cpp
│   ├── cpu_filters.hpp
│   ├── opencl_utils.cpp
│   └── opencl_utils.hpp
└── build/                # Build directory
```

## Requirements

(Tested on Ubuntu 24.04 Linux)
To build and run the project, the following software must be installed:
- A C++ compiler (`g++` or `clang++`)
- CMake version 3.16 or newer
- OpenCL support, including:
    - OpenCL runtime and drivers for the graphics device
    - An integrated or discrete GPU with OpenCL support

## Building and Running
1. CNavigate to the `gpu-image-processing/build` directory and run CMake:
```bash
cd gpu-image-processing/build
```

2. Run CMake:
```bash
cmake ..
make -j$(nproc)
```

3. Run the program:
```bash
./gpu_image
```

Execution results (processed images and CSV measurement files) will be saved in the results/ directory..

## Output Results
The program generates:
- output images after blur and Sobel processing (both CPU and GPU versions)
- a CSV file containing execution times for different image resolutions
- execution time information printed in the terminal

## Portability Note
The project is based on the OpenCL standard, which allows it to run on different hardware platforms (Intel, AMD, NVIDIA), provided that appropriate OpenCL support is available. Performance may vary depending on the system configuration and the type of GPU used.