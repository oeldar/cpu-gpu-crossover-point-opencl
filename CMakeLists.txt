cmake_minimum_required(VERSION 3.16)
project(GPUImageProcessing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCL REQUIRED)

add_executable(gpu_image
    src/main.cpp
    src/image_io.cpp
    src/cpu_filters.cpp
    src/opencl_utils.cpp
)

target_link_libraries(gpu_image OpenCL::OpenCL)
