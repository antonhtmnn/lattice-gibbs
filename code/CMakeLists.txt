cmake_minimum_required(VERSION 3.20)
project(lattice_gibbs_bench CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_COMPILER nvc++)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mp=gpu -gpu=cc120 -Minfo=accel")

set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")

add_executable(gibbs_bench
    src/benchmark_main.cpp
    src/gibbs_baseline.cpp
    src/gibbs_omp_cpu.cpp
    src/gibbs_omp_gpu.cpp
    src/gibbs_omp_gpu_test.cpp
)
