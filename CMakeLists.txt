cmake_minimum_required(VERSION 3.20)
project(lattice_gibbs CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_COMPILER nvc++)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mp=gpu -gpu=cc120 -Minfo=accel")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")

# Original CLI
add_executable(gibbs_cli
    src/gibbs_cli.cpp
    src/gibbs_baseline.cpp
    src/gibbs_omp_cpu.cpp
    src/gibbs_omp_gpu.cpp
)

# Gibbs-SVP CLI: runs sampler in a loop until a short vector is found
add_executable(gibbs_svp
    src/gibbs_svp.cpp
    src/gibbs_baseline.cpp
    src/gibbs_omp_cpu.cpp
    src/gibbs_omp_gpu.cpp
)
