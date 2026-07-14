cmake_minimum_required(VERSION 3.22)

project(mini_kv_candidates LANGUAGES CXX CUDA)

find_package(Torch REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "CUDA SM architectures to compile")

add_library(mini_kv_candidates SHARED
    candidates/vector_add/v0_naive/register.cpp
    candidates/vector_add/v0_naive/vector_add_cuda.cu
    candidates/fused_bias_relu/v0_naive/register.cpp
    candidates/fused_bias_relu/v0_naive/fused_bias_relu_cuda.cu
    candidates/rmsnorm/v0_naive/register.cpp
    candidates/rmsnorm/v0_naive/rmsnorm_cuda.cu
    candidates/rmsnorm/v1_block_reduce/register.cpp
    candidates/rmsnorm/v1_block_reduce/rmsnorm_cuda.cu
)

target_compile_options(mini_kv_candidates PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
)
target_link_libraries(mini_kv_candidates PRIVATE "${TORCH_LIBRARIES}")
target_compile_options(mini_kv_candidates PRIVATE ${TORCH_CXX_FLAGS})

set_target_properties(mini_kv_candidates PROPERTIES
    PREFIX ""
    OUTPUT_NAME "mini_kv_candidates"
    BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
)
