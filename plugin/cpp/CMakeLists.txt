cmake_minimum_required(VERSION 3.10)
project(LiftSplatShootTRTPlugins CUDA CXX)

# 设置C++标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)

# 查找CUDA
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

# 设置TensorRT路径（根据实际安装路径修改）
set(TENSORRT_ROOT "/usr/local/TensorRT" CACHE PATH "TensorRT installation directory")
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT}
    PATH_SUFFIXES include)
find_library(TENSORRT_LIBRARY nvinfer
    HINTS ${TENSORRT_ROOT}
    PATH_SUFFIXES lib lib64)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "TensorRT not found! Please set TENSORRT_ROOT")
endif()

include_directories(${TENSORRT_INCLUDE_DIR})
message(STATUS "TensorRT Include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT Library: ${TENSORRT_LIBRARY}")

# 设置CUDA架构
set(CMAKE_CUDA_ARCHITECTURES 60 61 70 75 80 86)

# 源文件
set(PLUGIN_SOURCES
    MatrixInversePlugin.cpp
    IndexPutPlugin.cpp
    PluginRegistry.cpp
    SortPlugin.cpp
    QuickCumsumPlugin.cpp
)

set(CUDA_SOURCES
    MatrixInverseKernel.cu
    IndexPutKernel.cu
    SortKernel.cu
    QuickCumsumKernel.cu
)

# 创建共享库
add_library(lss_trt_plugins SHARED
    ${PLUGIN_SOURCES}
    ${CUDA_SOURCES}
)

# 链接库
target_link_libraries(lss_trt_plugins
    ${TENSORRT_LIBRARY}
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
)

# 设置输出目录
set_target_properties(lss_trt_plugins PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# 安装规则
install(TARGETS lss_trt_plugins
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES
    MatrixInversePlugin.h
    IndexPutPlugin.h
    PluginRegistry.h
    SortPlugin.h
    QuickCumsumPlugin.h
    DESTINATION include
)

# 打印构建信息
message(STATUS "")
message(STATUS "==================================================")
message(STATUS "Lift-Splat-Shoot TensorRT Plugins Configuration")
message(STATUS "==================================================")
message(STATUS "CUDA Version: ${CUDA_VERSION}")
message(STATUS "CUDA Include: ${CUDA_INCLUDE_DIRS}")
message(STATUS "CUDA Libraries: ${CUDA_LIBRARIES}")
message(STATUS "TensorRT Include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT Library: ${TENSORRT_LIBRARY}")
message(STATUS "==================================================")
message(STATUS "")