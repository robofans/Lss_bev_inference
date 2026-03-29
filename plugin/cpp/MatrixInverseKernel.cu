#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>

// CUDA kernel for 3x3 matrix inversion using analytical method
__global__ void matrixInverse3x3Kernel(const float* input, float* output, int numMatrices)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numMatrices) return;
    
    // 每个矩阵有9个元素
    const float* mat = input + idx * 9;
    float* inv = output + idx * 9;
    
    // 3x3矩阵布局:
    // [0 1 2]
    // [3 4 5]
    // [6 7 8]
    
    // 计算行列式
    float det = mat[0] * (mat[4] * mat[8] - mat[5] * mat[7])
              - mat[1] * (mat[3] * mat[8] - mat[5] * mat[6])
              + mat[2] * (mat[3] * mat[7] - mat[4] * mat[6]);
    
    // 检查行列式是否为零
    if (fabs(det) < 1e-10f) {
        // 矩阵奇异，使用单位矩阵或原矩阵
        for (int i = 0; i < 9; ++i) {
            inv[i] = (i % 4 == 0) ? 1.0f : 0.0f;  // 单位矩阵
        }
        return;
    }
    
    float invDet = 1.0f / det;
    
    // 计算逆矩阵（伴随矩阵的转置除以行列式）
    inv[0] = (mat[4] * mat[8] - mat[5] * mat[7]) * invDet;
    inv[1] = (mat[2] * mat[7] - mat[1] * mat[8]) * invDet;
    inv[2] = (mat[1] * mat[5] - mat[2] * mat[4]) * invDet;
    
    inv[3] = (mat[5] * mat[6] - mat[3] * mat[8]) * invDet;
    inv[4] = (mat[0] * mat[8] - mat[2] * mat[6]) * invDet;
    inv[5] = (mat[2] * mat[3] - mat[0] * mat[5]) * invDet;
    
    inv[6] = (mat[3] * mat[7] - mat[4] * mat[6]) * invDet;
    inv[7] = (mat[1] * mat[6] - mat[0] * mat[7]) * invDet;
    inv[8] = (mat[0] * mat[4] - mat[1] * mat[3]) * invDet;
}

extern "C" void matrixInverseBatchedCUDA(
    const float* input, float* output, int batchSize, int matrixSize, cudaStream_t stream)
{
    if (matrixSize != 3) {
        printf("Error: Only 3x3 matrices are supported. Got size: %d\n", matrixSize);
        return;
    }
    
    // 配置CUDA执行参数
    int threadsPerBlock = 256;
    int blocksPerGrid = (batchSize + threadsPerBlock - 1) / threadsPerBlock;
    
    // 启动kernel
    matrixInverse3x3Kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
        input, output, batchSize);
    
    // 检查CUDA错误
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in matrixInverseBatchedCUDA: %s\n", cudaGetErrorString(err));
    }
}
