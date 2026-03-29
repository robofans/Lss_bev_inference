#include <cuda_runtime.h>
#include <stdio.h>

// ============================================================
//   x          = inputs[0]  FLOAT  [N, C]
//   geom_feats = inputs[1]  INT32  [N, 4]  → (xi, yi, zi, bi)
//   final      = inputs[2]  FLOAT  [B,C,Z,X,Y]
//   output     = outputs[0] FLOAT  [B,C,Z,X,Y]
// ============================================================

__global__ void indexPutKernel(
    const float*   x,
    const int32_t* geom_feats,
    const float*   final_in,
    float*         output,
    int32_t N, int32_t C,
    int32_t B, int32_t Z,
    int32_t X, int32_t Y)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = B * C * Z * X * Y;
    for (int i = idx; i < totalSize; i += blockDim.x * gridDim.x) {
        output[i] = final_in[i];
    }
}

__global__ void indexPutScatterKernel(
    const float*    x,
    const int32_t*  geom_feats,
    float*          output,
    int32_t N, int32_t C,
    int32_t B, int32_t Z,
    int32_t X, int32_t Y)
{
    // 总索引
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // 读取体素坐标: geom_feats[idx] = (xi, yi, zi, bi)
    int32_t xi = geom_feats[idx * 4 + 0];
    int32_t yi = geom_feats[idx * 4 + 1];
    int32_t zi = geom_feats[idx * 4 + 2];
    int32_t bi = geom_feats[idx * 4 + 3];

    // 边界检查
    if (xi < 0 || xi >= X ||
        yi < 0 || yi >= Y ||
        zi < 0 || zi >= Z ||
        bi < 0 || bi >= B) {
        return;
    }

    // 写入所有通道: output[bi, c, zi, xi, yi] = x[idx, c]
    for (int32_t c = 0; c < C; ++c) {
        int32_t out_idx = bi * (C * Z * X * Y)
                        + c  * (Z * X * Y)
                        + zi * (X * Y)
                        + xi * Y
                        + yi;

        int32_t x_idx = idx * C + c;

        // 直接赋值
        output[out_idx] = x[x_idx];
    }
}

// ── 主入口函数 ───────────────────────────────────────────────
extern "C" void indexPutCUDA(
    const float*    x,
    const int32_t*  geom_feats,
    const float*    final_in,
    float*          output,
    int32_t N, int32_t C,
    int32_t B, int32_t Z,
    int32_t X, int32_t Y,
    cudaStream_t    stream)
{
    int totalSize = B * C * Z * X * Y;
    int threadsPerBlock = 256;// 每个block设置256个线程

    // ── Step1: 复制 final_in → output ───────────────────────
    cudaMemcpyAsync(
        output,
        final_in,
        sizeof(float) * totalSize,
        cudaMemcpyDeviceToDevice,
        stream
    );

    // ── Step2: Scatter x → output ────
    if (N <= 0) return;

    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    indexPutScatterKernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
        x, geom_feats, output,
        N, C, B, Z, X, Y
    );

    // 错误检查
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("[indexPutCUDA] CUDA Error: %s\n", cudaGetErrorString(err));
    }
}
