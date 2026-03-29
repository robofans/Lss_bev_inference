#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdio.h>

// ============================================================
// Kernel 1: 按列 cumsum (dim=0)
// 每个 thread 处理一列，串行遍历 N 行
// ============================================================
__global__ void columnCumsumKernel(
    const float* __restrict__ x,      // [N, C]
    float*       __restrict__ out,    // [N, C]
    int32_t N, int32_t C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += x[i * C + c];
        out[i * C + c] = sum;
    }
}

// ============================================================
// Kernel 2: 标记 rank 边界（保留每个 rank 组的最后一个元素）
// PyTorch 逻辑:
//   kept = ones(N, bool)
//   kept[:-1] = (ranks[1:] != ranks[:-1])
// 等价于:
//   kept[i] = (i == N-1) || (ranks[i] != ranks[i+1])
// ============================================================
__global__ void markBoundaryKernel(
    const int32_t* __restrict__ ranks,
    int32_t*       __restrict__ kept,   // 0 or 1
    int32_t N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    kept[idx] = (idx == N - 1 || ranks[idx] != ranks[idx + 1]) ? 1 : 0;
}

// ============================================================
// Kernel 3: compact —— 将 kept 位置的数据搬到输出连续位置
// ============================================================
__global__ void compactKernel(
    const float*   __restrict__ x_cumsum,   // [N, C]
    const int32_t* __restrict__ geom_feats, // [N, 4]
    const int32_t* __restrict__ kept,       // [N] 0/1
    const int32_t* __restrict__ kept_scan,  // [N] exclusive prefix sum
    float*         __restrict__ x_out,      // [M, C]
    int32_t*       __restrict__ geom_out,   // [M, 4]
    int32_t N, int32_t C)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N || kept[idx] == 0) return;

    int out_idx = kept_scan[idx]; // exclusive scan 给出输出位置

    // 写特征
    for (int c = 0; c < C; ++c) {
        x_out[out_idx * C + c] = x_cumsum[idx * C + c];
    }
    // 写体素坐标
    for (int j = 0; j < 4; ++j) {
        geom_out[out_idx * 4 + j] = geom_feats[idx * 4 + j];
    }
}

// ============================================================
// Kernel 4: 对 compact 后的结果做 diff（从后往前避免覆盖）
// out[0] 不变，out[i] = out[i] - out[i-1]  for i >= 1
// ============================================================
__global__ void diffKernel(
    float* __restrict__ x_out,  // [M, C]
    int32_t M, int32_t C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    for (int i = M - 1; i >= 1; --i) {
        x_out[i * C + c] -= x_out[(i - 1) * C + c];
    }
}

// ============================================================
// Workspace 大小计算
// ============================================================
extern "C" size_t getQuickCumsumWorkspaceSize(int32_t N, int32_t C)
{
    if (N <= 0 || C <= 0) return 256; // 最小值

    // CUB ExclusiveSum 所需临时空间
    size_t cub_temp = 0;
    cub::DeviceScan::ExclusiveSum(
        nullptr, cub_temp,
        (int32_t*)nullptr, (int32_t*)nullptr, N);

    size_t total = 0;
    total += (size_t)N * C * sizeof(float);   // x_cumsum
    total += (size_t)N * sizeof(int32_t);     // kept
    total += (size_t)N * sizeof(int32_t);     // kept_scan
    total = ((total + 255) / 256) * 256;      // 对齐到 256 字节
    total += cub_temp;

    return total;
}

// ============================================================
// 主入口函数
//
// 返回值: M（实际输出点数）
// ============================================================
extern "C" int32_t quickCumsumCUDA(
    const float*    x,           // [N, C]
    const int32_t*  geom_feats,  // [N, 4]
    const int32_t*  ranks,       // [N]
    float*          x_out,       // [N, C]  (前 M 行有效)
    int32_t*        geom_out,    // [N, 4]  (前 M 行有效)
    void*           workspace,
    size_t          workspace_size,
    int32_t         N,
    int32_t         C,
    cudaStream_t    stream)
{
    if (N <= 0 || C <= 0) return 0;

    // ── 分配 workspace ──────────────────────────────────────
    size_t offset = 0;

    float* x_cumsum = (float*)((char*)workspace + offset);
    offset += (size_t)N * C * sizeof(float);

    int32_t* kept = (int32_t*)((char*)workspace + offset);
    offset += (size_t)N * sizeof(int32_t);

    int32_t* kept_scan = (int32_t*)((char*)workspace + offset);
    offset += (size_t)N * sizeof(int32_t);

    // 对齐到 256 字节
    offset = ((offset + 255) / 256) * 256;

    void*  cub_temp      = (void*)((char*)workspace + offset);
    size_t cub_temp_size = workspace_size - offset;

    const int TPB = 256;

    // ── Step 1: 按列 cumsum ─────────────────────────────────
    int colBlocks = (C + TPB - 1) / TPB;
    columnCumsumKernel<<<colBlocks, TPB, 0, stream>>>(x, x_cumsum, N, C);

    // ── Step 2: 标记 rank 边界 ──────────────────────────────
    int nBlocks = (N + TPB - 1) / TPB;
    markBoundaryKernel<<<nBlocks, TPB, 0, stream>>>(ranks, kept, N);

    // ── Step 3: Exclusive prefix sum on kept → kept_scan ────
    cub::DeviceScan::ExclusiveSum(
        cub_temp, cub_temp_size,
        kept, kept_scan, N, stream);

    // ── Step 4: 获取 M = kept_scan[N-1] + kept[N-1] ────────
    int32_t h_last_scan = 0, h_last_kept = 0;
    cudaMemcpyAsync(&h_last_scan, kept_scan + N - 1, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&h_last_kept, kept + N - 1, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    int32_t M = h_last_scan + h_last_kept;
    if (M <= 0) return 0;

    // ── Step 5: Compact ─────────────────────────────────────
    compactKernel<<<nBlocks, TPB, 0, stream>>>(
        x_cumsum, geom_feats, kept, kept_scan,
        x_out, geom_out, N, C);

    // ── Step 6: Diff ────────────────────────────────────────
    diffKernel<<<colBlocks, TPB, 0, stream>>>(x_out, M, C);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("[QuickCumsumCUDA] Error: %s\n", cudaGetErrorString(err));
    }

    return M;
}
