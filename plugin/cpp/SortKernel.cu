#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/sequence.h>
#include <thrust/execution_policy.h>

/*
 * argsort 核心逻辑:
 *   输入  ranks   [N]  int32
 *   输出  indices [N]  int32
 *
 * 等价于 indices = ranks.argsort()
 *
 * 做法:
 *   indices = [0, 1, 2, ..., N-1]
 *   以 ranks 为 key, indices 为 value, 做 sort_by_key
 *   排序后 indices 就是 argsort 结果
 *
 * workspace 布局:
 *   [ranks_copy: N*4B] [indices_tmp: N*4B] [sorted_keys: N*4B] [cub_temp: ?]
 */

// 查询 cub 需要多少临时空间
size_t getCubTempBytes(int N) {
    size_t temp = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, temp,
        (int32_t*)nullptr, (int32_t*)nullptr,  // keys
        (int32_t*)nullptr, (int32_t*)nullptr,  // values
        N, 0, 32);
    return temp;
}

// 总 workspace = 3个 int32 数组 + cub 临时空间
size_t getArgSortWorkspaceSize(int N) {
    return 3 * N * sizeof(int32_t) + getCubTempBytes(N);
}

// 执行 argsort
int launchArgSort(const int32_t* d_ranks,
                  int32_t*       d_indices,
                  void*          d_workspace,
                  int            N,
                  cudaStream_t   stream)
{
    // 切分 workspace
    int32_t* keys_in    = (int32_t*)d_workspace;
    int32_t* vals_in    = keys_in + N;
    int32_t* keys_out   = vals_in + N;
    void*    cub_temp   = (void*)(keys_out + N);
    size_t   cub_bytes  = getCubTempBytes(N);

    // 1) 拷贝 ranks（sort 会修改 keys）
    cudaMemcpyAsync(keys_in, d_ranks, N * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream);

    // 2) 生成 [0, 1, 2, ..., N-1]
    thrust::sequence(thrust::cuda::par.on(stream),
                     vals_in, vals_in + N, (int32_t)0);

    // 3) radix sort: key=ranks, value=indices
    //    排序后 d_indices 里存的就是 argsort 结果
    cub::DeviceRadixSort::SortPairs(
        cub_temp, cub_bytes,
        keys_in,  keys_out,    // keys in → out (sorted ranks, 不需要)
        vals_in,  d_indices,   // vals in → out (argsort 结果)
        N, 0, 32, stream);

    return 0;
}
