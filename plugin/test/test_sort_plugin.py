# TensorRT MatrixInverse 插件验证
import torch
import numpy as np
import tensorrt as trt
import os
import sys
import ctypes
from typing import Tuple, Optional

# 插件路径
PLUGIN_PATH = os.path.join(os.path.dirname(__file__), "..", "cpp", "build", "lib", "liblss_trt_plugins.so")
PLUGIN_PATH = os.path.abspath(PLUGIN_PATH)


def load_trt_plugins():
    """加载 TensorRT 插件库（使用 ctypes 触发静态初始化）"""
    print(f"Loading plugin: {PLUGIN_PATH}")
    if os.path.exists(PLUGIN_PATH):
        # 使用 ctypes 加载库，触发静态初始化函数
        ctypes.CDLL(PLUGIN_PATH)
        # 重新初始化插件注册表
        trt.init_libnvinfer_plugins(None, "")
        print("Plugin loaded successfully!")
    else:
        raise FileNotFoundError(f"Plugin not found: {PLUGIN_PATH}")


def create_sort_engine():
    """创建包含 Sort 插件的 TensorRT 引擎（支持动态形状输入）"""
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    
    # 网络配置
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # 输入 tensor: 使用动态形状 [-1]
    input_tensor = network.add_input("input", trt.DataType.INT32, [-1])
    
    # 获取插件
    plugin_registry = trt.get_plugin_registry()
    plugin_creator = plugin_registry.get_plugin_creator("Sort", "1", "")
    
    if plugin_creator is None:
        raise RuntimeError("Could not find Sort plugin creator")
    
    # 创建空的 PluginFieldCollection
    fc = trt.PluginFieldCollection()
    
    # 创建插件
    plugin = plugin_creator.create_plugin("Sort", fc)
    
    # 添加插件层
    sort_layer = network.add_plugin_v2([input_tensor], plugin)
    
    # 输出
    network.mark_output(sort_layer.get_output(0))
    
    # 构建引擎
    config = builder.create_builder_config()
    
    # 兼容性处理：新旧 API
    if hasattr(config, 'set_memory_pool_limit'):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    else:
        config.max_workspace_size = 1 << 30  # 1GB (旧版 API)
    
    # 设置优化配置文件（支持动态 batch 和 cameras）
    profile = builder.create_optimization_profile()
    profile.set_shape("input", [1], [34452], [344520])
    config.add_optimization_profile(profile)
    
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("Failed to build TensorRT engine")
    return engine


def run_trt_inference(serialized_engine: bytes, input_data: np.ndarray) -> np.ndarray:
    """使用 TensorRT 引擎运行推理"""
    logger = trt.Logger(trt.Logger.ERROR)
    # 从序列化引擎创建 runtime 和 engine
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    context = engine.create_execution_context()
    
    # 设置输入形状（使用 tensor 名称）
    context.set_input_shape("input", input_data.shape)
    
    # 分配内存
    input_np = input_data.astype(np.int32)
    output_np = np.empty(input_data.shape, dtype=np.int32)
    
    # 复制输入到 GPU - 使用推荐的 API
    d_input = torch.tensor(input_np, dtype=torch.int32, device='cuda')
    d_output = torch.tensor(output_np, dtype=torch.int32, device='cuda')
    
    # 推理
    context.execute_v2([d_input.data_ptr(), d_output.data_ptr()])
    
    # 同步并返回
    torch.cuda.synchronize()
    return d_output.cpu().numpy()



class SortFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # PyTorch原生实现
        sorts = input.argsort().int()
        return sorts
    
    @staticmethod
    def symbolic(g, input):
        # ONNX符号化实现 - 使用ONNX的Sort算子
        # 明确指定输出类型和形状与输入相同
        output = g.op("xyz.onnx.contrib::Sort", input)
        # 设置输出形状与输入相同（排序不改变形状）
        output.setType(input.type())
        return output

def torch_sort(post_rots: torch.Tensor) -> torch.Tensor:
    """PyTorch 排序"""
    return SortFunction.apply(post_rots)


def verify_with_npy(data_path: str) -> Tuple[bool, dict]:
    """
    使用 .npy 文件验证插件正确性
    
    Args:
        data_path: .npy 文件路径
    Returns:
        (是否通过, 统计信息)
    """
    
    # 加载数据
    ranks = np.load(data_path + "ranks.npy")
    sorts = np.load(data_path + "sorts.npy")

    print(f"ranks形状: {ranks.shape}, dtype: {ranks.dtype}")
    print(f"sorts形状: {sorts.shape}, dtype: {sorts.dtype}")

    # 转换为 tensor
    ranks = torch.from_numpy(ranks).int()
    sorts = torch.from_numpy(sorts).int()

    return verify_with_tensor(ranks, sorts)


def verify_with_tensor(ranks: torch.Tensor, expected_sorts: torch.Tensor) -> Tuple[bool, dict]:
    """
    使用 tensor 数据验证排序插件正确性
    
    Args:
        ranks: 输入 tensor（排序前）
        expected_sorts: 期望的排序结果（应该是 ranks.argsort() 的结果）
        
    Returns:
        (是否通过, 统计信息)
    """
    # 加载插件
    load_trt_plugins()
    serialized_engine = create_sort_engine()
    trt_results = run_trt_inference(serialized_engine, ranks.numpy())
    trt_results = torch.from_numpy(trt_results)
    
    # PyTorch 结果
    pytorch_results = torch_sort(ranks)
    
    # 计算 TensorRT 与 PyTorch 结果的差异
    diff = torch.abs(pytorch_results.int() - trt_results.int())
    max_error = float(torch.max(diff))
    mean_error = float(torch.mean(diff.float()))
    
    # 验证排序结果是否与期望结果一致
    expected_diff = torch.abs(pytorch_results.int() - expected_sorts.int())
    expected_max_error = float(torch.max(expected_diff))
    
    # 统计
    stats = {
        "num_samples": ranks.shape[0] if hasattr(ranks, 'shape') else len(ranks),
        "max_error_vs_pytorch": max_error,
        "mean_error_vs_pytorch": mean_error,
        "max_error_vs_expected": expected_max_error,
        "passed": max_error == 0 and expected_max_error == 0
    }
    
    return stats["passed"], stats

# python test_inverse_plugin.py ./data/

if __name__ == "__main__":
    print("=" * 50)
    print("TensorRT Sort Plugin Verification")
    print("=" * 50)
    
    # 解析参数
    passed, stats = verify_with_npy(sys.argv[1])
    
    print(f"\n Test Results:")
    print(f"   Samples: {stats.get('num_samples', stats.get('num_tests', 'N/A'))}")
    print(f"   Max Error (vs PyTorch): {stats['max_error_vs_pytorch']:.2e}")
    print(f"   Mean Error (vs PyTorch): {stats['mean_error_vs_pytorch']:.2e}")
    print(f"   Max Error (vs Expected): {stats['max_error_vs_expected']:.2e}")
    print(f"\n{'✅ PASSED' if passed else '❌ FAILED'}")
    print("=" * 50)
