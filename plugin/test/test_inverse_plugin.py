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
    """加载 TensorRT 插件库"""
    print(f"Loading plugin: {PLUGIN_PATH}")
    if os.path.exists(PLUGIN_PATH):
        # 使用 ctypes 加载库，触发静态初始化函数
        ctypes.CDLL(PLUGIN_PATH)
        trt.init_libnvinfer_plugins(None, "")
        print("Plugin loaded successfully!")
    else:
        raise FileNotFoundError(f"Plugin not found: {PLUGIN_PATH}")


def create_inverse_engine():
    """创建包含 MatrixInverse 插件的 TensorRT 引擎（支持 4D 输入 [batch, N, 3, 3]）"""
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    
    # 网络配置
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # 输入 tensor: 使用动态形状 [-1, -1, 3, 3]
    input_tensor = network.add_input("input", trt.DataType.FLOAT, [-1, -1, 3, 3])
    
    # 获取插件
    plugin_registry = trt.get_plugin_registry()
    plugin_creator = plugin_registry.get_plugin_creator("MatrixInverse", "1", "")
    
    # 创建空的 PluginFieldCollection
    fc = trt.PluginFieldCollection()
    
    # 创建插件
    plugin = plugin_creator.create_plugin("MatrixInverse", fc)
    
    # 添加插件层
    inverse_layer = network.add_plugin_v2([input_tensor], plugin)
    
    # 输出
    network.mark_output(inverse_layer.get_output(0))
    
    # 构建引擎
    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 20  # 1MB
    
    # 设置优化配置文件（支持动态 batch 和 cameras）
    profile = builder.create_optimization_profile()
    profile.set_shape("input", [1, 1, 3, 3], [10, 10, 3, 3], [100, 20, 3, 3])
    config.add_optimization_profile(profile)
    
    engine = builder.build_engine(network, config)
    return engine


def run_trt_inference(engine, input_data: np.ndarray) -> np.ndarray:
    """使用 TensorRT 引擎运行推理"""
    context = engine.create_execution_context()
    
    # 设置输入形状（使用 tensor 名称）
    context.set_input_shape("input", input_data.shape)
    
    # 分配内存
    input_np = input_data.astype(np.float32)
    output_np = np.empty(input_data.shape, dtype=np.float32)
    
    # 复制输入到 GPU
    d_input = torch.cuda.FloatTensor(input_np).cuda()
    d_output = torch.cuda.FloatTensor(output_np).cuda()
    
    # 推理
    context.execute_v2([d_input.data_ptr(), d_output.data_ptr()])
    
    # 同步并返回
    torch.cuda.synchronize()
    return d_output.cpu().numpy()


def torch_inverse(post_rots: torch.Tensor) -> torch.Tensor:
    """PyTorch 矩阵求逆（基准）"""
    return torch.inverse(post_rots)


def verify_with_npy(data_path: str) -> Tuple[bool, dict]:
    """
    使用 .npy 文件验证插件正确性
    
    Args:
        data_path: .npy 文件路径
        
    Returns:
        (是否通过, 统计信息)
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    
    # 加载数据
    data = np.load(data_path)
    print(f"加载数据: {data_path}")
    print(f"形状: {data.shape}, dtype: {data.dtype}")
    
    # 转换为 tensor
    test_matrices = torch.from_numpy(data).float()
    
    return verify_with_tensor(test_matrices)


def verify_with_tensor(test_matrices: torch.Tensor) -> Tuple[bool, dict]:
    """
    使用 tensor 数据验证插件正确性
    
    Args:
        test_matrices: 输入矩阵 tensor
        
    Returns:
        (是否通过, 统计信息)
    """
    # 加载插件
    load_trt_plugins()
    engine = create_inverse_engine()
    
    print(f"测试数据形状: {test_matrices.shape}")
    
    # PyTorch 结果
    pytorch_results = torch_inverse(test_matrices)
    
    # TensorRT 结果
    trt_results = run_trt_inference(engine, test_matrices.numpy())
    trt_results = torch.from_numpy(trt_results)
    
    # 计算误差
    diff = torch.abs(pytorch_results - trt_results)
    max_error = float(torch.max(diff))
    mean_error = float(torch.mean(diff))
    
    # 验证 A @ A⁻¹ = I
    product = torch.bmm(test_matrices.view(-1, 3, 3), pytorch_results.view(-1, 3, 3))
    product = product.view(test_matrices.shape)
    identity = torch.eye(3).unsqueeze(0).expand_as(product)
    inv_error = torch.abs(product - identity)
    inv_max_error = float(torch.max(inv_error))
    
    # 统计
    stats = {
        "num_samples": test_matrices.shape[0],
        "max_error": max_error,
        "mean_error": mean_error,
        "inverse_property_error": inv_max_error,
        "passed": max_error < 1e-5 and inv_max_error < 1e-5
    }
    
    return stats["passed"], stats


# python test_inverse_plugin.py /path/to/post_rots.npy


if __name__ == "__main__":
    print("=" * 50)
    print("TensorRT MatrixInverse Plugin Verification")
    print("=" * 50)
    
    # 解析参数
    passed, stats = verify_with_npy(sys.argv[1])
    
    print(f"\n Test Results:")
    print(f"   Samples: {stats.get('num_samples', stats.get('num_tests', 'N/A'))}")
    print(f"   Max Error (vs PyTorch): {stats['max_error']:.2e}")
    print(f"   Mean Error (vs PyTorch): {stats['mean_error']:.2e}")
    print(f"   A @ A⁻¹ = I Error: {stats['inverse_property_error']:.2e}")
    print(f"\n{'PASSED' if passed else 'FAILED'}")
    print("=" * 50)
