# TensorRT IndexPut 插件验证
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
        trt.init_libnvinfer_plugins(None, "")
        print("Plugin loaded successfully!")
    else:
        raise FileNotFoundError(f"Plugin not found: {PLUGIN_PATH}")


def create_index_put_engine():
    """创建包含 IndexPut 插件的 TensorRT 引擎"""
    logger = trt.Logger(trt.Logger.VERBOSE)
    builder = trt.Builder(logger)
    
    # 网络配置
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    # pos 0: x (FLOAT) [N, C]
    # pos 1: geom_feats (INT32) [N, 4]
    # pos 2: final (FLOAT) [C, Z, X, Y]
    input_tensor_0 = network.add_input("x", trt.DataType.FLOAT, [-1, 64])           # x: [N, C] FLOAT
    input_tensor_1 = network.add_input("geom_feats", trt.DataType.INT32, [-1, 4])   # geom_feats: [N, 4] INT32
    input_tensor_2 = network.add_input("final", trt.DataType.FLOAT, [-1, 64, 1, 200, 200])  # final: [C, Z, X, Y]

    # 获取插件
    plugin_registry = trt.get_plugin_registry()
    plugin_creator = plugin_registry.get_plugin_creator("IndexPut", "1", "")
    if plugin_creator is None:
        print("ERROR: IndexPut plugin not found in registry!")
        print("Available plugins:")
        for plugin in plugin_registry.plugin_namespace_list:
            print(f"  - {plugin}")
        return None
    
    # 创建空的 PluginFieldCollection
    fc = trt.PluginFieldCollection()
    
    # 创建插件
    plugin = plugin_creator.create_plugin("IndexPut", fc)
    
    # 添加插件层 - 注意：输入顺序必须与插件期望一致：x, geom_feats, final
    inverse_layer = network.add_plugin_v2([input_tensor_0, input_tensor_1, input_tensor_2], plugin)
    
    # 输出
    network.mark_output(inverse_layer.get_output(0))
    
    # 构建引擎
    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 25  # 32MB
    
    # 设置优化配置文件 - 修正 input2 的最小/最优/最大形状
    profile = builder.create_optimization_profile()
    # input0: x [N, C], C 固定为 64
    profile.set_shape("x", [1, 64], [10000, 64], [100000, 64])
    # input1: geom_feats [N, 4], N 是动态的
    profile.set_shape("geom_feats", [1, 4], [10000, 4], [100000, 4])
    # input2: final [C, Z, X, Y], 全部固定
    profile.set_shape("final", [1, 64, 1, 200, 200], [1, 64, 1, 200, 200], [1, 64, 1, 200, 200])

    config.add_optimization_profile(profile)
    
    # 构建引擎
    engine = builder.build_engine(network, config)
    if engine is None:
        print("ERROR: Engine build failed!")
        return None
    
    print("Engine built successfully!")
    return engine


def run_trt_inference(engine, x, geom_feats, final) -> np.ndarray:
    """使用 TensorRT 引擎运行推理"""
    context = engine.create_execution_context()
    
    # 转换输入 - 顺序：x (FLOAT), geom_feats (INT32), final (FLOAT)
    x_input_np = x.float().cpu().numpy() if isinstance(x, torch.Tensor) else x.astype(np.float32)
    geom_feats_np = geom_feats.long().cpu().numpy() if isinstance(geom_feats, torch.Tensor) else geom_feats.astype(np.int32)
    # 确保 geom_feats 是 int32（插件期望）
    if geom_feats_np.dtype == np.int64:
        geom_feats_np = geom_feats_np.astype(np.int32)
    final_np = final.float().cpu().numpy() if isinstance(final, torch.Tensor) else final.astype(np.float32)
    
    print("x (input0)", x_input_np.shape, x_input_np.dtype)
    print("geom_feats (input1)", geom_feats_np.shape, geom_feats_np.dtype)
    print("final (input2)", final_np.shape, final_np.dtype)
    
    # 设置输入形状（动态形状需要）
    context.set_input_shape("x", x_input_np.shape)
    context.set_input_shape("geom_feats", geom_feats_np.shape)
    context.set_input_shape("final", final_np.shape)
    
    output_np = np.empty(final.shape, dtype=np.float32)
    
    # 复制输入到 GPU - 顺序：x, geom_feats, final
    d_input_0 = torch.cuda.FloatTensor(x_input_np).cuda()      # x: FLOAT
    d_input_1 = torch.cuda.IntTensor(geom_feats_np).cuda()      # geom_feats: INT32
    d_input_2 = torch.cuda.FloatTensor(final_np).cuda()         # final: FLOAT

    d_output = torch.cuda.FloatTensor(output_np).cuda()
    
    # 推理
    context.execute_v2([d_input_0.data_ptr(), d_input_1.data_ptr(), d_input_2.data_ptr(), d_output.data_ptr()])
    
    # 同步并返回
    torch.cuda.synchronize()
    return d_output.cpu().numpy()


class IndexPutFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, geom_feats, final):
        final[geom_feats[:, 3], :, geom_feats[:, 2], geom_feats[:, 0], geom_feats[:, 1]] = x
        return final
    
    @staticmethod
    def symbolic(g, x, geom_feats, final):
        # ONNX符号化实现
        # IndexPut 的输出形状与 final 输入相同（in-place 操作）
        output = g.op("xyz.onnx.contrib::IndexPut", x, geom_feats, final)
        # 明确设置输出类型与 final 相同
        output.setType(final.type())
        return output
def torch_index_put(x, geom_feats, final) -> torch.Tensor:
    """PyTorch 矩阵求逆（基准）"""
    return  IndexPutFunction.apply(x, geom_feats, final)


def verify_with_npy(data_path: str) -> Tuple[bool, dict]:
    """
    使用 .npy 文件验证插件正确性
    
    Args:
        data_path: .npy 文件路径
        
    Returns:
        (是否通过, 统计信息)
    """
    
    # 加载数据
    x = np.load(data_path + "x.npy")
    geom_feats = np.load(data_path + "geom_feats.npy")
    final = np.load(data_path + "final.npy")
    print(f"形状x         : {x.shape}, dtype: {x.dtype}")
    print(f"形状geom_feats: {geom_feats.shape}, dtype: {geom_feats.dtype}")
    print(f"形状final     : {final.shape}, dtype: {final.dtype}")

    # 转换为 tensor
    x = torch.from_numpy(x).float()
    geom_feats = torch.from_numpy(geom_feats).long()
    final = torch.from_numpy(final).float()
    
    return verify_with_tensor(x, geom_feats, final)


def verify_with_tensor(x, geom_feats, final) -> Tuple[bool, dict]:
    """
    使用 tensor 数据验证插件正确性
    """
    # 加载插件
    load_trt_plugins()
    engine = create_index_put_engine()
    
    if engine is None:
        print("ERROR: Failed to create TensorRT engine!")
        return False, {"total_elements": 0, "max_error": float('inf'), "mean_error": float('inf'), "passed": False}
        
    # PyTorch 结果
    pytorch_results = torch_index_put(x, geom_feats, final)
    
    # TensorRT 结果
    trt_results = run_trt_inference(engine, x, geom_feats, final)
    trt_results = torch.from_numpy(trt_results)
    
    # 计算元素误差
    diff = torch.abs(pytorch_results - trt_results)
    max_error = float(torch.max(diff))
    mean_error = float(torch.mean(diff))
    
    # 统计信息
    stats = {
        "total_elements": int(pytorch_results.numel()),
        "max_error": max_error,
        "mean_error": mean_error,
        "passed": max_error < 1e-5
    }
    
    return stats["passed"], stats


#python3 ./py/test_index_put_plugin.py ./data/

if __name__ == "__main__":
    print("=" * 50)
    print("TensorRT IndexPut Plugin Verification")
    print("=" * 50)
    
    passed, stats = verify_with_npy(sys.argv[1])
    
    print(f"\n Test Results:")
    print(f"   Total Elements: {stats['total_elements']}")
    print(f"   Max Error: {stats['max_error']:.2e}")
    print(f"   Mean Error: {stats['mean_error']:.2e}")
    print(f"\n{'PASSED' if passed else 'FAILED'}")
    print("=" * 50)
