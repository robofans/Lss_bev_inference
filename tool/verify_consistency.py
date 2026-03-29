#!/usr/bin/env python3
"""
验证 TensorRT 引擎与 PyTorch 模型输出一致性
"""

import numpy as np
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import sys
import os
import ctypes

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import compile_model

# ── 插件加载 ────────────────────────────────────────────────
def load_plugins():
    plugin_lib = 'plugin/cpp/build/lib/liblss_trt_plugins.so'
    if not os.path.exists(plugin_lib):
        print(f"✗ 插件库不存在: {plugin_lib}")
        return False
    try:
        ctypes.CDLL(plugin_lib)
        trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), '')
        print("✓ 插件加载成功")
        return True
    except Exception as e:
        print(f"✗ 插件加载失败: {e}")
        return False

# ── 引擎加载 ────────────────────────────────────────────────
def load_engine(engine_path):
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine  = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"引擎加载失败: {engine_path}")
    return engine, engine.create_execution_context()

# ── 内存分配 ────────────────────────────────────────────────
def allocate_buffers(engine, context):
    inputs, outputs = {}, {}
    stream = cuda.Stream()
    for i in range(engine.num_io_tensors):
        name  = engine.get_tensor_name(i)
        mode  = engine.get_tensor_mode(name)
        shape = tuple(context.get_tensor_shape(name))
        dtype = trt.nptype(engine.get_tensor_dtype(name))
        concrete = tuple(max(1, s) for s in shape)
        h_mem = cuda.pagelocked_empty(concrete, dtype=dtype)
        d_mem = cuda.mem_alloc(h_mem.nbytes)
        if mode == trt.TensorIOMode.INPUT:
            inputs[name]  = (h_mem, d_mem)
        else:
            outputs[name] = (h_mem, d_mem)
    return inputs, outputs, stream

# ── TRT 推理 ────────────────────────────────────────────────
def trt_inference(context, inputs, outputs, stream, input_data: dict):
    for name, (h_mem, d_mem) in inputs.items():
        h_mem[:] = input_data[name].reshape(h_mem.shape).astype(h_mem.dtype)
        cuda.memcpy_htod_async(d_mem, h_mem, stream)
        context.set_tensor_address(name, int(d_mem))
    for name, (h_mem, d_mem) in outputs.items():
        context.set_tensor_address(name, int(d_mem))
    context.execute_async_v3(stream_handle=stream.handle)
    for name, (h_mem, d_mem) in outputs.items():
        cuda.memcpy_dtoh_async(h_mem, d_mem, stream)
    stream.synchronize()
    return {name: h_mem.copy() for name, (h_mem, _) in outputs.items()}

# ── PyTorch 推理 ─────────────────────────────────────────────
def pytorch_inference(model, input_data: dict, device):
    model.eval()
    with torch.no_grad():
        output = model(
            torch.from_numpy(input_data['images']).to(device),
            torch.from_numpy(input_data['rots']).to(device),
            torch.from_numpy(input_data['trans']).to(device),
            torch.from_numpy(input_data['intrins']).to(device),
            torch.from_numpy(input_data['post_rots']).to(device),
            torch.from_numpy(input_data['post_trans']).to(device),
        )
    return output.cpu().numpy()

# ── 生成固定随机输入 ─────────────────────────────────────────
def make_shared_inputs(seed=42):
    """生成 TRT 和 PyTorch 共用的相同输入"""
    np.random.seed(seed)
    return {
        'images'     : np.random.randn(1, 5, 3, 128, 352).astype(np.float32),
        'rots'       : np.random.randn(1, 5, 3, 3).astype(np.float32),
        'trans'      : np.random.randn(1, 5, 3).astype(np.float32),
        'intrins'    : np.random.randn(1, 5, 3, 3).astype(np.float32),
        'post_rots'  : np.random.randn(1, 5, 3, 3).astype(np.float32),
        'post_trans' : np.random.randn(1, 5, 3).astype(np.float32),
    }

# ── 主验证函数 ───────────────────────────────────────────────
def verify_consistency(
    engine_path,
    model_path,
    gpuid=0,
    rtol=1e-3,
    atol=1e-3,
):
    print("=" * 60)
    print("TRT vs PyTorch 输出一致性验证")
    print("=" * 60)

    # ── 0. 生成共享输入 ──────────────────────────────────────
    print("\n[0] 生成共享随机输入 (seed=42)...")
    shared_inputs = make_shared_inputs(seed=42)
    for name, arr in shared_inputs.items():
        print(f"  {name}: {arr.shape}")

    # ── 1. PyTorch 推理 ──────────────────────────────────────
    print("\n[1] PyTorch 推理...")
    device = torch.device(f'cuda:{gpuid}' if gpuid >= 0 else 'cpu')

    grid_conf = {
        'xbound': [-50.0, 50.0, 0.5],
        'ybound': [-50.0, 50.0, 0.5],
        'zbound': [-10.0, 10.0, 20.0],
        'dbound': [4.0, 45.0, 1.0],
    }
    data_aug_conf = {
        'final_dim'   : (128, 352),
        'resize_lim'  : (0.193, 0.225),
        'rot_lim'     : (-5.4, 5.4),
        'H': 900, 'W': 1600,
        'rand_flip'   : True,
        'bot_pct_lim' : (0.0, 0.22),
        'cams'        : ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                         'CAM_BACK_LEFT',  'CAM_BACK',  'CAM_BACK_RIGHT'],
        'Ncams'       : 5,
    }

    model = compile_model(grid_conf, data_aug_conf, outC=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    pt_output = pytorch_inference(model, shared_inputs, device)
    print(f"  ✓ PyTorch 输出: shape={pt_output.shape}")
    print(f"    min={pt_output.min():.6f}, max={pt_output.max():.6f}")
    print(f"    mean={pt_output.mean():.6f}, std={pt_output.std():.6f}")

    # ── 2. TRT 推理 ──────────────────────────────────────────
    print("\n[2] TensorRT 推理...")
    load_plugins()
    engine, context = load_engine(engine_path)

    # 设置输入形状
    for name, arr in shared_inputs.items():
        context.set_input_shape(name, arr.shape)

    inp_buf, out_buf, stream = allocate_buffers(engine, context)
    trt_results = trt_inference(context, inp_buf, out_buf, stream, shared_inputs)
    trt_output  = trt_results['bev_features']

    print(f"  ✓ TRT 输出: shape={trt_output.shape}")
    print(f"    min={trt_output.min():.6f}, max={trt_output.max():.6f}")
    print(f"    mean={trt_output.mean():.6f}, std={trt_output.std():.6f}")

    # ── 3. 对比结果 ──────────────────────────────────────────
    print("\n[3] 对比结果...")
    print(f"  容差设置: rtol={rtol}, atol={atol}")

    abs_diff  = np.abs(pt_output - trt_output)
    rel_diff  = abs_diff / (np.abs(pt_output) + 1e-8)

    max_abs   = abs_diff.max()
    mean_abs  = abs_diff.mean()
    max_rel   = rel_diff.max()
    mean_rel  = rel_diff.mean()

    print(f"\n  绝对误差:")
    print(f"    最大值 = {max_abs:.8f}")
    print(f"    均值   = {mean_abs:.8f}")
    print(f"\n  相对误差:")
    print(f"    最大值 = {max_rel:.8f}")
    print(f"    均值   = {mean_rel:.8f}")

    # allclose 判定
    passed = np.allclose(pt_output, trt_output, rtol=rtol, atol=atol)

    # 统计超出容差的元素数
    total      = pt_output.size
    out_of_tol = (~np.isclose(pt_output, trt_output, rtol=rtol, atol=atol)).sum()

    print(f"\n  总元素数:         {total}")
    print(f"  超出容差元素数:   {out_of_tol} ({100*out_of_tol/total:.2f}%)")

    print("\n" + "=" * 60)
    if passed:
        print("✓ 验证通过！TRT 与 PyTorch 输出一致")
    else:
        print("✗ 验证失败！输出差异超出容差")
        print(f"  建议：检查是否开启了 FP16（会引入精度损失）")
        print(f"        或适当放大 atol/rtol 再试")
    print("=" * 60)

    return passed

# ── 入口 ────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine',  default='model/model.trt')
    parser.add_argument('--model',   default='model/model525000.pt')
    parser.add_argument('--gpuid',   type=int,   default=-1)
    parser.add_argument('--rtol',    type=float, default=1e-1)
    parser.add_argument('--atol',    type=float, default=1e-1)
    args = parser.parse_args()

    verify_consistency(
        engine_path = args.engine,
        model_path  = args.model,
        gpuid       = args.gpuid,
        rtol        = args.rtol,
        atol        = args.atol,
    )