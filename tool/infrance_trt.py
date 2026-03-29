#!/usr/bin/env python3
"""
NuScenes 数据集 + TensorRT 推理 Demo
结合真实数据集和 TensorRT 引擎进行推理
"""

import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import sys
import os
import ctypes
import argparse
from PIL import Image
import matplotlib.pyplot as plt
import torch

# 设置随机种子以确保可重复性
torch.manual_seed(42)
np.random.seed(42)

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from nuscenes.nuscenes import NuScenes
from src.data import compile_data

# ═══════════════════════════════════════════════════════════════
# 配置参数
# ═══════════════════════════════════════════════════════════════

def get_default_config():
    """获取默认配置参数"""
    
    # 数据增强配置（禁用所有随机性用于测试）
    data_aug_conf = {
        'resize_lim': (0.209, 0.209),  # 固定为中间值
        'final_dim': (128, 352),
        'rot_lim': (0.0, 0.0),  # 禁用旋转
        'H': 900, 'W': 1600,
        'rand_flip': False,  # 禁用翻转
        'bot_pct_lim': (0.0, 0.0),  # 禁用裁剪
        # ⚠️ 只使用前5个相机，与 TensorRT 模型保持一致
        'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK_LEFT', 'CAM_BACK'],
        'Ncams': 5,
    }
    
    # 网格配置（BEV 空间范围）
    grid_conf = {
        'xbound': [-50.0, 50.0, 0.5],   # x: [-50m, 50m], 每格 0.5m
        'ybound': [-50.0, 50.0, 0.5],   # y: [-50m, 50m], 每格 0.5m
        'zbound': [-10.0, 10.0, 20.0],  # z: [-10m, 10m], 总共 20m
        'dbound': [4.0, 45.0, 1.0],     # 深度: [4m, 45m], 每格 1m
    }
    
    return data_aug_conf, grid_conf

# ═══════════════════════════════════════════════════════════════
# TensorRT 工具函数
# ═══════════════════════════════════════════════════════════════

def load_plugins():
    """加载编译好的 TensorRT 插件"""
    plugin_lib = 'plugin/cpp/build/lib/liblss_trt_plugins.so'
    
    if not os.path.exists(plugin_lib):
        print(f"✗ 插件库不存在: {plugin_lib}")
        return False
    
    try:
        print(f"[Plugin] 加载插件库: {plugin_lib}")
        ctypes.CDLL(plugin_lib)
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, '')
        print("✓ 插件加载成功")
        return True
    except Exception as e:
        print(f"✗ 插件加载失败: {e}")
        return False

def load_engine(engine_path):
    """加载 TensorRT 引擎"""
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"引擎加载失败: {engine_path}")
    context = engine.create_execution_context()
    return engine, context

def allocate_buffers(engine, context):
    """
    分配所有输入输出的 Host / Device 内存
    返回:
        inputs  : {name: (h_mem, d_mem)}
        outputs : {name: (h_mem, d_mem)}
        stream
    """
    inputs = {}
    outputs = {}
    stream = cuda.Stream()
    
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(name)
        shape = tuple(context.get_tensor_shape(name))
        dtype = trt.nptype(engine.get_tensor_dtype(name))
        
        # 如果还有动态维度 -1，替换为 1
        concrete = tuple(max(1, s) for s in shape)
        
        h_mem = cuda.pagelocked_empty(concrete, dtype=dtype)
        d_mem = cuda.mem_alloc(h_mem.nbytes)
        
        if mode == trt.TensorIOMode.INPUT:
            inputs[name] = (h_mem, d_mem)
        else:
            outputs[name] = (h_mem, d_mem)
    
    return inputs, outputs, stream

def do_inference(context, inputs, outputs, stream, input_data: dict):
    """
    执行一次推理
    input_data: {name: np.ndarray}
    """
    # 1. 设置输入张量地址 & 拷贝数据
    for name, (h_mem, d_mem) in inputs.items():
        arr = input_data[name].astype(h_mem.dtype)
        h_mem[:] = arr.reshape(h_mem.shape)
        cuda.memcpy_htod_async(d_mem, h_mem, stream)
        context.set_tensor_address(name, int(d_mem))
    
    # 2. 设置输出张量地址
    for name, (h_mem, d_mem) in outputs.items():
        context.set_tensor_address(name, int(d_mem))
    
    # 3. 执行推理
    context.execute_async_v3(stream_handle=stream.handle)
    
    # 4. 拷贝输出回 Host
    for name, (h_mem, d_mem) in outputs.items():
        cuda.memcpy_dtoh_async(h_mem, d_mem, stream)
    stream.synchronize()
    
    # 5. 整理输出结果
    result = {}
    for name, (h_mem, _) in outputs.items():
        result[name] = h_mem.copy()
    
    return result

# ═══════════════════════════════════════════════════════════════
# 可视化工具
# ═══════════════════════════════════════════════════════════════

def visualize_results(imgs, binimg_gt, binimg_pred, save_path='demo_result.png'):
    """
    可视化推理结果
    Args:
        imgs: 输入图像 [B, N, 3, H, W]
        binimg_gt: Ground truth BEV [B, 1, X, Y]
        binimg_pred: 预测的 BEV [B, 1, X, Y]
        save_path: 保存路径
    """
    fig = plt.figure(figsize=(20, 10))
    
    # 显示输入图像（前3个相机）
    for i in range(min(3, imgs.shape[1])):
        ax = plt.subplot(2, 4, i + 1)
        img = imgs[0, i].transpose(1, 2, 0)  # [C, H, W] -> [H, W, C]
        # 反归一化
        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(f'Camera {i+1}')
        ax.axis('off')
    
    # 显示 Ground Truth BEV
    ax = plt.subplot(2, 4, 5)
    ax.imshow(binimg_gt[0, 0], cmap='gray', vmin=0, vmax=1)
    ax.set_title('Ground Truth BEV')
    ax.axis('off')
    
    # 显示预测的 BEV
    ax = plt.subplot(2, 4, 6)
    ax.imshow(binimg_pred[0, 0], cmap='gray', vmin=0, vmax=1)
    ax.set_title('Predicted BEV')
    ax.axis('off')
    
    # 显示差异
    ax = plt.subplot(2, 4, 7)
    diff = np.abs(binimg_gt[0, 0] - binimg_pred[0, 0])
    ax.imshow(diff, cmap='hot', vmin=0, vmax=1)
    ax.set_title('Absolute Difference')
    ax.axis('off')
    
    # 显示叠加图
    ax = plt.subplot(2, 4, 8)
    overlay = np.zeros((*binimg_gt[0, 0].shape, 3))
    overlay[..., 0] = binimg_gt[0, 0]      # GT -> 红色
    overlay[..., 1] = binimg_pred[0, 0]    # Pred -> 绿色
    ax.imshow(overlay)
    ax.set_title('Overlay (GT=Red, Pred=Green)')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 可视化结果已保存到: {save_path}")
    plt.close()

# ═══════════════════════════════════════════════════════════════
# 主函数
# ═══════════════════════════════════════════════════════════════

def main(args):
    print("=" * 80)
    print("NuScenes + TensorRT 推理 Demo")
    print("=" * 80)
    
    # 1. 加载配置
    print("\n[1] 加载配置参数...")
    data_aug_conf, grid_conf = get_default_config()
    print(f"  数据增强配置: {data_aug_conf['final_dim']}")
    print(f"  BEV 网格范围: x={grid_conf['xbound']}, y={grid_conf['ybound']}")
    
    # 2. 加载 TensorRT 插件
    print("\n[2] 加载 TensorRT 插件...")
    if not load_plugins():
        print("✗ 插件加载失败，退出")
        return False
    
    # 3. 加载 TensorRT 引擎
    print(f"\n[3] 加载 TensorRT 引擎: {args.engine}")
    if not os.path.exists(args.engine):
        print(f"✗ 引擎文件不存在: {args.engine}")
        return False
    
    engine, context = load_engine(args.engine)
    print(f"✓ 引擎加载成功, IO 张量数: {engine.num_io_tensors}")
    
    # 打印张量信息
    print("\n  张量信息:")
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(name)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = engine.get_tensor_dtype(name)
        tag = "输入" if mode == trt.TensorIOMode.INPUT else "输出"
        print(f"    [{tag}] {name}: shape={shape}, dtype={dtype}")
    
    # 4. 加载 NuScenes 数据集
    print(f"\n[4] 加载 NuScenes 数据集...")
    print(f"  版本: {args.version}")
    print(f"  数据根目录: {args.dataroot}")
    
    try:
        nusc = NuScenes(
            version=f'v1.0-{args.version}',
            dataroot=os.path.join(args.dataroot, args.version),
            verbose=True
        )
        print(f"✓ NuScenes 加载成功")
        print(f"  场景数: {len(nusc.scene)}")
        print(f"  样本数: {len(nusc.sample)}")
    except Exception as e:
        print(f"✗ NuScenes 加载失败: {e}")
        return False
    
    # 5. 创建数据加载器
    print("\n[5] 创建数据加载器...")
    try:
        trainloader, valloader = compile_data(
            version=args.version,
            dataroot=args.dataroot,
            data_aug_conf=data_aug_conf,
            grid_conf=grid_conf,
            bsz=1,
            nworkers=0,
            parser_name='segmentationdata'
        )
        print(f"✓ 数据加载器创建成功")
        print(f"  训练样本数: {len(trainloader.dataset)}")
        print(f"  验证样本数: {len(valloader.dataset)}")
    except Exception as e:
        print(f"✗ 数据加载器创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 6. 获取一个样本
    print(f"\n[6] 获取样本数据 (索引: {args.sample_idx})...")
    dataloader = valloader if args.use_val else trainloader
    
    try:
        # 获取指定索引的样本
        sample_idx = args.sample_idx % len(dataloader.dataset)
        imgs, rots, trans, intrins, post_rots, post_trans, binimg = \
            dataloader.dataset[sample_idx]
        
        print(f"✓ 样本数据加载成功（添加 batch 维度前）")
        print(f"  images: {imgs.shape}, dtype: {imgs.dtype}")
        print(f"  rots: {rots.shape}, dtype: {rots.dtype}")
        print(f"  trans: {trans.shape}, dtype: {trans.dtype}")
        print(f"  intrins: {intrins.shape}, dtype: {intrins.dtype}")
        print(f"  post_rots: {post_rots.shape}, dtype: {post_rots.dtype}")
        print(f"  post_trans: {post_trans.shape}, dtype: {post_trans.dtype}")
        
        # 检查相机数量
        num_cams = imgs.shape[0]
        print(f"\n⚠️ 检测到 {num_cams} 个相机的数据")
        
        if num_cams != 5:
            print(f"✗ 错误: TensorRT 引擎期望 5 个相机，但数据集返回了 {num_cams} 个相机")
            print(f"   这会导致形状不匹配错误")
            print(f"\n可能的原因:")
            print(f"  1. 数据集配置中 'Ncams' 与 'cams' 列表长度不一致")
            print(f"  2. 验证模式下会返回所有相机（训练模式才会随机选择）")
            print(f"\n解决方案:")
            print(f"  - 确保 data_aug_conf['cams'] 只包含 5 个相机")
            print(f"  - 或者重新导出 TensorRT 引擎以匹配 {num_cams} 个相机")
            return False
        
        # 添加 batch 维度
        imgs = imgs.unsqueeze(0).numpy()
        rots = rots.unsqueeze(0).numpy()
        trans = trans.unsqueeze(0).numpy()
        intrins = intrins.unsqueeze(0).numpy()
        post_rots = post_rots.unsqueeze(0).numpy()
        post_trans = post_trans.unsqueeze(0).numpy()
        binimg = binimg.unsqueeze(0).numpy()
        
        print(f"\n✓ 添加 batch 维度后:")
        print(f"  images: {imgs.shape}, dtype: {imgs.dtype}")
        print(f"  rots: {rots.shape}, dtype: {rots.dtype}")
        print(f"  trans: {trans.shape}, dtype: {trans.dtype}")
        print(f"  intrins: {intrins.shape}, dtype: {intrins.dtype}")
        print(f"  post_rots: {post_rots.shape}, dtype: {post_rots.dtype}")
        print(f"  post_trans: {post_trans.shape}, dtype: {post_trans.dtype}")
        print(f"  binimg (GT): {binimg.shape}, dtype: {binimg.dtype}")
        
    except Exception as e:
        print(f"✗ 样本数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. 准备输入数据
    print("\n[7] 准备 TensorRT 输入数据...")
    input_data = {
        'images': imgs.astype(np.float32),
        'rots': rots.astype(np.float32),
        'trans': trans.astype(np.float32),
        'intrins': intrins.astype(np.float32),
        'post_rots': post_rots.astype(np.float32),
        'post_trans': post_trans.astype(np.float32),
    }
    
    # 设置动态输入形状
    for name, arr in input_data.items():
        context.set_input_shape(name, arr.shape)
        print(f"  {name}: {arr.shape}")
    
    # 8. 分配内存
    print("\n[8] 分配 GPU 内存...")
    inputs, outputs, stream = allocate_buffers(engine, context)
    print(f"  输入张量: {list(inputs.keys())}")
    print(f"  输出张量: {list(outputs.keys())}")
    
    # 9. 执行推理
    print("\n[9] 执行 TensorRT 推理...")
    try:
        # 预热
        warmup_iters = 5
        for _ in range(warmup_iters):
            _ = do_inference(context, inputs, outputs, stream, input_data)
        print(f"  ✓ 预热 {warmup_iters} 次完成")

        # 正式计时
        import time
        repeat = 50
        start = time.time()
        for _ in range(repeat):
            results = do_inference(context, inputs, outputs, stream, input_data)
        end = time.time()
        avg_time = (end - start) / repeat * 1000  # ms
        print(f"  ✓ 正式推理 {repeat} 次, 平均每次耗时: {avg_time:.2f} ms")

        # 打印输出统计
        print("\n  输出统计:")
        for name, arr in results.items():
            has_nan = np.isnan(arr).any()
            has_inf = np.isinf(arr).any()
            status = "✓" if not has_nan and not has_inf else "✗"
            print(f"  {status} {name}:")
            print(f"      shape = {arr.shape}")
            print(f"      dtype = {arr.dtype}")
            print(f"      min   = {arr.min():.6f}")
            print(f"      max   = {arr.max():.6f}")
            print(f"      mean  = {arr.mean():.6f}")
            if has_nan:
                print(f"      ✗ 包含 NaN!")
            if has_inf:
                print(f"      ✗ 包含 Inf!")
        
    except Exception as e:
        print(f"✗ 推理失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 10. 可视化结果
    if args.visualize:
        print("\n[10] 可视化结果...")
        try:
            # 获取预测的 BEV（假设输出名为 'output' 或第一个输出）
            output_name = list(results.keys())[0]
            binimg_pred = results[output_name]
            
            # 确保形状正确 [B, 1, X, Y]
            if len(binimg_pred.shape) == 3:
                binimg_pred = binimg_pred[:, np.newaxis, :, :]
            
            # 应用 sigmoid 获得概率
            binimg_pred = 1 / (1 + np.exp(-binimg_pred))
            
            visualize_results(imgs, binimg, binimg_pred, save_path=args.output)
            
        except Exception as e:
            print(f"⚠ 可视化失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("Demo 运行完成!")
    print("=" * 80)
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='NuScenes + TensorRT 推理 Demo')
    
    # 数据集参数
    parser.add_argument('--dataroot', type=str, default='./data/nuscenes',
                        help='NuScenes 数据集根目录')
    parser.add_argument('--version', type=str, default='mini',
                        choices=['trainval', 'mini'],
                        help='NuScenes 数据集版本')
    parser.add_argument('--use-val', action='store_true',
                        help='使用验证集（默认使用训练集）')
    parser.add_argument('--sample-idx', type=int, default=0,
                        help='要推理的样本索引')
    
    # TensorRT 参数
    parser.add_argument('--engine', type=str, default='model/model.trt',
                        help='TensorRT 引擎文件路径')
    
    # 可视化参数
    parser.add_argument('--visualize', action='store_true', default=True,
                        help='可视化结果')
    parser.add_argument('--output', type=str, default='demo_trt.png',
                        help='可视化结果保存路径')
    
    args = parser.parse_args()
    
    success = main(args)
    sys.exit(0 if success else 1)