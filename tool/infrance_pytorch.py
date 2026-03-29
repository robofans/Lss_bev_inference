#!/usr/bin/env python3
"""
NuScenes 数据集 + PyTorch 推理 Demo
结合真实数据集和 PyTorch 模型进行推理
"""

import numpy as np
import sys
import os
import argparse
from PIL import Image
import matplotlib.pyplot as plt
import torch
import time

# 设置随机种子以确保可重复性
torch.manual_seed(42)
np.random.seed(42)

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from nuscenes.nuscenes import NuScenes
from src.data import compile_data
from src.models import compile_model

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
        # 只使用前5个相机，与训练保持一致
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
# PyTorch 工具函数
# ═══════════════════════════════════════════════════════════════

def load_pytorch_model(model_path, grid_conf, data_aug_conf, device='cuda'):
    """
    加载 PyTorch 模型
    Args:
        model_path: 模型文件路径 (.pt)
        grid_conf: 网格配置
        data_aug_conf: 数据增强配置
        device: 设备 ('cuda' 或 'cpu')
    Returns:
        model: 加载的模型
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 创建模型实例
    outC = 1  # 输出通道数（二值分割）
    model = compile_model(grid_conf, data_aug_conf, outC)
    
    # 加载模型权重
    print(f"[Model] 加载 PyTorch 模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # 处理不同的保存格式
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    print(f"✓ PyTorch 模型加载成功")
    return model

def pytorch_inference(model, imgs, rots, trans, intrins, post_rots, post_trans, device='cuda'):
    """
    执行 PyTorch 推理
    Args:
        model: PyTorch 模型
        imgs: 输入图像 [B, N, 3, H, W]
        rots: 旋转矩阵 [B, N, 3, 3]
        trans: 平移向量 [B, N, 3]
        intrins: 内参矩阵 [B, N, 3, 3]
        post_rots: 后处理旋转 [B, N, 3, 3]
        post_trans: 后处理平移 [B, N, 3]
        device: 设备
    Returns:
        output: 模型输出 [B, 1, X, Y]
    """
    # 转换为 torch tensor 并移到设备
    imgs = torch.from_numpy(imgs).to(device)
    rots = torch.from_numpy(rots).to(device)
    trans = torch.from_numpy(trans).to(device)
    intrins = torch.from_numpy(intrins).to(device)
    post_rots = torch.from_numpy(post_rots).to(device)
    post_trans = torch.from_numpy(post_trans).to(device)
    
    # 推理
    with torch.no_grad():
        output = model(imgs, rots, trans, intrins, post_rots, post_trans)
    
    # 转回 numpy
    output = output.cpu().numpy()
    
    return output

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
    print("NuScenes + PyTorch 推理 Demo")
    print("=" * 80)
    
    # 1. 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"\n[1] 设备: {device}")
    
    # 2. 加载配置
    print("\n[2] 加载配置参数...")
    data_aug_conf, grid_conf = get_default_config()
    print(f"  数据增强配置: {data_aug_conf['final_dim']}")
    print(f"  BEV 网格范围: x={grid_conf['xbound']}, y={grid_conf['ybound']}")
    
    # 3. 加载 PyTorch 模型
    print(f"\n[3] 加载 PyTorch 模型: {args.model}")
    try:
        model = load_pytorch_model(args.model, grid_conf, data_aug_conf, device)
        
        # 打印模型信息
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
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
        
        print(f"✓ 样本数据加载成功")
        print(f"  images: {imgs.shape}, dtype: {imgs.dtype}")
        print(f"  rots: {rots.shape}, dtype: {rots.dtype}")
        print(f"  trans: {trans.shape}, dtype: {trans.dtype}")
        print(f"  intrins: {intrins.shape}, dtype: {intrins.dtype}")
        print(f"  post_rots: {post_rots.shape}, dtype: {post_rots.dtype}")
        print(f"  post_trans: {post_trans.shape}, dtype: {post_trans.dtype}")
        print(f"  binimg (GT): {binimg.shape}, dtype: {binimg.dtype}")
        
        # 检查相机数量
        num_cams = imgs.shape[0]
        print(f"\n  检测到 {num_cams} 个相机的数据")
        
        if num_cams != 5:
            print(f"⚠ 警告: 期望 5 个相机，但获得了 {num_cams} 个相机")
            print(f"  将继续处理，但可能导致形状不匹配")
        
        # 添加 batch 维度
        imgs = imgs.unsqueeze(0).numpy()
        rots = rots.unsqueeze(0).numpy()
        trans = trans.unsqueeze(0).numpy()
        intrins = intrins.unsqueeze(0).numpy()
        post_rots = post_rots.unsqueeze(0).numpy()
        post_trans = post_trans.unsqueeze(0).numpy()
        binimg = binimg.unsqueeze(0).numpy()
        
        print(f"\n✓ 添加 batch 维度后:")
        print(f"  images: {imgs.shape}")
        print(f"  rots: {rots.shape}")
        print(f"  trans: {trans.shape}")
        print(f"  intrins: {intrins.shape}")
        print(f"  post_rots: {post_rots.shape}")
        print(f"  post_trans: {post_trans.shape}")
        print(f"  binimg (GT): {binimg.shape}")
        
    except Exception as e:
        print(f"✗ 样本数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. 执行 PyTorch 推理
    print("\n[7] 执行 PyTorch 推理...")
    try:
        # 预热3次
        for _ in range(3):
            _ = pytorch_inference(
                model, imgs, rots, trans, intrins, post_rots, post_trans, device
            )
        # 正式计时
        start = time.perf_counter()
        repeat = 50
        for _ in range(repeat):
            binimg_pred = pytorch_inference(
                model, imgs, rots, trans, intrins, post_rots, post_trans, device
            )
        end = time.perf_counter()
        avg_time = (end - start) / repeat * 1000  # ms
        print(f"  ✓ 正式推理 {repeat} 次, 平均每次耗时: {avg_time:.2f} ms")
        # 打印输出统计
        print("\n  输出统计:")
        has_nan = np.isnan(binimg_pred).any()
        has_inf = np.isinf(binimg_pred).any()
        status = "✓" if not has_nan and not has_inf else "✗"
        print(f"  {status} output:")
        print(f"      shape = {binimg_pred.shape}")
        print(f"      dtype = {binimg_pred.dtype}")
        print(f"      min   = {binimg_pred.min():.6f}")
        print(f"      max   = {binimg_pred.max():.6f}")
        print(f"      mean  = {binimg_pred.mean():.6f}")
        if has_nan:
            print(f"      ✗ 包含 NaN!")
        if has_inf:
            print(f"      ✗ 包含 Inf!")
    except Exception as e:
        print(f"✗ 推理失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 8. 可视化结果
    if args.visualize:
        print("\n[8] 可视化结果...")
        try:
            # 应用 sigmoid 获得概率
            binimg_pred_prob = 1 / (1 + np.exp(-binimg_pred))
            
            visualize_results(imgs, binimg, binimg_pred_prob, save_path=args.output)
            
        except Exception as e:
            print(f"可视化失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("Demo 运行完成!")
    print("=" * 80)
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='NuScenes + PyTorch 推理 Demo')
    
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
    
    # PyTorch 参数
    parser.add_argument('--model', type=str, default='model/model525000.pt',
                        help='PyTorch 模型文件路径 (.pt)')
    parser.add_argument('--cpu', action='store_true',
                        help='使用 CPU 而不是 GPU')
    
    # 可视化参数
    parser.add_argument('--visualize', action='store_true', default=True,
                        help='可视化结果')
    parser.add_argument('--output', type=str, default='demo_pytorch.png',
                        help='可视化结果保存路径')
    
    args = parser.parse_args()
    
    success = main(args)
    sys.exit(0 if success else 1)