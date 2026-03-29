#!/usr/bin/env python3
"""
导出 ONNX 格式的示例脚本

使用方法:
    python3 ./tool/export_onnx.py --modelf=model/model525000.pt --output=model/model.onnx --device=cuda --batch_size=1

参数说明:
    --modelf: 训练好的模型权重文件路径 (.pt 文件)
    --output: 输出的 ONNX 文件路径 (默认: model.onnx)
    --device: 设备选择 'cpu' 或 'cuda' (默认: cpu)
    --batch_size: 批次大小 (默认: 1)
    --simplify: 是否简化模型 (默认: True)
    --opset: ONNX opset 版本 (默认: 11)
"""

import fire
import os
import sys

# 添加项目根目录到路径，确保能找到 src 模块
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.tools import export_model_with_config

def main(modelf,
         output='model.onnx',
         device='cpu',
         batch_size=1,
         simplify=False,
         opset=11,
         config=None,
         dynamic_batch=False):
    """
    导出模型到 ONNX 格式
    
    Args:
        modelf: 模型权重文件路径
        output: 输出 ONNX 文件路径
        device: 运行设备 ('cpu' 或 'cuda')
        batch_size: 批次大小
        simplify: 是否简化模型
        opset: ONNX opset 版本
        config: 配置文件路径 (可选)
        dynamic_batch: 是否使用动态batch_size (默认: False, 用于TensorRT需要固定维度)
    """
    
    # 检查模型文件是否存在
    if not os.path.exists(modelf):
        print(f"错误: 模型文件不存在: {modelf}")
        return
    
    # 检查配置文件 (如果提供)
    if config is not None and not os.path.exists(config):
        print(f"错误: 配置文件不存在: {config}")
        return
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"创建输出目录: {output_dir}")
    
    print("=" * 60)
    print("Lift-Splat-Shoot 模型 ONNX 导出工具")
    print("=" * 60)
    print(f"模型文件: {modelf}")
    print(f"输出文件: {output}")
    print(f"设备: {device}")
    print(f"批次大小: {batch_size}")
    print(f"动态batch: {dynamic_batch}")
    print(f"简化模型: {simplify}")
    print(f"ONNX Opset: {opset}")
    if config:
        print(f"配置文件: {config}")
    if not dynamic_batch:
        print("\n注意: 导出固定batch_size模型")
    print("=" * 60)
    print()
    
    # 导出模型
    success = export_model_with_config(
        model_path=modelf,
        save_path=output,
        config_path=config,
        device=device,
        batch_size=batch_size,
        simplify=simplify,
        opset_version=opset,
        dynamic_batch=dynamic_batch
    )
    
    if success:
        print("\n" + "=" * 60)
        print("✓ 导出完成!")
        print("=" * 60)
        print(f"\n导出的文件:")
        print(f"  - {output}")
        if simplify:
            simplified_path = output.replace('.onnx', '_simplified.onnx')
            if os.path.exists(simplified_path):
                print(f"  - {simplified_path}")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("✗ 导出失败!")
        print("=" * 60)
        print("\n请检查:")
        print("  1. 是否已安装 onnx 和 onnx-simplifier:")
        print("     pip install onnx onnx-simplifier")
        print("  2. 模型文件是否正确")
        print("  3. 设备设置是否正确")

if __name__ == '__main__':
    fire.Fire(main)