#!/usr/bin/env python3
"""
独立的 TensorRT 推理与可视化脚本
已将可视化布局和文件名命名方式与 PyTorch 的 viz_model_preds 完全对齐
"""

import os
import sys
import time
import numpy as np
import torch
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import ctypes

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

# 导入项目内部模块
try:
    from src.data import compile_data
    from src.tools import (gen_dx_bx, get_nusc_maps, plot_nusc_map, add_ego, denormalize_img)
except ImportError:
    print("⚠️ 无法导入 src 模块。请确保你的项目结构正确。")
    raise

def load_plugins():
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

class TRTModel:
    def __init__(self, engine_path, device_id=0):
        if not load_plugins():
            raise RuntimeError("TensorRT 插件加载失败")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        
        print(f"Loading engine from {engine_path}")
        with open(engine_path, "rb") as f:
            self.engine_data = f.read()
        
        self.engine = self.runtime.deserialize_cuda_engine(self.engine_data)
        if self.engine is None:
            raise ValueError("Failed to deserialize engine")
            
        self.context = self.engine.create_execution_context()
        
        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = cuda.Stream()
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = tuple([s if s > 0 else 1 for s in shape])
            h_mem = cuda.pagelocked_empty(shape, dtype=dtype)
            d_mem = cuda.mem_alloc(h_mem.nbytes)
            
            self.bindings.append(int(d_mem))
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append({'name': name, 'host': h_mem, 'device': d_mem})
            else:
                self.outputs.append({'name': name, 'host': h_mem, 'device': d_mem})

    def infer(self, input_data):
        for inp in self.inputs:
            name = inp['name']
            arr = input_data[name]
            self.context.set_input_shape(name, arr.shape)
        
        for inp in self.inputs:
            name = inp['name']
            arr = input_data[name]
            inp['host'][:] = arr.reshape(inp['host'].shape)
            cuda.memcpy_htod_async(inp['device'], inp['host'], self.stream)
            self.context.set_tensor_address(name, int(inp['device']))
        
        for out in self.outputs:
            name = out['name']
            self.context.set_tensor_address(name, int(out['device']))
        
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self.stream)
        self.stream.synchronize()
        
        return {out['name']: out['host'].copy() for out in self.outputs}


# =====================================================
# 主可视化函数（布局 + 文件名 均与 PyTorch 完全一致）
# =====================================================
def trt_viz(version, trt_engine_path, dataroot='./data/nuscenes', map_folder='./data/nuscenes/mini', 
           gpuid=0, viz_train=False, H=900, W=1600, resize_lim=(0.193, 0.225), 
           final_dim=(128, 352), bot_pct_lim=(0.0, 0.22), rot_lim=(-5.4, 5.4), 
           rand_flip=True, xbound=[-50.0, 50.0, 0.5], ybound=[-50.0, 50.0, 0.5], 
           zbound=[-10.0, 10.0, 20.0], dbound=[4.0, 45.0, 1.0], bsz=1, nworkers=0):
    
    grid_conf = {
        'xbound': xbound, 
        'ybound': ybound, 
        'zbound': zbound, 
        'dbound': dbound,
    }
    cams = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
    data_aug_conf = {
        'resize_lim': resize_lim, 
        'final_dim': final_dim, 
        'rot_lim': rot_lim,
        'H': H, 
        'W': W, 
        'rand_flip': rand_flip, 
        'bot_pct_lim': bot_pct_lim,
        'cams': cams, 
        'Ncams': 5, 
    }

    trainloader, valloader = compile_data(
        version, dataroot, 
        data_aug_conf=data_aug_conf, 
        grid_conf=grid_conf, 
        bsz=bsz, 
        nworkers=nworkers, 
        parser_name='segmentationdata'
    )
    loader = trainloader if viz_train else valloader
    nusc_maps = get_nusc_maps(map_folder)

    print(f"Initializing TensorRT from {trt_engine_path}")
    model = TRTModel(trt_engine_path, gpuid)

    dx, bx, _ = gen_dx_bx(grid_conf['xbound'], grid_conf['ybound'], grid_conf['zbound'])
    dx, bx = dx[:2].numpy(), bx[:2].numpy()
    
    scene2map = {}
    for rec in loader.dataset.nusc.scene:
        log = loader.dataset.nusc.get('log', rec['log_token'])
        scene2map[rec['name']] = log['location']

    # ================== 与 PyTorch 完全一致的布局 ==================
    val = 0.01
    fH, fW = final_dim
    fig = plt.figure(figsize=(3*fW*val, (1.5*fW + 2*fH)*val))
    gs = mpl.gridspec.GridSpec(3, 3, height_ratios=(1.5*fW, fH, fH))
    gs.update(wspace=0.0, hspace=0.0, left=0.0, right=1.0, top=1.0, bottom=0.0)

    counter = 0   # ← 与 PyTorch 版本保持一致，使用 counter

    for batchi, (imgs, rots, trans, intrins, post_rots, post_trans, binimgs) in enumerate(loader):
        input_data = {
            'images': imgs.numpy().astype(np.float32),
            'rots': rots.numpy().astype(np.float32),
            'trans': trans.numpy().astype(np.float32),
            'intrins': intrins.numpy().astype(np.float32),
            'post_rots': post_rots.numpy().astype(np.float32),
            'post_trans': post_trans.numpy().astype(np.float32),
        }
        
        start_time = time.time()
        trt_outputs = model.infer({k: v[:, :5, ...] for k, v in input_data.items()})
        out_np = list(trt_outputs.values())[0] 
        inference_time = time.time() - start_time
        fps = 1.0 / inference_time
        
        out_tensor = torch.from_numpy(out_np)
        out = out_tensor.sigmoid()

        for si in range(imgs.shape[0]):
            plt.clf()

            # 相机图像（6张）
            for imgi in range(6):
                ax = plt.subplot(gs[1 + imgi // 3, imgi % 3])
                if imgi < imgs.shape[1]:
                    img = imgs[si, imgi]
                else:
                    img = np.zeros_like(imgs[si, 0])
                
                showimg = denormalize_img(img)
                if imgi > 2:
                    showimg = showimg.transpose(Image.FLIP_LEFT_RIGHT)
                
                plt.imshow(showimg)
                plt.axis('off')
                cam_name = cams[imgi] if imgi < len(cams) else "PAD"
                plt.annotate(cam_name.replace('_', ' '), (0.01, 0.92), xycoords='axes fraction')

            # BEV 输出部分
            ax = plt.subplot(gs[0, :])
            ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([])
            plt.setp(ax.spines.values(), color='b', linewidth=2)
            plt.legend(handles=[
                mpatches.Patch(color=(0.0, 0.0, 1.0, 1.0), label='Output Vehicle Segmentation'),
                mpatches.Patch(color='#76b900', label='Ego Vehicle'),
                mpatches.Patch(color=(1.00, 0.50, 0.31, 0.8), label='Map (for visualization purposes only)')
            ], loc=(0.01, 0.86))

            plt.imshow(out[si].squeeze(0), vmin=0, vmax=1, cmap='Blues')

            rec = loader.dataset.ixes[counter]
            plot_nusc_map(rec, nusc_maps, loader.dataset.nusc, scene2map, dx, bx)
            plt.xlim((out.shape[3], 0))
            plt.ylim((0, out.shape[3]))
            add_ego(bx, dx)

            plt.annotate(f'TRT Infer: {inference_time:.3f}s\nFPS: {fps:.1f}', 
                        (0.99, 0.99), xycoords='axes fraction', fontsize=12, 
                        ha='right', va='top', color='red', 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))

            # ================== 关键修改：文件名与 PyTorch 完全一致 ==================
            imname = f'eval{batchi:06}_{si:03}.jpg'
            print(f'saving {imname}')
            plt.savefig(imname, dpi=200, bbox_inches='tight')
            
            counter += 1

# =====================================================
# 运行入口
# =====================================================
if __name__ == "__main__":
    VERSION = "mini"
    ENGINE_PATH = "model/model.trt"
    DATAROOT = "./data/nuscenes"
    
    trt_viz(
        version=VERSION, 
        trt_engine_path=ENGINE_PATH, 
        dataroot=DATAROOT,
        gpuid=0,
        bsz=1
    )