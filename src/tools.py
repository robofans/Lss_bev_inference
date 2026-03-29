"""
Copyright (C) 2020 NVIDIA Corporation.  All rights reserved.
Licensed under the NVIDIA Source Code License. See LICENSE at https://github.com/nv-tlabs/lift-splat-shoot.
Authors: Jonah Philion and Sanja Fidler
"""

import os
import numpy as np
import torch
import torchvision
from tqdm import tqdm
from pyquaternion import Quaternion
from PIL import Image
from functools import reduce
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.map_expansion.map_api import NuScenesMap

def get_lidar_data(nusc, sample_rec, nsweeps, min_distance):
    """
    Returns at most nsweeps of lidar in the ego frame.
    Returned tensor is 5(x, y, z, reflectance, dt) x N
    Adapted from https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/data_classes.py#L56
    """
    points = np.zeros((5, 0))

    # Get reference pose and timestamp.
    ref_sd_token = sample_rec['data']['LIDAR_TOP']
    ref_sd_rec = nusc.get('sample_data', ref_sd_token)
    ref_pose_rec = nusc.get('ego_pose', ref_sd_rec['ego_pose_token'])
    ref_cs_rec = nusc.get('calibrated_sensor', ref_sd_rec['calibrated_sensor_token'])
    ref_time = 1e-6 * ref_sd_rec['timestamp']

    # Homogeneous transformation matrix from global to _current_ ego car frame.
    car_from_global = transform_matrix(ref_pose_rec['translation'], Quaternion(ref_pose_rec['rotation']),
                                        inverse=True)

    # Aggregate current and previous sweeps.
    sample_data_token = sample_rec['data']['LIDAR_TOP']
    current_sd_rec = nusc.get('sample_data', sample_data_token)
    for _ in range(nsweeps):
        # Load up the pointcloud and remove points close to the sensor.
        current_pc = LidarPointCloud.from_file(os.path.join(nusc.dataroot, current_sd_rec['filename']))
        current_pc.remove_close(min_distance)

        # Get past pose.
        current_pose_rec = nusc.get('ego_pose', current_sd_rec['ego_pose_token'])
        global_from_car = transform_matrix(current_pose_rec['translation'],
                                            Quaternion(current_pose_rec['rotation']), inverse=False)

        # Homogeneous transformation matrix from sensor coordinate frame to ego car frame.
        current_cs_rec = nusc.get('calibrated_sensor', current_sd_rec['calibrated_sensor_token'])
        car_from_current = transform_matrix(current_cs_rec['translation'], Quaternion(current_cs_rec['rotation']),
                                            inverse=False)

        # Fuse four transformation matrices into one and perform transform.
        trans_matrix = reduce(np.dot, [car_from_global, global_from_car, car_from_current])
        current_pc.transform(trans_matrix)

        # Add time vector which can be used as a temporal feature.
        time_lag = ref_time - 1e-6 * current_sd_rec['timestamp']
        times = time_lag * np.ones((1, current_pc.nbr_points()))

        new_points = np.concatenate((current_pc.points, times), 0)
        points = np.concatenate((points, new_points), 1)

        # Abort if there are no previous sweeps.
        if current_sd_rec['prev'] == '':
            break
        else:
            current_sd_rec = nusc.get('sample_data', current_sd_rec['prev'])

    return points

def ego_to_cam(points, rot, trans, intrins):
    """Transform points (3 x N) from ego frame into a pinhole camera
    """
    points = points - trans.unsqueeze(1)
    points = rot.permute(1, 0).matmul(points)

    points = intrins.matmul(points)
    points[:2] /= points[2:3]

    return points

def cam_to_ego(points, rot, trans, intrins):
    """Transform points (3 x N) from pinhole camera with depth
    to the ego frame
    """
    points = torch.cat((points[:2] * points[2:3], points[2:3]))
    points = intrins.inverse().matmul(points)

    points = rot.matmul(points)
    points += trans.unsqueeze(1)

    return points

def get_only_in_img_mask(pts, H, W):
    """pts should be 3 x N
    """
    return (pts[2] > 0) &\
        (pts[0] > 1) & (pts[0] < W - 1) &\
        (pts[1] > 1) & (pts[1] < H - 1)

def get_rot(h):
    return torch.Tensor([
        [np.cos(h), np.sin(h)],
        [-np.sin(h), np.cos(h)],
    ])

def img_transform(img, post_rot, post_tran,
                  resize, resize_dims, crop,
                  flip, rotate):
    # adjust image
    img = img.resize(resize_dims)
    img = img.crop(crop)
    if flip:
        img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
    img = img.rotate(rotate)

    # post-homography transformation
    post_rot *= resize
    post_tran -= torch.Tensor(crop[:2])
    if flip:
        A = torch.Tensor([[-1, 0], [0, 1]])
        b = torch.Tensor([crop[2] - crop[0], 0])
        post_rot = A.matmul(post_rot)
        post_tran = A.matmul(post_tran) + b
    A = get_rot(rotate/180*np.pi)
    b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
    b = A.matmul(-b) + b
    post_rot = A.matmul(post_rot)
    post_tran = A.matmul(post_tran) + b

    return img, post_rot, post_tran

class NormalizeInverse(torchvision.transforms.Normalize):
    #  https://discuss.pytorch.org/t/simple-way-to-inverse-transform-normalization/4821/8
    def __init__(self, mean, std):
        mean = torch.as_tensor(mean)
        std = torch.as_tensor(std)
        std_inv = 1 / (std + 1e-7)
        mean_inv = -mean * std_inv
        super().__init__(mean=mean_inv, std=std_inv)

    def __call__(self, tensor):
        return super().__call__(tensor.clone())

denormalize_img = torchvision.transforms.Compose((
            NormalizeInverse(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
            torchvision.transforms.ToPILImage(),
        ))

normalize_img = torchvision.transforms.Compose((
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
))

def gen_dx_bx(xbound, ybound, zbound):
    dx = torch.Tensor([row[2] for row in [xbound, ybound, zbound]])
    bx = torch.Tensor([row[0] + row[2]/2.0 for row in [xbound, ybound, zbound]])
    nx = torch.LongTensor([(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]])

    return dx, bx, nx

def cumsum_trick(x, geom_feats, ranks):
    x = x.cumsum(0)
    kept = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
    kept[:-1] = (ranks[1:] != ranks[:-1])

    x, geom_feats = x[kept], geom_feats[kept]
    x = torch.cat((x[:1], x[1:] - x[:-1]))

    return x, geom_feats

class QuickCumsum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, geom_feats, ranks):
        # 1. 累积求和
        x = x.cumsum(0)
        # 2. 标记rank边界点
        kept = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
        kept[:-1] = (ranks[1:] != ranks[:-1]) # 找到rank变化的位置
        # 3. 提取边界点
        x, geom_feats = x[kept], geom_feats[kept]
        # 4. 差分操作得到每个体素的特征和
        x = torch.cat((x[:1], x[1:] - x[:-1]))
        # save kept for backward
        ctx.save_for_backward(kept)
        # no gradient for geom_feats
        ctx.mark_non_differentiable(geom_feats)

        return x, geom_feats

    @staticmethod
    def symbolic(g, x, geom_feats, ranks):
        """
        ONNX 符号化:调用自定义 QuickCumsum 算子
        - QuickCumsum 有两个输出: x_out 和 geom_feats_out
        - 必须用 outputs=2 告诉 ONNX 该节点有多少个输出
        - 分别对每个输出设置类型
        """
        # 关键: outputs=2 指定该算子有两个输出
        x_out, geom_out = g.op(
            "xyz.onnx.contrib::QuickCumsum",
            x,
            geom_feats,
            ranks,
            outputs=2          # ← 必须指定输出数量
        )
        
        # 分别设置两个输出的类型
        x_out.setType(x.type())
        geom_out.setType(geom_feats.type())
        
        return x_out, geom_out

    @staticmethod
    def get_plugin_domain():
        return "xyz.onnx.contrib"

    @staticmethod
    def get_plugin_op_name():
        return "QuickCumsum"

    @staticmethod
    def get_plugin_version():
        return "1"

    @staticmethod
    def backward(ctx, gradx, gradgeom):
        kept, = ctx.saved_tensors
        back = torch.cumsum(kept, 0)
        back[kept] -= 1

        val = gradx[back]

        return val, None, None

class SimpleLoss(torch.nn.Module):
    def __init__(self, pos_weight):
        super(SimpleLoss, self).__init__()
        self.loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([pos_weight]))

    def forward(self, ypred, ytgt):
        loss = self.loss_fn(ypred, ytgt)
        return loss

def get_batch_iou(preds, binimgs):
    """Assumes preds has NOT been sigmoided yet
    """
    with torch.no_grad():
        pred = (preds > 0)
        tgt = binimgs.bool()
        intersect = (pred & tgt).sum().float().item()
        union = (pred | tgt).sum().float().item()
    return intersect, union, intersect / union if (union > 0) else 1.0

def get_val_info(model, valloader, loss_fn, device, use_tqdm=False):
    model.eval()
    total_loss = 0.0
    total_intersect = 0.0
    total_union = 0
    print('running eval...')
    loader = tqdm(valloader) if use_tqdm else valloader
    with torch.no_grad():
        for batch in loader:
            allimgs, rots, trans, intrins, post_rots, post_trans, binimgs = batch
            preds = model(allimgs.to(device), rots.to(device),
                          trans.to(device), intrins.to(device), post_rots.to(device),
                          post_trans.to(device))
            binimgs = binimgs.to(device)

            # loss
            total_loss += loss_fn(preds, binimgs).item() * preds.shape[0]

            # iou
            intersect, union, _ = get_batch_iou(preds, binimgs)
            total_intersect += intersect
            total_union += union

    model.train()
    return {
            'loss': total_loss / len(valloader.dataset),
            'iou': total_intersect / total_union,
            }

def add_ego(bx, dx):
    # approximate rear axel
    W = 1.85
    pts = np.array([
        [-4.084/2.+0.5, W/2.],
        [4.084/2.+0.5, W/2.],
        [4.084/2.+0.5, -W/2.],
        [-4.084/2.+0.5, -W/2.],
    ])
    pts = (pts - bx) / dx
    pts[:, [0,1]] = pts[:, [1,0]]
    plt.fill(pts[:, 0], pts[:, 1], '#76b900')

def get_nusc_maps(map_folder):
    nusc_maps = {map_name: NuScenesMap(dataroot=map_folder,
                map_name=map_name) for map_name in [
                    "singapore-hollandvillage", 
                    "singapore-queenstown",
                    "boston-seaport",
                    "singapore-onenorth",
                ]}
    return nusc_maps

def plot_nusc_map(rec, nusc_maps, nusc, scene2map, dx, bx):
    egopose = nusc.get('ego_pose', nusc.get('sample_data', rec['data']['LIDAR_TOP'])['ego_pose_token'])
    map_name = scene2map[nusc.get('scene', rec['scene_token'])['name']]

    rot = Quaternion(egopose['rotation']).rotation_matrix
    rot = np.arctan2(rot[1, 0], rot[0, 0])
    center = np.array([egopose['translation'][0], egopose['translation'][1], np.cos(rot), np.sin(rot)])

    poly_names = ['road_segment', 'lane']
    line_names = ['road_divider', 'lane_divider']
    lmap = get_local_map(nusc_maps[map_name], center,
                         50.0, poly_names, line_names)
    for name in poly_names:
        for la in lmap[name]:
            pts = (la - bx) / dx
            plt.fill(pts[:, 1], pts[:, 0], c=(1.00, 0.50, 0.31), alpha=0.2)
    for la in lmap['road_divider']:
        pts = (la - bx) / dx
        plt.plot(pts[:, 1], pts[:, 0], c=(0.0, 0.0, 1.0), alpha=0.5)
    for la in lmap['lane_divider']:
        pts = (la - bx) / dx
        plt.plot(pts[:, 1], pts[:, 0], c=(159./255., 0.0, 1.0), alpha=0.5)

def get_local_map(nmap, center, stretch, layer_names, line_names):
    # need to get the map here...
    box_coords = (
        center[0] - stretch,
        center[1] - stretch,
        center[0] + stretch,
        center[1] + stretch,
    )

    polys = {}

    # polygons
    records_in_patch = nmap.get_records_in_patch(box_coords,
                                                 layer_names=layer_names,
                                                 mode='intersect')
    for layer_name in layer_names:
        polys[layer_name] = []
        for token in records_in_patch[layer_name]:
            poly_record = nmap.get(layer_name, token)
            if layer_name == 'drivable_area':
                polygon_tokens = poly_record['polygon_tokens']
            else:
                polygon_tokens = [poly_record['polygon_token']]

            for polygon_token in polygon_tokens:
                polygon = nmap.extract_polygon(polygon_token)
                polys[layer_name].append(np.array(polygon.exterior.xy).T)

    # lines
    for layer_name in line_names:
        polys[layer_name] = []
        for record in getattr(nmap, layer_name):
            token = record['token']

            line = nmap.extract_line(record['line_token'])
            if line.is_empty:  # Skip lines without nodes
                continue
            xs, ys = line.xy

            polys[layer_name].append(
                np.array([xs, ys]).T
                )

    # convert to local coordinates in place
    rot = get_rot(np.arctan2(center[3], center[2])).T
    for layer_name in polys:
        for rowi in range(len(polys[layer_name])):
            polys[layer_name][rowi] -= center[:2]
            polys[layer_name][rowi] = np.dot(polys[layer_name][rowi], rot)

    return polys

def export_to_onnx(model, save_path, batch_size=1, num_cameras=6, image_height=128, image_width=352, opset_version=11, simplify=True, dynamic_batch=False):
    """
    导出 Lift-Splat-Shoot 模型到 ONNX 格式
    
    参数:
        model: LiftSplatShoot 模型实例
        save_path: ONNX 文件保存路径
        batch_size: 批次大小 (默认: 1)
        num_cameras: 相机数量 (默认: 6)
        image_height: 图像高度 (默认: 128)
        image_width: 图像宽度 (默认: 352)
        opset_version: ONNX opset 版本 (默认: 11)
        simplify: 是否使用 onnx-simplifier 简化模型 (默认: True)
        dynamic_batch: 是否使用动态batch_size (默认: False, TensorRT需要固定维度)
    
    返回:
        成功导出返回 True,否则返回 False
    """
    try:
        import onnx
        print(f"使用 ONNX 版本: {onnx.__version__}")
        
        if simplify:
            try:
                import onnxsim
                print(f"使用 onnx-simplifier 版本: {onnxsim.__version__}")
            except ImportError:
                print("警告: onnx-simplifier 未安装,将跳过模型简化步骤")
                print("安装命令: pip install onnx-simplifier")
                simplify = False
    except ImportError:
        print("错误: 请先安装 onnx 库")
        print("安装命令: pip install onnx onnx-simplifier")
        return False
    
    # 设置模型为评估模式
    model.eval()
    device = next(model.parameters()).device
    
    # 创建虚拟输入
    # x: [B, N, 3, H, W] - 图像数据
    # rots: [B, N, 3, 3] - 旋转矩阵
    # trans: [B, N, 3] - 平移向量
    # intrins: [B, N, 3, 3] - 内参矩阵
    # post_rots: [B, N, 3, 3] - 数据增强旋转
    # post_trans: [B, N, 3] - 数据增强平移
    
    dummy_imgs = torch.randn(batch_size, num_cameras, 3, image_height, image_width, device=device)
    dummy_rots = torch.randn(batch_size, num_cameras, 3, 3, device=device)
    dummy_trans = torch.randn(batch_size, num_cameras, 3, device=device)
    dummy_intrins = torch.randn(batch_size, num_cameras, 3, 3, device=device)
    dummy_post_rots = torch.randn(batch_size, num_cameras, 3, 3, device=device)
    dummy_post_trans = torch.randn(batch_size, num_cameras, 3, device=device)
    
    # 显式转换类型,确保 ONNX 导出时类型正确
    dummy_imgs = dummy_imgs.float()
    dummy_rots = dummy_rots.float()
    dummy_trans = dummy_trans.float()
    dummy_intrins = dummy_intrins.float()
    dummy_post_rots = dummy_post_rots.float()
    dummy_post_trans = dummy_post_trans.float()
    
    # 输入输出名称
    input_names = ['images', 'rots', 'trans', 'intrins', 'post_rots', 'post_trans']
    output_names = ['bev_features']
    
    # 动态轴配置
    if dynamic_batch:
        dynamic_axes = {
            'images': {0: 'batch_size'},
            'rots': {0: 'batch_size'},
            'trans': {0: 'batch_size'},
            'intrins': {0: 'batch_size'},
            'post_rots': {0: 'batch_size'},
            'post_trans': {0: 'batch_size'},
            'bev_features': {0: 'batch_size'}
        }
        print(f"开始导出模型到: {save_path} (动态batch_size)")
    else:
        dynamic_axes = None
        print(f"开始导出模型到: {save_path} (固定batch_size={batch_size})")
    print(f"输入形状:")
    print(f"  - images: {list(dummy_imgs.shape)}")
    print(f"  - rots: {list(dummy_rots.shape)}")
    print(f"  - trans: {list(dummy_trans.shape)}")
    print(f"  - intrins: {list(dummy_intrins.shape)}")
    print(f"  - post_rots: {list(dummy_post_rots.shape)}")
    print(f"  - post_trans: {list(dummy_post_trans.shape)}")
    
    # 导出为 ONNX
    export_kwargs = {
        'model': model,
        'args': (dummy_imgs, dummy_rots, dummy_trans, dummy_intrins, dummy_post_rots, dummy_post_trans),
        'f': save_path,
        'export_params': True,
        'opset_version': opset_version,
        'do_constant_folding': True,
        'input_names': input_names,
        'output_names': output_names,
        'verbose': False
    }
    
    # 只在需要时添加 dynamic_axes
    if dynamic_axes is not None:
        export_kwargs['dynamic_axes'] = dynamic_axes
    
    with torch.no_grad():
        torch.onnx.export(**export_kwargs)
    
    print(f"✓ 模型已导出到: {save_path}")
    
    # 验证导出的模型
    print("验证 ONNX 模型...")
    onnx_model = onnx.load(save_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX 模型验证通过")
    
    # 简化模型
    if simplify:
        print("简化 ONNX 模型...")
        try:
            import onnxsim
            model_simplified, check = onnxsim.simplify(onnx_model)
            if check:
                simplified_path = save_path.replace('.onnx', '_simplified.onnx')
                onnx.save(model_simplified, simplified_path)
                print(f"✓ 简化模型已保存到: {simplified_path}")
            else:
                print("警告: 模型简化失败,保留原始导出文件")
        except Exception as e:
            print(f"警告: 模型简化时出错: {e}")
    
    # 打印模型信息
    print("\n模型信息:")
    print(f"  - Opset 版本: {opset_version}")
    print(f"  - 输入节点数: {len(onnx_model.graph.input)}")
    print(f"  - 输出节点数: {len(onnx_model.graph.output)}")
    print(f"  - 总节点数: {len(onnx_model.graph.node)}")
    
    return True

def load_model_for_export(model_path, grid_conf, data_aug_conf, outC=1, device='cpu'):
    """
    加载训练好的模型用于导出
    
    参数:
        model_path: 模型权重文件路径 (.pt 文件)
        grid_conf: 网格配置字典
        data_aug_conf: 数据增强配置字典
        outC: 输出通道数 (默认: 1)
        device: 设备 ('cpu' 或 'cuda')
    
    返回:
        加载好的模型实例
    """
    from .models import compile_model
    
    # 创建模型
    model = compile_model(grid_conf, data_aug_conf, outC)
    
    # 加载权重
    print(f"加载模型权重: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()  # 设置为评估模式
    
    # 禁用 EfficientNet 的 dropout 以减少条件分支
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    
    # 关键: 使用 QuickCumsum 而不是 cumsum_trick
    # cumsum_trick 中的布尔索引会产生 ONNX If 节点
    # QuickCumsum 虽然也有条件，但可能更容易被 ONNX 优化
    model.use_quickcumsum = True
    print("⚠️  使用 QuickCumsum (cumsum_trick会产生更多ONNX条件分支)")
    model.eval()
    
    print(f"✓ 模型已加载到 {device}")
    return model

def export_model_with_config(model_path, save_path, config_path=None, device='cpu', **export_kwargs):
    """
    使用配置文件导出模型
    
    参数:
        model_path: 模型权重文件路径
        save_path: ONNX 文件保存路径
        config_path: 配置文件路径 (可选,如果为 None 则使用默认配置)
        device: 设备 ('cpu' 或 'cuda')
        **export_kwargs: 传递给 export_to_onnx 的其他参数
    
    返回:
        成功返回 True,否则返回 False
    """
    # 默认配置 (与 train.py 中的默认配置保持一致)
    grid_conf = {
        'xbound': [-50.0, 50.0, 0.5],
        'ybound': [-50.0, 50.0, 0.5],
        'zbound': [-10.0, 10.0, 20.0],
        'dbound': [4.0, 45.0, 1.0],
    }
    
    data_aug_conf = {
        'resize_lim': (0.193, 0.225),
        'final_dim': (128, 352),
        'rot_lim': (-5.4, 5.4),
        'H': 900,
        'W': 1600,
        'rand_flip': True,
        'bot_pct_lim': (0.0, 0.22),
        'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
        'Ncams': 5,
    }
    
    # 如果提供了配置文件,加载配置
    if config_path is not None:
        import json
        print(f"加载配置文件: {config_path}")
        with open(config_path, 'r') as f:
            config = json.load(f)
        grid_conf.update(config.get('grid_conf', {}))
        data_aug_conf.update(config.get('data_aug_conf', {}))
    
    # 加载模型
    model = load_model_for_export(model_path, grid_conf, data_aug_conf, outC=1, device=device)
    
    # 导出模型
    # 从 data_aug_conf 中提取图像尺寸
    image_height, image_width = data_aug_conf['final_dim']
    num_cameras = data_aug_conf.get('Ncams', 6)
    
    return export_to_onnx(
        model,
        save_path,
        image_height=image_height,
        image_width=image_width,
        num_cameras=num_cameras,
        **export_kwargs
    )

