"""
Copyright (C) 2020 NVIDIA Corporation.  All rights reserved.
Licensed under the NVIDIA Source Code License. See LICENSE at https://github.com/nv-tlabs/lift-splat-shoot.
Authors: Jonah Philion and Sanja Fidler
"""

import torch
from torch import nn
from efficientnet_pytorch import EfficientNet
from torchvision.models.resnet import resnet18
import numpy as np
from .tools import gen_dx_bx, cumsum_trick, QuickCumsum

import torch.onnx

debug_dir = "debug_output"

# 上采样过程 与 unet的上采样一致
class Up(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()

        self.up = nn.Upsample(scale_factor=scale_factor, mode='bilinear',
                              align_corners=True)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2):
        # 对x1进行上采样
        x1 = self.up(x1)
        # 对x1和x2在channel维度上拼接
        x1 = torch.cat([x2, x1], dim=1)
        # 进行double conv的过程
        return self.conv(x1)

# 相机编码器
class CamEncode(nn.Module):
    def __init__(self, D, C, downsample):
        super(CamEncode, self).__init__()
        self.D = D # 深度 bin 数量，比如 41
        self.C = C # 特征通道数，比如 64
        # efficientnet-b0 预训练网络
        self.trunk = EfficientNet.from_pretrained("efficientnet-b0")

        # 上采样模块：融合 block5(320通道) 和 block4(112通道)
        # 320 + 112 = 432 → 输出 512
        self.up1 = Up(320+112, 512)

        # 深度预测头：输出 D+C 个通道
        # 前 D 个通道 → 深度分布
        # 后 C 个通道 → 图像特征
        self.depthnet = nn.Conv2d(512, self.D + self.C, kernel_size=1, padding=0)

    # 获取深度距离 取最大概率下的
    def get_depth_dist(self, x, eps=1e-20):
        return x.softmax(dim=1)

    def get_depth_feat(self, x):
        # 获取图像特征层
        x = self.get_eff_depth(x)
        # Depth
        x = self.depthnet(x)
        # 获取预测深度
        depth = self.get_depth_dist(x[:, :self.D])

        # 操作数1：深度分布
        # depth                    # [B, D, H, W]
        # depth.unsqueeze(1)       # [B, 1, D, H, W]  ← 在第1维插入一个维度
        # # 操作数2：图像特征
        # x[:, self.D:(self.D + self.C)]                # [B, C, H, W]  取后C个通道
        # x[:, self.D:(self.D + self.C)].unsqueeze(2)   # [B, C, 1, H, W]  ← 在第2维插入一个维度
        # [B, 1, D, H, W]
        #     ×
        # [B, C, 1, H, W]
        #     ↓ 广播机制
        # [B, C, D, H, W]
        # 相当于是每一个深度点都有一个视觉特征，存在系数关系 深度越确定的地方 → 系数越大 → 特征越强 
        new_x = depth.unsqueeze(1) * x[:, self.D:(self.D + self.C)].unsqueeze(2)

        return depth, new_x
    
    # EfficientNet特征提取
    def get_eff_depth(self, x):
        # adapted from https://github.com/lukemelas/EfficientNet-PyTorch/blob/master/efficientnet_pytorch/model.py#L231
        endpoints = dict()

        # Stem
        x = self.trunk._swish(self.trunk._bn0(self.trunk._conv_stem(x)))
        prev_x = x

        # Blocks
        for idx, block in enumerate(self.trunk._blocks):
            drop_connect_rate = self.trunk._global_params.drop_connect_rate
            if drop_connect_rate:
                drop_connect_rate *= float(idx) / len(self.trunk._blocks) # scale drop connect_rate
            x = block(x, drop_connect_rate=drop_connect_rate)
            if prev_x.size(2) > x.size(2):
                endpoints['reduction_{}'.format(len(endpoints)+1)] = prev_x
            prev_x = x

        # Head
        endpoints['reduction_{}'.format(len(endpoints)+1)] = x

        # 进行两个特征层的融合
        x = self.up1(endpoints['reduction_5'], endpoints['reduction_4'])
        return x

    def forward(self, x):
        depth, x = self.get_depth_feat(x)

        return x

# bev编码器
class BevEncode(nn.Module):
    def __init__(self, inC, outC):
        super(BevEncode, self).__init__()
        # 使用resnet模型
        trunk = resnet18(pretrained=False, zero_init_residual=True)
        self.conv1 = nn.Conv2d(inC, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = trunk.bn1
        self.relu = trunk.relu

        self.layer1 = trunk.layer1
        self.layer2 = trunk.layer2
        self.layer3 = trunk.layer3

        self.up1 = Up(64+256, 256, scale_factor=4)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear',
                              align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, outC, kernel_size=1, padding=0),
        )
    # 基础的视觉前向推理过程
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x1 = self.layer1(x)
        x = self.layer2(x1)
        x = self.layer3(x)

        x = self.up1(x, x1)
        x = self.up2(x)

        return x

# 定义算子
class IndexPutFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, geom_feats, final):
        final[geom_feats[:, 3], :, geom_feats[:, 2], geom_feats[:, 0], geom_feats[:, 1]] = x
        return final
    
    @staticmethod
    def symbolic(g, x, geom_feats, final):
        output = g.op("xyz.onnx.contrib::IndexPut", x, geom_feats, final)
        # 明确设置输出类型与 final 相同
        output.setType(final.type())
        return output

class InverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # PyTorch原生实现
        output = torch.inverse(input)
        ctx.save_for_backward(output)
        return output
    
    @staticmethod
    def symbolic(g, input):
        # ONNX符号化实现 - 使用ONNX的MatrixInverse算子
        # 明确指定输出类型和形状与输入相同
        output = g.op("xyz.onnx.contrib::MatrixInverse", input)
        # 设置输出形状与输入相同（矩阵求逆不改变形状）
        output.setType(input.type())
        return output

class SortFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # PyTorch原生实现
        sorts = input.argsort().int()
        return sorts
    
    @staticmethod
    def symbolic(g, input):
        # 明确指定输出类型和形状与输入相同
        output = g.op("xyz.onnx.contrib::Sort", input)
        # 设置输出形状与输入相同（排序不改变形状）
        output.setType(input.type())
        return output

class LiftSplatShoot(nn.Module):
    def __init__(self, grid_conf, data_aug_conf, outC):
        super(LiftSplatShoot, self).__init__()
        self.grid_conf = grid_conf
        self.data_aug_conf = data_aug_conf

        dx, bx, nx = gen_dx_bx(self.grid_conf['xbound'],
                                              self.grid_conf['ybound'],
                                              self.grid_conf['zbound'],
                                              )
        # 设置固定参数
        self.dx = nn.Parameter(dx, requires_grad=False) # 步进增量
        self.bx = nn.Parameter(bx, requires_grad=False) # 开始的格子中心点
        self.nx = nn.Parameter(nx, requires_grad=False) # 格子数量

        self.downsample = 16
        self.camC = 64
        self.frustum = self.create_frustum() # D x H x W x 3
        self.D, _, _, _ = self.frustum.shape
        # 相机特征编码器
        self.camencode = CamEncode(self.D, self.camC, self.downsample)
        # bev特征编码器
        self.bevencode = BevEncode(inC=self.camC, outC=outC)

        # toggle using QuickCumsum vs. autograd
        # 暂时禁用 QuickCumsum,因其 ONNX 导出有问题
        self.use_quickcumsum = False
    
    def create_frustum(self):
        # make grid in image plane
        # 操作主要是构建了 D x H x W x 3 的矩阵，其中3的维度是x y ds在特征图上的位置 以及各个深度下的
        # 原图大小，比如 128 × 352
        ogfH, ogfW = self.data_aug_conf['final_dim']
        # 特征图大小，比如 8 × 22
        fH, fW = ogfH // self.downsample, ogfW // self.downsample
        # 生成深度范围内的采样点
        ds = torch.arange(*self.grid_conf['dbound'], dtype=torch.float).view(-1, 1, 1).expand(-1, fH, fW)
        # dbound 通常是 (4.0, 45.0, 1.0) 表示 4m~45m，每1m一个采样点
        # ds.shape: [41] → [41, 1, 1] → [41, fH, fW] (广播扩展)
        # 相当于制造了每个像素都有41个深度

        D, _, _ = ds.shape

        # X 坐标 (宽度方向)
        xs = torch.linspace(0, ogfW - 1, fW, dtype=torch.float).view(1, 1, fW).expand(D, fH, fW)
        # 在原图宽度范围内，均匀采样 fW 个点 相当于 0, 1, 2, ... , fw
        # xs.shape: [fW] → [1, 1, fW] → [D, fH, fW] 进行广播扩展
        # 操作完就是给每个点的每个深度都赋给对应的x坐标

        # Y 坐标 (高度方向)  
        ys = torch.linspace(0, ogfH - 1, fH, dtype=torch.float).view(1, fH, 1).expand(D, fH, fW)
        # ys.shape: [fH] → [1, fH, 1] → [D, fH, fW] 进行广播扩展
        # 同样的y坐标也都给了

        # D x H x W x 3 在最后一个维度上拼接
        frustum = torch.stack((xs, ys, ds), -1)
        # 每个 (u, v, d) 组合代表一个 3D 点假设
        return nn.Parameter(frustum, requires_grad=False)
    
    # 获取几何  将数据点映射到bev坐标系下
    def get_geometry(self, rots, trans, intrins, post_rots, post_trans):
        """Determine the (x,y,z) locations (in the ego frame)
        of the points in the point cloud.
        Returns B x N x D x H/downsample x W/downsample x 3
        """
        # 输入参数形状
        # rots: [B, N, 3, 3]      相机旋转矩阵
        # trans: [B, N, 3]        相机平移向量
        # intrins: [B, N, 3, 3]   相机内参矩阵
        # post_rots: [B, N, 3, 3] 数据增强旋转
        # post_trans: [B, N, 3]   数据增强平移

        # np.save(f"{debug_dir}/post_rots_step280.npy", post_rots.cpu().numpy())
        # np.save(f"{debug_dir}/intrins_step280.npy", intrins.cpu().numpy())

        B, N, _ = trans.shape

        # undo post-transformation 数据增强时候做的，其实是在2d平面把数据进行旋转和平移了，所以这里进行了还原到原平面
        # B x N x D x H x W x 3
        # 这里frustum是 D x H x W x 3的 
        points = self.frustum - post_trans.view(B, N, 1, 1, 1, 3)                                    # 撤销平移 -> B N D H W 3
        # matmul广播： points.unsqueeze(-1)的部分末尾其实可以看成3 * 3矩阵 乘以 3 * 1矩阵
        # [B, N, 1, 1, 1, 3, 3]
        #     ×
        # [B, N, D, H, W, 3, 1]
        #  ↓
        # [B, N, D, H, W, 3, 1]    
        # points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))     # 撤销旋转 -> B N D H W 3 1
        points = InverseFunction.apply(post_rots).view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))
        # cam_to_ego
        # points[:, :, :, :, :, :2]   # [B, N, D, H, W, 2, 1]  → (u, v)
        # points[:, :, :, :, :, 2:3]  # [B, N, D, H, W, 1, 1]  → (d)
        points = torch.cat((points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3],
                            points[:, :, :, :, :, 2:3]
                            ), 5)# 再进行一个重新组合
        # 外参求逆
        # combine = rots.matmul(torch.inverse(intrins))
        combine = rots.matmul(InverseFunction.apply(intrins))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points)
        # 使用 [..., :, 0] 替代 squeeze(-1) 以避免 ONNX 条件分支
        points = points[..., 0]  # [B, N, D, H, W, 3, 1] -> [B, N, D, H, W, 3]
        points += trans.view(B, N, 1, 1, 1, 3)

        return points

    def get_cam_feats(self, x):
        """Return B x N x D x H/downsample x W/downsample x C
        """
        B, N, C, imH, imW = x.shape
        # 这里将B和N进行合并了
        # x: [B*N, 3, imH, imW]
        x = x.view(B*N, C, imH, imW)
        # 进行视觉编码 获取视觉特征
        x = self.camencode(x)

        x = x.view(B, N, self.camC, self.D, imH//self.downsample, imW//self.downsample)
        # x: [B, N, C, D, H, W]
        # x: [B, N, D, H, W, C]
        x = x.permute(0, 1, 3, 4, 5, 2)

        return x

    # 进行像素展平
    def voxel_pooling(self, geom_feats, x):
        # 输入参数
        # geom_feats: [B, N, D, H, W, 3]  3D几何坐标
        # x:          [B, N, D, H, W, C]  特征向量

        B, N, D, H, W, C = x.shape
        Nprime = B*N*D*H*W

        # flatten x 展平所有维度
        x = x.reshape(Nprime, C)

        # flatten indices 把3D坐标转成体素格子索引
        #  (self.bx - self.dx/2.)左边界 其实这是三维度的，x y z的负轴
        geom_feats = ((geom_feats - (self.bx - self.dx/2.)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)# 三维度的索引
        # 例如: (10.5m, -20.3m, 0.0m) → (321, 60, 5)
        # 给每个点打上batch标签
        batch_ix = torch.cat([torch.full([Nprime//B, 1], ix,
                             device=x.device, dtype=torch.long) for ix in range(B)])
        # 假设 B=2, Nprime=100
        # ix=0: torch.full([50, 1], 0) → 50个0
        # [[0],
        #  [0],
        #  ...  50个
        #  [0]]

        # ix=1: torch.full([50, 1], 1) → 50个1
        # [[1],
        #  [1],
        #  ...  50个
        #  [1]]

        geom_feats = torch.cat((geom_feats, batch_ix), 1)
        # 之前 geom_feats: [Nprime, 3]  → (x, y, z)
        # 之后 geom_feats: [Nprime, 4]  → (x, y, z, batch_id)

        # filter out points that are outside box  边界检查 (100m×100m BEV范围)
        kept = (geom_feats[:, 0] >= 0) & (geom_feats[:, 0] < self.nx[0])\
            & (geom_feats[:, 1] >= 0) & (geom_feats[:, 1] < self.nx[1])\
            & (geom_feats[:, 2] >= 0) & (geom_feats[:, 2] < self.nx[2])
        x = x[kept] # 保留有效特征
        geom_feats = geom_feats[kept] # 保留有效坐标

        # get tensors from the same voxel next to each other
        # 为每个体素生成唯一rank ID 格子是啥，1个图片的 格子的个数当然是 self.nx[1] * self.nx[2] * geom_feats[:, 3]个。因为这里有batch所以给batch也加进去了
        ranks = geom_feats[:, 0] * (self.nx[1] * self.nx[2] * B)\
            + geom_feats[:, 1] * (self.nx[2] * B)\
            + geom_feats[:, 2] * B\
            + geom_feats[:, 3] # 第几个batch的
        
        # sorts = ranks.argsort() # 排序
        # 索引排序后的对应值
        # x, geom_feats, ranks = x[sorts], geom_feats[sorts], ranks[sorts]
        # print(f"ranks max={ranks.max().item()}, min={ranks.min().item()}, int32_max={2**31-1}")
        ranks = ranks.int() 
        # np.save(f"{debug_dir}/ranks.npy", ranks.cpu().numpy())
        sorts = SortFunction.apply(ranks) # 包装成自定义算子
        # sorts = ranks.argsort()
        # np.save(f"{debug_dir}/sorts.npy", sorts.cpu().numpy())
        x, geom_feats, ranks = x[sorts.long()], geom_feats[sorts.long()], ranks[sorts.long()]

        # cumsum trick 获取累积点的位置
        # if not self.use_quickcumsum:
        #     x, geom_feats = cumsum_trick(x, geom_feats, ranks)
        # else:
        #     x, geom_feats = QuickCumsum.apply(x, geom_feats, ranks)
        geom_feats = geom_feats.int()
        x, geom_feats = QuickCumsum.apply(x, geom_feats, ranks)
        

        # griddify (B x C x Z x X x Y)
        # 使用 int() 将 tensor 转为常量，避免 ONNX 动态维度
        nz = int(self.nx[2].item()) if torch.is_tensor(self.nx[2]) else int(self.nx[2])
        nx_dim = int(self.nx[0].item()) if torch.is_tensor(self.nx[0]) else int(self.nx[0])
        ny = int(self.nx[1].item()) if torch.is_tensor(self.nx[1]) else int(self.nx[1])
        
        final = torch.zeros((B, C, nz, nx_dim, ny), device=x.device) # 初始化最终的结果图

        # 使用 IndexPut 自定义算子
        # np.save(f"{debug_dir}/x.npy", x.cpu().numpy())
        # np.save(f"{debug_dir}/geom_feats.npy", geom_feats_int32.cpu().numpy())
        # np.save(f"{debug_dir}/final.npy", final.cpu().numpy())
        final = IndexPutFunction.apply(x, geom_feats, final)
        
        # collapse Z 对z进行压缩
        final = torch.cat(final.unbind(dim=2), 1)

        return final

    def get_voxels(self, x, rots, trans, intrins, post_rots, post_trans):
        # 获取每一个点、每个深度所映射到3d空间的位置
        geom = self.get_geometry(rots, trans, intrins, post_rots, post_trans)
        # 获取视觉特征
        x = self.get_cam_feats(x)
        # 进行
        x = self.voxel_pooling(geom, x)

        return x
    
    # 前向传播过程
    def forward(self, x, rots, trans, intrins, post_rots, post_trans):
        #  "Lift"（提升）和 "Splat"（投影） 两个关键步骤
        x = self.get_voxels(x, rots, trans, intrins, post_rots, post_trans)

        x = self.bevencode(x)
        return x

def compile_model(grid_conf, data_aug_conf, outC):
    return LiftSplatShoot(grid_conf, data_aug_conf, outC)

