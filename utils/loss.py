"""RCMoEFuse region and brightness losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cddfuse.utils.loss import Fusionloss, cc


class RegionConsistencyLoss(nn.Module):
    """
    区域签名一致性损失(论文一核心辅助损失)

    设计动机:
        让网络"按签名说的去融合",而不是黑盒地学。
        对每个区域,根据其 5 维签名构造一个"物理意义上的期望融合目标",
        要求 fused 在该区域接近这个目标。

    目标构造(对应论文中的可解释性):
        w_ir  = ir_salience + 0.5 * (1 - vis_illum)     # IR 偏好分数
        w_vis = vis_detail  + 0.5 * vis_illum           # VIS 偏好分数
        target = (w_ir * I_IR + w_vis * I_VIS) / (w_ir + w_vis)

    论文里可以这样描述:
        "This term enforces fusion outputs to align with the physically-motivated
         target derived from each region's complementarity signature, ensuring
         the learned fusion is consistent with the routing decision."
    """

    def __init__(self, min_region_pixels: int = 16):
        super().__init__()
        self.min_region_pixels = min_region_pixels

    def forward(
            self,
            data_Fuse: torch.Tensor,  # (B, 1, H, W) 融合输出
            data_VIS: torch.Tensor,  # (B, 1, H, W) 或 (B, 3, H, W)
            data_IR: torch.Tensor,  # (B, 1, H, W)
            label_map: torch.Tensor,  # (B, H, W) long
            signatures: torch.Tensor,  # (B, max_N, 5)
            valid_mask: torch.Tensor,  # (B, max_N) bool
    ) -> torch.Tensor:
        """
        Returns:
            scalar loss
        """
        if label_map is None or signatures is None:
            return torch.tensor(0.0, device=data_Fuse.device)

        # 兼容多通道 VIS
        if data_VIS.shape[1] > 1:
            data_VIS = data_VIS[:, :1]  # 用 Y 通道

        B = data_Fuse.shape[0]
        total_loss = torch.tensor(0.0, device=data_Fuse.device)
        n_regions_counted = 0

        for b in range(B):
            lmap = label_map[b]
            sigs = signatures[b]
            valid_b = valid_mask[b]
            max_rid = int(lmap.max().item())

            for rid in range(1, max_rid + 1):
                if rid - 1 >= valid_b.shape[0] or not valid_b[rid - 1]:
                    continue

                mask = (lmap == rid)
                if mask.sum() < self.min_region_pixels:
                    continue

                s = sigs[rid - 1]
                ir_sal = s[0]
                vis_det = s[1]
                vis_ill = s[2]

                w_ir = ir_sal + 0.5 * (1.0 - vis_ill)
                w_vis = vis_det + 0.5 * vis_ill
                w_sum = w_ir + w_vis + 1e-6

                # 目标融合图(在该区域)
                target = (w_ir * data_IR[b] + w_vis * data_VIS[b]) / w_sum

                # 只在该区域计算 L1
                mask_3d = mask.unsqueeze(0).float()  # (1, H, W)
                diff = (data_Fuse[b] - target).abs() * mask_3d
                region_loss = diff.sum() / (mask.sum().float() + 1e-6)

                total_loss = total_loss + region_loss
                n_regions_counted += 1

        if n_regions_counted == 0:
            return torch.tensor(0.0, device=data_Fuse.device)
        return total_loss / n_regions_counted


class BrightnessProtectionLoss(nn.Module):
    """
    亮度保护损失:防止融合图出现比源图更极端的亮度值。

    核心思想:
        融合图的每个像素值不应该超出 [min(VIS, IR), max(VIS, IR)] 范围。
        超出的部分给予 L1 惩罚。

    效果:
        - 抑制灯光区域的过曝溢出(融合图不比源图更亮)
        - 防止暗区变得更暗(融合图不比源图更暗)
        - 不影响正常范围内的融合自由度
    """

    def __init__(self):
        super().__init__()

    def forward(self, data_Fuse, data_VIS, data_IR):
        """
        Args:
            data_Fuse: (B, 1, H, W) 融合图
            data_VIS:  (B, 1 or 3, H, W) 可见光图
            data_IR:   (B, 1, H, W) 红外图
        Returns:
            scalar loss
        """
        if data_VIS.shape[1] > 1:
            data_VIS = data_VIS[:, :1]

        # 像素级上下界
        upper_bound = torch.max(data_VIS, data_IR)  # (B, 1, H, W)
        lower_bound = torch.min(data_VIS, data_IR)  # (B, 1, H, W)

        # 超出上界的部分(过曝)
        overshoot = F.relu(data_Fuse - upper_bound)
        # 低于下界的部分(过暗)
        undershoot = F.relu(lower_bound - data_Fuse)

        loss = overshoot.mean() + undershoot.mean()
        return loss

# 函数式接口(向后兼容)
def region_consistency_loss(data_Fuse, data_VIS, data_IR, label_map,
                            signatures, valid_mask):
    """函数式包装,等价于 RegionConsistencyLoss()(...)"""
    if not hasattr(region_consistency_loss, '_loss'):
        region_consistency_loss._loss = RegionConsistencyLoss()
    return region_consistency_loss._loss(
        data_Fuse, data_VIS, data_IR, label_map, signatures, valid_mask)