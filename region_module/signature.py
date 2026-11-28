# -*- coding: utf-8 -*-
"""
Module B: Modality Complementarity Signature
============================================

对每个由 label_map 定义的区域,计算一个 5 维向量,描述该区域的红外-可见光信息关系。

5 个维度:
    [0] s_ir_salience  - IR 热显著性(该区域红外信号有多突出)
    [1] s_vis_detail   - VIS 纹理密度(可见光细节多不多)
    [2] s_vis_illum    - VIS 光照质量(是否过暗/过曝)
    [3] s_mi           - 跨模态互信息(两模态信息冗余度)
    [4] s_diff         - 跨模态特征差异(两模态互补强度)

所有维度归一化到 [0, 1]。

用法 1 - numpy 单区域(调试):
    from region_module.signature import compute_signature
    sig = compute_signature(label_map, region_id=1, I_IR=ir, I_VIS=vis)

用法 2 - numpy 整图所有区域(预计算/可视化):
    from region_module.signature import compute_all_signatures
    sigs = compute_all_signatures(label_map, I_IR, I_VIS)
    # sigs.shape == (N_regions, 5)

用法 3 - torch 训练循环:
    from region_module.signature import SignatureExtractor
    extractor = SignatureExtractor()
    sigs, valid_mask = extractor(I_IR, I_VIS, label_map, F_IR, F_VIS)

用法 4 - 论文一 K=3 路由(只用 3 维子向量):
    from region_module.signature import extract_routing_features_k3
    routing_feat = extract_routing_features_k3(sigs)  # (N, 3)

直接运行做自检:
    python signature.py                                  # 合成图自检
    python signature.py --vis a.png --ir b.png --mask c.npz   # 真实图测试

设计说明(配合论文一):
    完整 5 维签名始终计算,这是方法论完整性的体现。
    论文一只使用其中 3 维(ir_salience / vis_detail / mi)做 K=3 路由,
    剩余 2 维(vis_illum / diff)用于:
        - 论文里展示完整签名分布的 figure(强化可解释性)
        - 论文二做 K=5 扩展时复用,无需重新设计
"""

import argparse
from typing import Optional, Tuple, List

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

SIGNATURE_DIM = 5

SIGNATURE_NAMES = [
    'ir_salience',
    'vis_detail',
    'vis_illum',
    'mi',
    'diff',
]


# ============================================================
# 各维度的计算函数(numpy,纯函数)
# ============================================================

def _dim_ir_salience(I_IR, mask, global_mean, global_std):
    """
    IR 热显著性:该区域与全局相比的偏离 + 局部变化

    高值含义:这块区域在红外图中是显眼的(可能是热源或冷源)
    适合策略:倾向红外主导
    """
    if mask.sum() < 16:
        return 0.0
    local = I_IR[mask].astype(np.float32)

    # 偏离全局的程度(双向都算,热目标与冷目标都显眼)
    z = abs(local.mean() - global_mean) / (global_std + 1e-6)
    dev_score = np.tanh(z / 2.0)

    # 区域内变化(纯均匀区不算显著,有起伏才算)
    var_score = np.tanh(local.std() / (global_std + 1e-6))

    return float(0.7 * dev_score + 0.3 * var_score)


def _dim_vis_detail(grad_mag, mask, global_grad_mean, global_grad_std):
    """
    VIS 纹理密度:梯度幅值的相对强度

    高值含义:该区域在可见光中纹理丰富
    适合策略:倾向可见光主导
    """
    if mask.sum() < 16:
        return 0.0
    local = grad_mag[mask].mean()
    z = (local - global_grad_mean) / (global_grad_std + 1e-6)
    return float(1.0 / (1.0 + np.exp(-z)))  # sigmoid


def _dim_vis_illum(I_VIS_gray, mask):
    """
    VIS 光照质量:亮度居中且不过于平坦 → 高分

    低值含义:该区域过暗或过曝,可见光不可靠
    适合策略:倾向红外增强
    """
    if mask.sum() < 16:
        return 0.0
    local = I_VIS_gray[mask].astype(np.float32) / 255.0

    # 三角函数峰值在 0.5
    bright_q = max(0.0, 1.0 - 2.0 * abs(local.mean() - 0.5))

    # 平坦区域降权(全黑/全白的标准差≈0)
    var_factor = float(np.tanh(local.std() * 10.0))

    return float(bright_q * (0.6 + 0.4 * var_factor))


def _dim_mutual_info(I_IR, I_VIS_gray, mask, bins=32):
    """
    跨模态互信息:基于直方图的归一化 MI

    高值含义:两模态在该区域信息高度冗余(看到类似的东西)
    适合策略:简单加权平均即可
    """
    if mask.sum() < 64:
        return 0.5  # 太小,默认中性

    ir_q = (I_IR[mask].astype(np.float32) / 256.0 * bins).astype(np.int32)
    vis_q = (I_VIS_gray[mask].astype(np.float32) / 256.0 * bins).astype(np.int32)
    ir_q = np.clip(ir_q, 0, bins - 1)
    vis_q = np.clip(vis_q, 0, bins - 1)

    # 联合直方图
    joint = np.zeros((bins, bins), dtype=np.float64)
    np.add.at(joint, (ir_q, vis_q), 1.0)
    joint = joint / (joint.sum() + 1e-10)

    # 边缘分布
    p_ir = joint.sum(axis=1)
    p_vis = joint.sum(axis=0)

    def _entropy(p):
        p = p[p > 1e-10]
        return -np.sum(p * np.log2(p))

    H_ir = _entropy(p_ir)
    H_vis = _entropy(p_vis)
    H_joint = _entropy(joint.flatten())

    mi = H_ir + H_vis - H_joint
    # 用 min(H_ir, H_vis) 归一化 → 严格 [0, 1]
    norm = min(H_ir, H_vis)
    if norm < 1e-6:
        # 至少一方近乎常数:无法计算 MI。
        # 物理上:两边都常数 → 完全冗余(相似);仅一边常数 → 信息不互补,仍视为相似。
        # 因此返回较高值更符合"相似区"语义。
        return 1.0
    return float(np.clip(mi / norm, 0.0, 1.0))


def _dim_feature_diff(I_IR, I_VIS_gray, mask, F_IR=None, F_VIS=None):
    """
    跨模态特征差异:特征空间余弦距离(若有编码器特征),否则退化到像素级结构相似性

    高值含义:两模态在该区域差异显著(互补强)
    适合策略:深度网络融合
    """
    if mask.sum() < 16:
        return 0.5

    if F_IR is not None and F_VIS is not None:
        # 编码器特征:区域内均值池化后求余弦距离
        # F_IR, F_VIS 假定为 (C, H, W) 且已与 I_IR 同分辨率
        f_ir = F_IR[:, mask].mean(axis=1)
        f_vis = F_VIS[:, mask].mean(axis=1)
        cos = np.dot(f_ir, f_vis) / (
                (np.linalg.norm(f_ir) + 1e-6) * (np.linalg.norm(f_vis) + 1e-6)
        )
        # cos ∈ [-1, 1] → 距离 ∈ [0, 1]
        return float((1.0 - cos) / 2.0)
    else:
        # 退化方案:去均值后的像素相关性
        ir_n = I_IR[mask].astype(np.float32) / 255.0
        vis_n = I_VIS_gray[mask].astype(np.float32) / 255.0
        ir_c = ir_n - ir_n.mean()
        vis_c = vis_n - vis_n.mean()
        denom = (ir_c.std() + 1e-6) * (vis_c.std() + 1e-6)
        corr = float(np.mean(ir_c * vis_c) / denom)
        corr = np.clip(corr, -1.0, 1.0)
        return float((1.0 - corr) / 2.0)


# ============================================================
# 内部辅助:一次性计算整图的预备数据
# ============================================================

def _prepare_image_stats(I_IR, I_VIS):
    """计算只与整图相关的量,避免在每个区域上重复算"""
    if I_VIS.ndim == 3:
        I_VIS_gray = cv2.cvtColor(I_VIS, cv2.COLOR_RGB2GRAY)
    else:
        I_VIS_gray = I_VIS

    gx = cv2.Sobel(I_VIS_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(I_VIS_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    return {
        'I_VIS_gray': I_VIS_gray,
        'grad_mag': grad_mag,
        'global_ir_mean': float(I_IR.mean()),
        'global_ir_std': float(I_IR.std()),
        'global_grad_mean': float(grad_mag.mean()),
        'global_grad_std': float(grad_mag.std()),
    }


# ============================================================
# 公开 API:numpy 版本
# ============================================================

def compute_signature(
        label_map: np.ndarray,
        region_id: int,
        I_IR: np.ndarray,
        I_VIS: np.ndarray,
        F_IR: Optional[np.ndarray] = None,
        F_VIS: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    单区域签名(适合调试)

    Args:
        label_map: (H, W) int 数组,区域 ID 从 1 开始
        region_id: 要计算的区域 ID
        I_IR:      (H, W) uint8 红外图
        I_VIS:     (H, W, 3) uint8 RGB 可见光图(或灰度)
        F_IR:      可选 (C, H, W) float32 编码器特征
        F_VIS:     可选 (C, H, W) float32 编码器特征

    Returns:
        signature: (5,) float32,各维 ∈ [0, 1]
    """
    assert I_IR.ndim == 2, "I_IR must be (H, W)"
    assert I_IR.shape == label_map.shape, \
        f"shape mismatch: IR {I_IR.shape} vs label {label_map.shape}"

    stats = _prepare_image_stats(I_IR, I_VIS)
    mask = (label_map == region_id)

    if mask.sum() == 0:
        return np.zeros(SIGNATURE_DIM, dtype=np.float32)

    return np.array([
        _dim_ir_salience(I_IR, mask, stats['global_ir_mean'], stats['global_ir_std']),
        _dim_vis_detail(stats['grad_mag'], mask, stats['global_grad_mean'], stats['global_grad_std']),
        _dim_vis_illum(stats['I_VIS_gray'], mask),
        _dim_mutual_info(I_IR, stats['I_VIS_gray'], mask),
        _dim_feature_diff(I_IR, stats['I_VIS_gray'], mask, F_IR, F_VIS),
    ], dtype=np.float32)


def compute_all_signatures(
        label_map: np.ndarray,
        I_IR: np.ndarray,
        I_VIS: np.ndarray,
        F_IR: Optional[np.ndarray] = None,
        F_VIS: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    整图所有区域的签名(预计算/可视化用,比循环单区域版本快很多)

    Returns:
        sigs: (N_regions, 5) float32,行 i 对应 region_id = i+1
    """
    num_regions = int(label_map.max())
    if num_regions == 0:
        return np.zeros((0, SIGNATURE_DIM), dtype=np.float32)

    stats = _prepare_image_stats(I_IR, I_VIS)
    sigs = np.zeros((num_regions, SIGNATURE_DIM), dtype=np.float32)

    for rid in range(1, num_regions + 1):
        mask = (label_map == rid)
        if mask.sum() == 0:
            continue  # 中间编号缺失,留 0
        sigs[rid - 1, 0] = _dim_ir_salience(
            I_IR, mask, stats['global_ir_mean'], stats['global_ir_std'])
        sigs[rid - 1, 1] = _dim_vis_detail(
            stats['grad_mag'], mask, stats['global_grad_mean'], stats['global_grad_std'])
        sigs[rid - 1, 2] = _dim_vis_illum(stats['I_VIS_gray'], mask)
        sigs[rid - 1, 3] = _dim_mutual_info(I_IR, stats['I_VIS_gray'], mask)
        sigs[rid - 1, 4] = _dim_feature_diff(
            I_IR, stats['I_VIS_gray'], mask, F_IR, F_VIS)

    return sigs


# ============================================================
# Torch 包装(训练循环用)
# ============================================================

class SignatureExtractor(nn.Module):
    """
    在训练循环中按 batch 计算签名。

    注意:内部还是 numpy 实现(梯度/直方图操作在 numpy 里更简单),
    在 batch 边界做 torch ? numpy 转换。这部分计算不需要反传梯度
    (签名是描述区域属性的"特征",不是可学习参数)。

    若希望 s_diff 项对编码器特征可导,使用 compute_feature_diff_torch。
    """

    def forward(
            self,
            I_IR: torch.Tensor,  # (B, 1, H, W) 或 (B, H, W),值域 [0, 1]
            I_VIS: torch.Tensor,  # (B, 3, H, W),值域 [0, 1]
            label_map: torch.Tensor,  # (B, H, W) int
            F_IR: Optional[torch.Tensor] = None,  # (B, C, H', W')
            F_VIS: Optional[torch.Tensor] = None,  # (B, C, H', W')
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            signatures: (B, max_N, 5) float,不足 max_N 的部分补 0
            valid_mask: (B, max_N) bool,True 表示该位置是有效区域
        """
        B = I_IR.shape[0]
        device = I_IR.device

        # torch → numpy
        if I_IR.dim() == 4:
            I_IR_np = (I_IR[:, 0].detach().cpu().numpy() * 255).astype(np.uint8)
        else:
            I_IR_np = (I_IR.detach().cpu().numpy() * 255).astype(np.uint8)
        I_VIS_np = (I_VIS.detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
        label_np = label_map.detach().cpu().numpy().astype(np.int32)

        # 特征对齐到图像分辨率
        F_IR_np = F_VIS_np = None
        if F_IR is not None and F_VIS is not None:
            H, W = I_IR_np.shape[-2:]
            F_IR_up = F.interpolate(F_IR, size=(H, W), mode='bilinear', align_corners=False)
            F_VIS_up = F.interpolate(F_VIS, size=(H, W), mode='bilinear', align_corners=False)
            F_IR_np = F_IR_up.detach().cpu().numpy()
            F_VIS_np = F_VIS_up.detach().cpu().numpy()

        # 逐图计算
        all_sigs = []
        max_N = 1
        for b in range(B):
            f_ir_b = F_IR_np[b] if F_IR_np is not None else None
            f_vis_b = F_VIS_np[b] if F_VIS_np is not None else None
            sig_b = compute_all_signatures(
                label_np[b], I_IR_np[b], I_VIS_np[b], f_ir_b, f_vis_b)
            all_sigs.append(sig_b)
            max_N = max(max_N, sig_b.shape[0])

        # padding 到统一长度
        sigs_pad = np.zeros((B, max_N, SIGNATURE_DIM), dtype=np.float32)
        valid = np.zeros((B, max_N), dtype=bool)
        for b, sig_b in enumerate(all_sigs):
            n = sig_b.shape[0]
            sigs_pad[b, :n] = sig_b
            valid[b, :n] = True

        return (
            torch.from_numpy(sigs_pad).to(device),
            torch.from_numpy(valid).to(device),
        )


def compute_feature_diff_torch(F_IR, F_VIS, label_map, num_regions):
    """
    s_diff 维度的可微版本(用于端到端训练)

    Args:
        F_IR, F_VIS: (B, C, H, W) 编码器特征
        label_map:   (B, H, W) int,需要先 interpolate 到 F 的分辨率
        num_regions: (B,) 各样本的区域数

    Returns:
        diffs: (B, max_N) float
    """
    B, C, H, W = F_IR.shape
    max_N = int(num_regions.max().item())
    diffs = torch.zeros(B, max_N, device=F_IR.device)

    # 将 label_map 下采样到特征分辨率(nearest 保持类别)
    label_lr = F.interpolate(
        label_map.unsqueeze(1).float(), size=(H, W), mode='nearest'
    ).long().squeeze(1)

    for b in range(B):
        for rid in range(1, num_regions[b].item() + 1):
            m = (label_lr[b] == rid)  # (H, W)
            if m.sum() < 4:
                continue
            f_ir = F_IR[b][:, m].mean(dim=1)  # (C,)
            f_vis = F_VIS[b][:, m].mean(dim=1)
            cos = F.cosine_similarity(f_ir.unsqueeze(0), f_vis.unsqueeze(0), dim=1)
            diffs[b, rid - 1] = (1.0 - cos.squeeze()) / 2.0

    return diffs


# ============================================================
# K=3 路由辅助(配合论文一)
# ============================================================

# 论文一只使用以下 3 个维度做路由决策
ROUTER_DIMS_K3 = {
    'ir_salience': 0,
    'vis_detail': 1,
    'mi': 3,
}

# K=3 的类别定义
ROUTE_CLASSES_K3 = {
    0: 'similar',  # MI 高 → 简单加权
    1: 'ir_dominant',  # IR_sal 高且 MI 低 → IR 主导
    2: 'vis_dominant',  # VIS_det 高且 IR_sal 低 → VIS 主导
}


def extract_routing_features_k3(signatures: np.ndarray) -> np.ndarray:
    """
    从 5 维签名中提取论文一用于 K=3 路由的 3 维子向量。

    Args:
        signatures: (N, 5) 完整签名,或单条 (5,)

    Returns:
        routing_feats: (N, 3) 子向量 [ir_salience, vis_detail, mi]
    """
    if signatures.ndim == 1:
        signatures = signatures[None]
    idx = [ROUTER_DIMS_K3['ir_salience'],
           ROUTER_DIMS_K3['vis_detail'],
           ROUTER_DIMS_K3['mi']]
    return signatures[:, idx]


def signature_summary_stats(all_signatures_list: List[np.ndarray]) -> dict:
    """
    对一批图像的所有签名做统计,用于自动确定路由阈值(避免手工调参)。

    Args:
        all_signatures_list: List[(N_i, 5)] 每张图的签名集合

    Returns:
        stats: dict,每个维度的分位数与均值/方差
    """
    if len(all_signatures_list) == 0:
        return {}

    valid_sigs = [s for s in all_signatures_list if s.size > 0]
    if not valid_sigs:
        return {}

    all_sigs = np.concatenate(valid_sigs, axis=0)  # (sum_N, 5)

    stats = {}
    for i, name in enumerate(SIGNATURE_NAMES):
        col = all_sigs[:, i]
        stats[name] = {
            'mean': float(col.mean()),
            'std': float(col.std()),
            'p10': float(np.percentile(col, 10)),
            'p25': float(np.percentile(col, 25)),
            'p50': float(np.percentile(col, 50)),
            'p75': float(np.percentile(col, 75)),
            'p90': float(np.percentile(col, 90)),
        }
    stats['_n_regions_total'] = int(all_sigs.shape[0])
    return stats


# ============================================================
# 可视化辅助
# ============================================================

def visualize_signatures(label_map, signatures, I_VIS=None, save_path=None):
    """
    画三联图:区域分布 | 原图 | 签名条形图
    """
    import matplotlib.pyplot as plt

    num_regions = signatures.shape[0]
    if I_VIS is not None:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 区域图
    axes[0].imshow(label_map, cmap='tab20', vmin=0, vmax=20)
    axes[0].set_title(f'Regions ({num_regions} total)')
    axes[0].axis('off')

    idx = 1
    if I_VIS is not None:
        axes[idx].imshow(I_VIS)
        axes[idx].set_title('Visible')
        axes[idx].axis('off')
        idx += 1

    # 签名条形图
    x = np.arange(SIGNATURE_DIM)
    width = 0.8 / max(num_regions, 1)
    cmap = plt.cm.tab20
    for i in range(num_regions):
        axes[idx].bar(
            x + i * width, signatures[i], width,
            color=cmap((i + 1) / 20.0), label=f'R{i + 1}', edgecolor='black', linewidth=0.3)
    axes[idx].set_xticks(x + width * num_regions / 2)
    axes[idx].set_xticklabels(SIGNATURE_NAMES, rotation=30)
    axes[idx].set_ylabel('Score')
    axes[idx].set_ylim(0, 1.05)
    axes[idx].set_title('Modality complementarity signatures')
    axes[idx].legend(loc='upper right', fontsize=7, ncol=2, framealpha=0.85)
    axes[idx].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=80, bbox_inches='tight')
        plt.close()
        print(f"[saved] {save_path}")
    else:
        plt.show()


# ============================================================
# 自检
# ============================================================

def _self_test():
    """合成图自检:构造已知特性的 4 类区域,验证签名能否区分"""
    H, W = 240, 320

    # 给整图叠加轻微噪声,避免完全平坦区导致 MI 触发边界分支
    rng = np.random.default_rng(0)
    I_IR = (100 + rng.normal(0, 5, (H, W))).clip(0, 255).astype(np.uint8)
    I_VIS = np.full((H, W, 3), 130, dtype=np.uint8)
    I_VIS = (I_VIS + rng.normal(0, 5, (H, W, 3))).clip(0, 255).astype(np.uint8)
    label_map = np.zeros((H, W), dtype=np.int32)

    # R1: 热目标(IR 突出,VIS 不显著)
    I_IR[40:100, 40:100] = 220 + rng.normal(0, 5, (60, 60)).astype(np.int16)
    I_VIS[40:100, 40:100] = 105
    label_map[40:100, 40:100] = 1

    # R2: 纹理区(VIS 细节多,IR 平坦)
    y, x = np.meshgrid(np.arange(60), np.arange(100), indexing='ij')
    pattern = (((x + y * 2) % 8 < 4) * 180 + 40).astype(np.uint8)
    I_VIS[40:100, 140:240] = pattern[:, :, None]
    label_map[40:100, 140:240] = 2

    # R3: 暗光区(VIS 过暗,IR 正常)
    I_VIS[140:200, 40:140] = 15
    I_IR[140:200, 40:140] = 135 + rng.normal(0, 5, (60, 100)).astype(np.int16).clip(-50, 50)
    label_map[140:200, 40:140] = 3

    # R4: 两模态高度相关(同步起伏)
    sync_pat = (rng.normal(0, 20, (60, 100))).astype(np.int16)
    I_IR[140:200, 180:280] = np.clip(110 + sync_pat, 0, 255).astype(np.uint8)
    I_VIS[140:200, 180:280] = np.clip(135 + sync_pat[:, :, None], 0, 255).astype(np.uint8)
    label_map[140:200, 180:280] = 4

    # 剩余 = R5(背景,带噪)
    label_map[label_map == 0] = 5

    sigs = compute_all_signatures(label_map, I_IR, I_VIS)

    expected = ['Hot target', 'Textured', 'Dark', 'Similar', 'Background']

    print("\n=== 签名自检结果 ===\n")
    header = f"{'区域':<14}" + "".join(f"{n:>11}" for n in SIGNATURE_NAMES)
    print(header)
    print("-" * len(header))
    for i in range(sigs.shape[0]):
        row = sigs[i]
        line = f"{expected[i]:<14}" + "".join(f"{v:>11.3f}" for v in row)
        print(line)

    # 健全性检查(5 维签名整体)
    checks = [
        ("R1 热目标 → IR_sal 应高", sigs[0, 0] > 0.5),
        ("R2 纹理区 → VIS_det 应高", sigs[1, 1] > 0.5),
        ("R3 暗光区 → VIS_ill 应低", sigs[2, 2] < 0.3),
        ("R4 相似区 → MI 应较高", sigs[3, 3] > 0.3),
        ("R1 vs R4 → IR_sal 应明显有别", sigs[0, 0] > sigs[3, 0] + 0.2),
    ]
    print("\n=== 健全性检查 ===")
    all_ok = True
    for desc, ok in checks:
        mark = "?" if ok else "? 不通过"
        print(f"  {mark}  {desc}")
        all_ok = all_ok and ok

    # 顺便测一下 K=3 路由辅助函数
    print("\n=== K=3 路由特征提取测试 ===")
    routing = extract_routing_features_k3(sigs)
    print(f"  原签名 shape: {sigs.shape}, 路由特征 shape: {routing.shape}")
    print(f"  路由特征 (ir_sal, vis_det, mi):")
    for i, name in enumerate(expected):
        print(f"    {name:<14}: {routing[i]}")
    k3_ok = routing.shape == (sigs.shape[0], 3)
    print(f"  {'?' if k3_ok else '?'}  shape 检查")
    all_ok = all_ok and k3_ok

    return sigs, label_map, I_IR, I_VIS, all_ok


def _test_on_real_pair(vis_path, ir_path, mask_path, save_dir='./sig_test'):
    """对真实的一对图测试"""
    import os
    os.makedirs(save_dir, exist_ok=True)

    I_VIS = cv2.cvtColor(cv2.imread(vis_path), cv2.COLOR_BGR2RGB)
    I_IR = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
    label_map = np.load(mask_path)['label_map']

    print(f"[Info] 图像 {I_IR.shape},区域数 {label_map.max()}")

    sigs = compute_all_signatures(label_map, I_IR, I_VIS)

    print(f"\n=== 签名结果(共 {sigs.shape[0]} 个区域)===\n")
    header = f"{'Region':<10}" + "".join(f"{n:>11}" for n in SIGNATURE_NAMES)
    print(header)
    print("-" * len(header))
    for i in range(sigs.shape[0]):
        row = sigs[i]
        line = f"R{i + 1:<9}" + "".join(f"{v:>11.3f}" for v in row)
        print(line)

    # K=3 路由特征
    routing = extract_routing_features_k3(sigs)
    print(f"\n=== K=3 路由特征(ir_sal, vis_det, mi)===")
    for i in range(routing.shape[0]):
        print(f"  R{i + 1}: {routing[i]}")

    # 保存可视化
    name = os.path.splitext(os.path.basename(vis_path))[0]
    save_path = os.path.join(save_dir, f'{name}_sig.png')
    visualize_signatures(label_map, sigs, I_VIS=I_VIS, save_path=save_path)

    # 同时存 npy 方便后续分析
    np.save(os.path.join(save_dir, f'{name}_sig.npy'), sigs)

    return sigs


# ============================================================
# CLI
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--vis', type=str, default=None,
                        help='可见光图路径(测试真实图时用)')
    parser.add_argument('--ir', type=str, default=None,
                        help='红外图路径')
    parser.add_argument('--mask', type=str, default=None,
                        help='预计算的 .npz mask 路径')
    parser.add_argument('--save_dir', type=str, default='./sig_test')
    args = parser.parse_args()

    if args.vis and args.ir and args.mask:
        _test_on_real_pair(args.vis, args.ir, args.mask, args.save_dir)
    else:
        # 默认跑自检
        sigs, label_map, I_IR, I_VIS, ok = _self_test()
        try:
            visualize_signatures(label_map, sigs, I_VIS=I_VIS,
                                 save_path='./signature_self_test.png')
        except Exception as e:
            print(f"[Warn] 可视化失败(可能未装 matplotlib): {e}")

        if ok:
            print("\n 自检全部通过,模块B 可用")
        else:
            print("\n 部分检查未通过,请检查阈值或维度设计")