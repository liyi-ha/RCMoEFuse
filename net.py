"""RCMoEFuse region-level fusion and luminance postprocessing."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cddfuse.net import DetailFeatureExtraction, Restormer_Decoder, Restormer_Encoder


class RegionAwareFuseLayerV2(nn.Module):
    """
    论文二:K=5 可学习路由的区域感知融合层。

    与论文一 RegionAwareFuseLayer 的区别:

        论文一(K=3 规则):
            签名 → 规则路由 → 整数类别 → 硬装配
            (路由器无可学习参数)

        论文二(K=5 可学习):
            签名 → MLP路由 → 软权重(5维) → 软装配
            (路由器有可学习参数,端到端训练)

    用法(train.py 中):
        layer = RegionAwareFuseLayerV2(dim=64)
        layer.set_tau(current_tau)   # 训练循环里每个 epoch 调用

        fused, aux = layer(
            F_V_base, F_I_base,
            label_map=label_map,
            data_VIS=data_VIS, data_IR=data_IR,
        )

        # aux 包含:
        #   - signatures: (B, max_N, 5)
        #   - soft_weights: (B, max_N, 5) 路由的软权重(用于辅助损失)
        #   - logits: (B, max_N, 5) 原始 logits
        #   - valid_mask: (B, max_N) bool

    依赖:
        - region_module/signature.py: SignatureExtractor(论文一已有)
        - region_module/router.py: K5LearnableRouter(论文二新增)
        - region_module/experts.py: build_experts_k5, fuse_regions_soft_k5(论文二新增)
    """

    def __init__(
            self,
            dim: int = 64,
            expert_beta: float = 0.5,
            tau_init: float = 1.0,
            router_hidden_dim: int = 32,
            router_dropout: float = 0.1,
    ):
        super().__init__()

        # 导入论文二的模块
        from region_module.signature import SignatureExtractor
        from region_module.router import K5LearnableRouter
        from region_module.experts import build_experts_k5

        # 5 维签名提取器(同论文一)
        self.sig_extractor = SignatureExtractor()

        # ★ K5 可学习路由器
        self.router = K5LearnableRouter(
            signature_dim=5,
            hidden_dim=router_hidden_dim,
            num_classes=5,
            dropout=router_dropout,
        )

        # ★ 5 个专家(论文一的 3 个 + 论文二新增的 2 个)
        self.experts = build_experts_k5(dim=dim, beta=expert_beta)

       # 温度(由训练循环外部更新)
        self.tau = tau_init

        # ★ 推理软路由开关:False=原硬路由(默认,不影响已有结果); True=软路由
        self.inference_soft = False
        self.multilabel = False

    def set_tau(self, tau: float):
        """训练循环每个 epoch 调用一次,更新 Gumbel-Softmax 温度"""
        self.tau = tau

    def forward(
            self,
            feature_V_B: torch.Tensor,  # (B, C, H, W)
            feature_I_B: torch.Tensor,  # (B, C, H, W)
            label_map: torch.Tensor = None,  # (B, H_img, W_img) int
            data_VIS: torch.Tensor = None,
            data_IR: torch.Tensor = None,
    ):
        """
        Returns:
            fused_feature: (B, C, H, W)
            aux_info: dict 包含 signatures / soft_weights / logits / valid_mask
        """
        from region_module.experts import fuse_regions_soft_k5

        B, C, H_f, W_f = feature_V_B.shape

        # ===== 兜底:无 label_map 时,直接用 similar 专家(class 0)处理 =====
        if label_map is None or data_VIS is None or data_IR is None:
            fused = self.experts[0](feature_I_B, feature_V_B)
            return fused, {}

        # ===== 步骤 1: 把 label_map 下采样到特征分辨率 =====
        if label_map.dim() == 3:
            label_map_input = label_map.unsqueeze(1).float()
        else:
            label_map_input = label_map.float()
        label_lr = F.interpolate(
            label_map_input, size=(H_f, W_f), mode='nearest'
        ).long().squeeze(1)

        # ===== 步骤 2: 计算 5 维签名 =====
        if data_VIS.shape[1] == 1:
            data_VIS_3ch = data_VIS.repeat(1, 3, 1, 1)
        else:
            data_VIS_3ch = data_VIS

        signatures, valid_mask = self.sig_extractor(
            data_IR, data_VIS_3ch,
            label_map if label_map.dim() == 3 else label_map.squeeze(1),
            F_IR=None, F_VIS=None,
        )  # signatures: (B, max_N, 5), valid_mask: (B, max_N) bool

# ===== 步骤 3: K5 可学习路由 =====
        # 训练: 始终软(Gumbel可反传)
        # 推理: inference_soft=False 用硬路由(argmax,原行为);
        #       inference_soft=True 用软路由(softmax,五专家加权)
        if self.multilabel and getattr(self, 'adaptive_k', False):
            from region_module.router import route_multilabel_adaptive
            soft_weights, logits, k_used = route_multilabel_adaptive(
                self.router, signatures, valid_mask,
                tau=self.tau, hard=(not self.training),
                energy_thresh=getattr(self,'energy_thresh',0.80),
                k_min=getattr(self,'k_min',1), k_max=getattr(self,'k_max',3))
        elif self.multilabel:
            from region_module.router import route_multilabel
            soft_weights, logits = route_multilabel(
                self.router, signatures, valid_mask,
                tau=self.tau, hard=(not self.training),
                topk=2, memb_thresh=0.30)
        else:
            use_hard = (not self.training) and (not self.inference_soft)
            soft_weights, logits = self.router(
                signatures, valid_mask, tau=self.tau, hard=use_hard)
        # soft_weights: (B, max_N, 5)

        # ===== 步骤 4: 软装配 =====
        if self.multilabel:
            from region_module.experts import fuse_regions_multilabel_vec
            fused = fuse_regions_multilabel_vec(
                feature_I_B, feature_V_B, label_lr,
                soft_weights, self.experts, valid_mask)
        else:
            fused = fuse_regions_soft_k5(
                F_IR=feature_I_B, F_VIS=feature_V_B, label_map=label_lr,
                region_soft_weights=soft_weights, experts=self.experts,
                valid_mask=valid_mask)

        aux_info = {
            'signatures': signatures,
            'soft_weights': soft_weights,
            'logits': logits,
            'valid_mask': valid_mask,
            'label_lr': label_lr,
            'tau': self.tau,
        }
        return fused, aux_info


def highlight_protection(fused, ir, vis, threshold=0.9):
    """
    Args:
        fused:     融合输出, (B, 1, H, W) 或 (1, H, W), in [0, 1]
        ir:        红外输入, 同上
        vis:       可见光输入(Y 通道), 同上
        threshold: normalized luminance threshold, default 0.9.
    Returns:
        protected:  highlight cap 的融合输出, 同 shape
    """
    both_bright = (ir > threshold) & (vis > threshold)
    cap = torch.maximum(ir, vis)
    protected = torch.where(both_bright, torch.minimum(fused, cap), fused)
    return protected
