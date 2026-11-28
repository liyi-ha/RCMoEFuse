"""
Region-Aware Adaptive Fusion Module
====================================

For:  MMIF-CDDFuse + SAM2 实验框架
Date: 2026

Modules:
    signature.py  - Module B: 模态互补性签名(已实现 )
    router.py     - Module C: K=3 规则路由(已实现 )
    experts.py    - Module D: K=3 轻量专家(已实现 )
    boundary.py   - Module E: 边界灰度平衡(论文三再做,不在论文一)
"""

from .signature import (
    # 维度常量
    SIGNATURE_DIM,
    SIGNATURE_NAMES,
    # numpy API
    compute_signature,
    compute_all_signatures,
    # torch API
    SignatureExtractor,
    compute_feature_diff_torch,
    # K=3 路由辅助
    ROUTER_DIMS_K3,
    ROUTE_CLASSES_K3,
    extract_routing_features_k3,
    signature_summary_stats,
    # 可视化
    visualize_signatures,
)

from .router import (
    # 类别常量
    CLASS_SIMILAR,
    CLASS_IR_DOMINANT,
    CLASS_VIS_DOMINANT,
    NUM_CLASSES,
    CLASS_NAMES,
    # 主类
    K3Router,
    RouterThresholds,
    RouteDecision,
    # 校准工具
    calibrate_from_dataset,
)

from .experts import (
    # 专家类
    ExpertSimilar,
    ExpertIRDominant,
    ExpertVISDominant,
    # 工厂 & 装配
    build_experts,
    fuse_regions,
    fuse_regions_soft,
)

__all__ = [
    # signature
    'SIGNATURE_DIM',
    'SIGNATURE_NAMES',
    'compute_signature',
    'compute_all_signatures',
    'SignatureExtractor',
    'compute_feature_diff_torch',
    'ROUTER_DIMS_K3',
    'ROUTE_CLASSES_K3',
    'extract_routing_features_k3',
    'signature_summary_stats',
    'visualize_signatures',
    # router
    'CLASS_SIMILAR',
    'CLASS_IR_DOMINANT',
    'CLASS_VIS_DOMINANT',
    'NUM_CLASSES',
    'CLASS_NAMES',
    'K3Router',
    'RouterThresholds',
    'RouteDecision',
    'calibrate_from_dataset',
    # experts
    'ExpertSimilar',
    'ExpertIRDominant',
    'ExpertVISDominant',
    'build_experts',
    'fuse_regions',
    'fuse_regions_soft',
]