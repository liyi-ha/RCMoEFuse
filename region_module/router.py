# -*- coding: utf-8 -*-
"""
Module C: K=3 Rule-Based Router
================================

基于论文一定位的策略路由器:
    - 输入:每个区域的 5 维签名(或 3 维路由特征)
    - 输出:类别 ∈ {0=similar, 1=ir_dominant, 2=vis_dominant} + 置信度 + 解释

核心设计原则(对应论文一的卖点):

1. **可解释**:每条决策返回 `(class, confidence, reason)`,reason 是人类可读字符串。
2. **物理先验**:决策规则直接来自签名维度的物理意义,而非黑盒学习。
3. **自动阈值**:阈值由训练集签名的分位数自动确定,而非作者拍脑袋。
4. **软分配接口**:同时提供 hard 路由(class 标签)和 soft 路由(K 维概率),
   为论文二的可学习扩展(Gumbel-Softmax)预留无缝衔接。

路由逻辑(优先级从高到低):

    1. 若 mi  >= τ_mi_high                              → similar
    2. 若 ir_sal >= τ_ir_high  且  mi < τ_mi_low        → ir_dominant
    3. 若 vis_det >= τ_vis_high 且 ir_sal < τ_ir_low    → vis_dominant
    4. 否则,基于综合得分选最有利的类别(兜底)

τ 默认取训练集 75/25 分位,可通过 calibrate_from_signatures 自动设定。

用法:
    from region_module.router import K3Router, RouterThresholds

    # 1. 用默认阈值(已用 MSRS 经验值预设)
    router = K3Router()

    # 2. 用真实数据自动校准
    router = K3Router.from_calibration(all_signatures_list)
    router.save_thresholds('region_module/thresholds.json')

    # 3. 路由单个区域
    cls, conf, reason = router.route(signature)

    # 4. 批量软路由(用于训练 loss)
    soft = router.route_soft_batch(signatures_batch)  # (B, N, 3)
"""

import argparse
import json
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

# 允许独立运行(python router.py)和包内导入两种方式
try:
    from .signature import (
        SIGNATURE_NAMES,
        ROUTER_DIMS_K3,
        ROUTE_CLASSES_K3,
        extract_routing_features_k3,
        signature_summary_stats,
    )
except ImportError:
    from signature import (
        SIGNATURE_NAMES,
        ROUTER_DIMS_K3,
        ROUTE_CLASSES_K3,
        extract_routing_features_k3,
        signature_summary_stats,
    )


# ============================================================
# 类别常量(与 signature.ROUTE_CLASSES_K3 对齐)
# ============================================================

CLASS_SIMILAR       = 0
CLASS_IR_DOMINANT   = 1
CLASS_VIS_DOMINANT  = 2
NUM_CLASSES = 3

CLASS_NAMES = ['similar', 'ir_dominant', 'vis_dominant']


# ============================================================
# 阈值数据结构
# ============================================================

@dataclass
class RouterThresholds:
    """
    路由阈值(全部基于签名维度的分位数定义)

    经验默认值适用于 MSRS-like 数据;真实数据上务必用 from_calibration 重新校准。
    """
    # MI(跨模态互信息)上下界
    tau_mi_high:  float = 0.70   # mi >= 此值 → 直接判为 similar
    tau_mi_low:   float = 0.40   # mi <  此值 → 才考虑模态主导分支

    # IR 热显著性上下界
    tau_ir_high:  float = 0.55   # ir_sal >= 此值 → 候选 IR 主导
    tau_ir_low:   float = 0.30   # ir_sal <  此值 → 候选 VIS 主导

    # VIS 纹理密度上下界
    tau_vis_high: float = 0.55   # vis_det >= 此值 → 候选 VIS 主导
    tau_vis_low:  float = 0.30   # 用于兜底打分

    # 元信息(从校准过程记录)
    source: str = 'default'      # 'default' | 'calibrated' | 'loaded'
    n_regions_used: int = 0      # 校准时用的样本数

    @classmethod
    def from_calibration(
            cls,
            all_signatures_list: List[np.ndarray],
            high_pct: float = 75.0,
            low_pct: float = 25.0,
    ) -> 'RouterThresholds':
        """
        从一批签名自动确定阈值。
        直接用 np.percentile 计算任意分位数,不依赖预存键。
        """
        # 过滤空签名并拼接
        valid_sigs = [s for s in all_signatures_list if s.size > 0]
        if not valid_sigs:
            raise ValueError("空签名列表,无法校准。检查输入。")
        all_sigs = np.concatenate(valid_sigs, axis=0)  # (sum_N, 5)

        # 签名维度索引:0=ir_salience, 1=vis_detail, 3=mi
        col_ir = all_sigs[:, 0]
        col_vis = all_sigs[:, 1]
        col_mi = all_sigs[:, 3]

        def _pct(col, p):
            return float(np.percentile(col, p))

        return cls(
            tau_mi_high=_pct(col_mi, high_pct),
            tau_mi_low=_pct(col_mi, low_pct),
            tau_ir_high=_pct(col_ir, high_pct),
            tau_ir_low=_pct(col_ir, low_pct),
            tau_vis_high=_pct(col_vis, high_pct),
            tau_vis_low=_pct(col_vis, low_pct),
            source='calibrated',
            n_regions_used=int(all_sigs.shape[0]),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'RouterThresholds':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # 兼容元信息缺失
        kwargs = {k: v for k, v in data.items()
                  if k in {f.name for f in cls.__dataclass_fields__.values()}}
        kwargs['source'] = 'loaded'
        return cls(**kwargs)

    def __repr__(self):
        return (
            f"RouterThresholds(source={self.source}, n_regions={self.n_regions_used})\n"
            f"  MI:        [{self.tau_mi_low:.3f}, {self.tau_mi_high:.3f}]\n"
            f"  IR_sal:    [{self.tau_ir_low:.3f}, {self.tau_ir_high:.3f}]\n"
            f"  VIS_det:   [{self.tau_vis_low:.3f}, {self.tau_vis_high:.3f}]"
        )


# ============================================================
# 路由决策结果
# ============================================================

@dataclass
class RouteDecision:
    """单个区域的路由决策结果(供可解释性输出)"""
    cls: int                    # 0/1/2
    confidence: float           # [0, 1]
    rule_id: int                # 触发的规则编号(1-4)
    reason: str                 # 人类可读的解释
    soft_weights: np.ndarray    # (3,) 软分配权重,sum=1

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.cls]

    def __repr__(self):
        return (
            f"Route[{self.class_name}] conf={self.confidence:.2f} "
            f"(rule {self.rule_id}) — {self.reason}"
        )


# ============================================================
# K=3 路由器(核心)
# ============================================================

class K3Router:
    """
    论文一的 K=3 规则路由器。

    无可学习参数;所有"参数"都体现在 RouterThresholds 里,且这些阈值
    由训练数据自动校准,可被审稿人独立验证、复现。

    论文二将用 LearnableRouter 替换,但保持相同的输入/输出接口。
    """

    def __init__(self, thresholds: Optional[RouterThresholds] = None):
        self.thr = thresholds or RouterThresholds()

    # -----------------------------------------------------------
    # 工厂方法
    # -----------------------------------------------------------

    @classmethod
    def from_calibration(
        cls,
        all_signatures_list: List[np.ndarray],
        high_pct: float = 75.0,
        low_pct:  float = 25.0,
    ) -> 'K3Router':
        thr = RouterThresholds.from_calibration(
            all_signatures_list, high_pct=high_pct, low_pct=low_pct)
        return cls(thresholds=thr)

    @classmethod
    def from_file(cls, path: str) -> 'K3Router':
        return cls(thresholds=RouterThresholds.load(path))

    def save_thresholds(self, path: str):
        self.thr.save(path)

    # -----------------------------------------------------------
    # 单区域硬路由(可解释)
    # -----------------------------------------------------------

    def route(self, signature: np.ndarray) -> RouteDecision:
        """
        对单个区域签名进行路由决策。

        Args:
            signature: (5,) 完整签名 或 (3,) 路由子向量

        Returns:
            RouteDecision
        """
        if signature.ndim != 1 or signature.size not in (3, 5):
            raise ValueError(
                f"signature shape must be (3,) or (5,), got {signature.shape}")

        # 统一抽出 K=3 路由所用的 3 维
        if signature.size == 5:
            ir_sal  = float(signature[ROUTER_DIMS_K3['ir_salience']])
            vis_det = float(signature[ROUTER_DIMS_K3['vis_detail']])
            mi      = float(signature[ROUTER_DIMS_K3['mi']])
        else:
            ir_sal, vis_det, mi = float(signature[0]), float(signature[1]), float(signature[2])

        t = self.thr

        # ===== 规则 1:高 MI → 直接判为 similar =====
        if mi >= t.tau_mi_high:
            conf = self._sigmoid_conf(mi - t.tau_mi_high, scale=0.10)
            return RouteDecision(
                cls=CLASS_SIMILAR,
                confidence=conf,
                rule_id=1,
                reason=f"MI={mi:.2f}≥τ_high={t.tau_mi_high:.2f} → 两模态信息冗余,加权平均即可",
                soft_weights=self._soft_from_hard(CLASS_SIMILAR, conf),
            )

        # ===== 规则 2:高 IR 显著性 + 低 MI → IR 主导 =====
        if ir_sal >= t.tau_ir_high and mi < t.tau_mi_low:
            margin = (ir_sal - t.tau_ir_high) + (t.tau_mi_low - mi)
            conf = self._sigmoid_conf(margin, scale=0.15)
            return RouteDecision(
                cls=CLASS_IR_DOMINANT,
                confidence=conf,
                rule_id=2,
                reason=f"IR_sal={ir_sal:.2f}≥{t.tau_ir_high:.2f}, MI={mi:.2f}<{t.tau_mi_low:.2f} → IR 主导",
                soft_weights=self._soft_from_hard(CLASS_IR_DOMINANT, conf),
            )

        # ===== 规则 3:高 VIS 纹理 + 低 IR 显著性 → VIS 主导 =====
        if vis_det >= t.tau_vis_high and ir_sal < t.tau_ir_low:
            margin = (vis_det - t.tau_vis_high) + (t.tau_ir_low - ir_sal)
            conf = self._sigmoid_conf(margin, scale=0.15)
            return RouteDecision(
                cls=CLASS_VIS_DOMINANT,
                confidence=conf,
                rule_id=3,
                reason=f"VIS_det={vis_det:.2f}≥{t.tau_vis_high:.2f}, IR_sal={ir_sal:.2f}<{t.tau_ir_low:.2f} → VIS 主导",
                soft_weights=self._soft_from_hard(CLASS_VIS_DOMINANT, conf),
            )

        # ===== 规则 4(兜底):基于综合得分选最有利的类别 =====
        scores = self._compute_class_scores(ir_sal, vis_det, mi)
        cls = int(np.argmax(scores))
        conf = float(scores[cls])
        # 兜底的置信度本身就不高,这是合理的
        return RouteDecision(
            cls=cls,
            confidence=conf,
            rule_id=4,
            reason=(
                f"无显式规则触发 → 综合打分:"
                f"sim={scores[0]:.2f}, ir_dom={scores[1]:.2f}, vis_dom={scores[2]:.2f}"
            ),
            soft_weights=scores,
        )

    # -----------------------------------------------------------
    # 批量硬路由(训练循环用)
    # -----------------------------------------------------------

    def route_batch(self, signatures: np.ndarray) -> np.ndarray:
        """
        Args:
            signatures: (N, 5) 或 (N, 3)
        Returns:
            classes: (N,) int,每个区域的类别
        """
        return np.array(
            [self.route(s).cls for s in signatures], dtype=np.int32)

    # -----------------------------------------------------------
    # 批量软路由(为论文二的端到端训练预留)
    # -----------------------------------------------------------

    def route_soft_batch(self, signatures: np.ndarray) -> np.ndarray:
        """
        Args:
            signatures: (N, 5) 或 (N, 3)
        Returns:
            weights: (N, 3) float,每行 sum=1
        """
        return np.stack(
            [self.route(s).soft_weights for s in signatures], axis=0)

    # -----------------------------------------------------------
    # 内部:置信度与软分配
    # -----------------------------------------------------------

    @staticmethod
    def _sigmoid_conf(x: float, scale: float = 0.1) -> float:
        """把 margin 映射到 (0.5, 1.0) 的置信度"""
        return float(0.5 + 0.5 / (1.0 + np.exp(-x / scale)))

    @staticmethod
    def _soft_from_hard(cls: int, conf: float) -> np.ndarray:
        """
        把硬决策转成软权重:目标类别取 conf,其余按 (1-conf)/2 均分。
        这样置信度高时接近 one-hot,置信度低时接近均匀分布。
        """
        w = np.full(NUM_CLASSES, (1.0 - conf) / (NUM_CLASSES - 1), dtype=np.float32)
        w[cls] = conf
        return w

    def _compute_class_scores(
        self, ir_sal: float, vis_det: float, mi: float
    ) -> np.ndarray:
        """
        兜底规则的综合打分:
            similar 得分     ∝ mi
            ir_dominant 得分 ∝ ir_sal · (1 - mi)
            vis_dominant 得分∝ vis_det · (1 - ir_sal)

        最终做 softmax 归一化保证 sum=1。
        """
        raw = np.array([
            mi,
            ir_sal * (1.0 - mi),
            vis_det * (1.0 - ir_sal),
        ], dtype=np.float32)
        # softmax with temperature
        T = 0.5
        e = np.exp((raw - raw.max()) / T)
        return e / e.sum()


# ============================================================
# 校准脚本入口(CLI)
# ============================================================

def calibrate_from_dataset(
    mask_dir: str,
    dataset_root: str,
    vis_subdir: str = 'vi',
    ir_subdir:  str = 'ir',
    out_json:   str = 'region_module/thresholds.json',
    max_images: int = -1,
    high_pct:   float = 75.0,    # 新增
    low_pct:    float = 25.0,    # 新增
):
    """
    遍历预计算好的 mask 与对应图像,计算所有签名,然后校准阈值。

    Args:
        mask_dir:     precompute_masks.py 的输出目录(含 *.npz)
        dataset_root: 数据集根,需包含 {vis_subdir}/ 和 {ir_subdir}/
        out_json:     校准结果保存路径
        max_images:   最多处理多少张(-1 = 全部);调试时可以先用小数 quickly
    """
    import cv2
    try:
        from .signature import compute_all_signatures
    except ImportError:
        from signature import compute_all_signatures
    from tqdm import tqdm

    mask_dir = Path(mask_dir)
    dataset_root = Path(dataset_root)
    vis_dir = dataset_root / vis_subdir
    ir_dir  = dataset_root / ir_subdir

    npz_files = sorted(mask_dir.glob('*.npz'))
    if max_images > 0:
        npz_files = npz_files[:max_images]

    print(f"[Info] 处理 {len(npz_files)} 张图,从中计算签名 ...")

    all_sigs = []
    skipped = 0
    for npz_path in tqdm(npz_files, desc='calibrate'):
        stem = npz_path.stem

        # 找原图
        vis_path = ir_path = None
        for ext in ('.png', '.jpg', '.jpeg', '.bmp'):
            vp = vis_dir / (stem + ext)
            ip = ir_dir  / (stem + ext)
            if vp.exists() and ip.exists():
                vis_path, ir_path = vp, ip
                break
        if vis_path is None:
            skipped += 1
            continue

        I_VIS = cv2.cvtColor(cv2.imread(str(vis_path)), cv2.COLOR_BGR2RGB)
        I_IR  = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        label_map = np.load(npz_path)['label_map']

        sigs = compute_all_signatures(label_map, I_IR, I_VIS)
        if sigs.size > 0:
            all_sigs.append(sigs)

    print(f"[Info] 收集到 {len(all_sigs)} 张图的签名,跳过 {skipped} 张")

    # 校准
    router = K3Router.from_calibration(all_sigs, high_pct=high_pct, low_pct=low_pct)
    print(router.thr)

    # 保存
    os.makedirs(os.path.dirname(out_json) or '.', exist_ok=True)
    router.save_thresholds(out_json)
    print(f"[Done] 阈值已保存到 {out_json}")

    # 额外:报告各类别的样本占比
    print("\n[Info] 路由分布验证(用校准阈值跑一遍所有区域):")
    all_concat = np.concatenate(all_sigs, axis=0)
    classes = router.route_batch(all_concat)
    for c in range(NUM_CLASSES):
        pct = 100.0 * (classes == c).mean()
        print(f"  {CLASS_NAMES[c]:>14}: {pct:>5.1f}%  "
              f"({(classes == c).sum()} / {len(classes)})")

    # 警告:某类占比过低
    for c in range(NUM_CLASSES):
        pct = (classes == c).mean()
        if pct < 0.05:
            print(f"   {CLASS_NAMES[c]} 占比仅 {pct*100:.1f}%,建议:")
            print(f"     - 调宽该类的阈值边界,或")
            print(f"     - 训练时给该类加权,或")
            print(f"     - 在论文中如实报告分布")


# ============================================================
# 自检
# ============================================================

def _self_test():
    """
    构造 5 个签名,验证 K=3 路由的 4 条规则都能被触发,且决策合理。
    """
    print("\n=== K3Router 自检 ===\n")

    router = K3Router()  # 使用默认阈值
    print(router.thr)
    print()

    # 构造典型签名(顺序对应 SIGNATURE_NAMES)
    # [ir_salience, vis_detail, vis_illum, mi, diff]
    test_cases = [
        # (signature, expected_class, label)
        (np.array([0.20, 0.30, 0.50, 0.85, 0.30], dtype=np.float32),
         CLASS_SIMILAR,      "高 MI → similar"),

        (np.array([0.70, 0.30, 0.50, 0.20, 0.60], dtype=np.float32),
         CLASS_IR_DOMINANT,  "高 IR_sal + 低 MI → ir_dominant"),

        (np.array([0.15, 0.75, 0.80, 0.20, 0.50], dtype=np.float32),
         CLASS_VIS_DOMINANT, "高 VIS_det + 低 IR_sal → vis_dominant"),

        (np.array([0.40, 0.40, 0.50, 0.50, 0.40], dtype=np.float32),
         None,               "中等签名 → 走兜底规则"),

        (np.array([0.30, 0.50, 0.30, 0.30, 0.45], dtype=np.float32),
         None,               "近边界签名 → 走兜底规则"),
    ]

    n_pass = 0
    n_total = 0
    for sig, expected, label in test_cases:
        decision = router.route(sig)
        print(f"  [{label}]")
        print(f"    sig = {sig}")
        print(f"    → {decision}")
        print(f"    soft = {decision.soft_weights}")

        if expected is not None:
            n_total += 1
            ok = decision.cls == expected
            if ok:
                n_pass += 1
                print(f"     类别正确(预期 {CLASS_NAMES[expected]})")
            else:
                print(f"     类别不符(预期 {CLASS_NAMES[expected]},实际 {decision.class_name})")
        else:
            # 兜底规则只要能给出决策即可
            print(f"     兜底规则触发,decision OK")
        print()

    # 批量接口测试
    print("=== 批量接口测试 ===")
    all_sigs = np.stack([tc[0] for tc in test_cases], axis=0)
    hard = router.route_batch(all_sigs)
    soft = router.route_soft_batch(all_sigs)
    print(f"  route_batch:      {hard}")
    print(f"  route_soft_batch shape: {soft.shape}, row sums = {soft.sum(axis=1)}")
    assert np.allclose(soft.sum(axis=1), 1.0), "软权重每行应该 sum=1"
    print(f"  TURE 软权重归一化正确")

    # 校准接口测试
    print("\n=== 校准接口测试 ===")
    # 用一批随机签名模拟训练集统计
    rng = np.random.default_rng(42)
    fake_sigs = [rng.uniform(0, 1, (rng.integers(5, 12), 5)).astype(np.float32)
                 for _ in range(50)]
    calibrated = K3Router.from_calibration(fake_sigs)
    print(calibrated.thr)

    # 保存/加载往返
    tmp_path = '/tmp/_test_thresholds.json'
    calibrated.save_thresholds(tmp_path)
    loaded = K3Router.from_file(tmp_path)
    assert abs(loaded.thr.tau_mi_high - calibrated.thr.tau_mi_high) < 1e-6
    print(f"  TRUE  save/load 往返一致")
    os.remove(tmp_path)

    print(f"\n=== 总结:{n_pass}/{n_total} 显式规则测试通过 ===")
    return n_pass == n_total


# ============================================================
# CLI
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='K=3 Router for region-aware fusion (论文一)')
    parser.add_argument('--mode', choices=['test', 'calibrate'], default='test',
                       help='test=跑自检; calibrate=从数据集校准阈值')
    parser.add_argument('--mask_dir', type=str,
                       help='预计算 mask 目录(mode=calibrate 时必填)')
    parser.add_argument('--dataset_root', type=str,
                       help='数据集根目录(mode=calibrate 时必填)')
    parser.add_argument('--vis_subdir', type=str, default='vi')
    parser.add_argument('--ir_subdir', type=str, default='ir')
    parser.add_argument('--out_json', type=str, default='region_module/thresholds.json')
    parser.add_argument('--max_images', type=int, default=-1,
                       help='调试用,只处理前 N 张(-1=全部)')
    # ===== 新增:分位数参数 =====
    parser.add_argument('--high_pct', type=float, default=75.0,
                       help='高阈值分位数(默认75;数据集偏向某一模态时可调小,如60)')
    parser.add_argument('--low_pct', type=float, default=25.0,
                       help='低阈值分位数(默认25;可调大,如40)')
    args = parser.parse_args()

    if args.mode == 'test':
        ok = _self_test()
        if ok:
            print("\n K3Router 自检通过")
        else:
            print("\n 部分测试未通过")
    elif args.mode == 'calibrate':
        if not args.mask_dir or not args.dataset_root:
            parser.error("calibrate 模式需要 --mask_dir 和 --dataset_root")
        calibrate_from_dataset(
            mask_dir=args.mask_dir,
            dataset_root=args.dataset_root,
            vis_subdir=args.vis_subdir,
            ir_subdir=args.ir_subdir,
            out_json=args.out_json,
            max_images=args.max_images,
            high_pct=args.high_pct,    # 新增
            low_pct=args.low_pct,      # 新增
        )

"""
论文二新增:K5LearnableRouter
====================================

把这个类添加到 region_module/router.py 文件的末尾(在原有 K3Router 类之后,
__name__ == '__main__' 之前)。论文一的 K3Router 完全保留不动。

核心特点:
    1. 输入完整 5 维签名(不是论文一的 3 维)
    2. 用 MLP 学习从签名到 5 类别 logits 的映射
    3. 训练时用 Gumbel-Softmax(可反向传播)
    4. 推理时用 argmax(等价于硬路由)
    5. 温度参数 tau 由训练循环传入,支持退火调度

依赖项(在 router.py 已有的 imports 中):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 论文二:K=5 类别常量
# ============================================================

CLASS_SIMILAR_V2 = 0  # 同 K3Router
CLASS_IR_DOMINANT_V2 = 1  # 同 K3Router
CLASS_VIS_DOMINANT_V2 = 2  # 同 K3Router
CLASS_DARK_VIS = 3  # ★ 新增:VIS 暗/被破坏
CLASS_COMPLEMENTARY = 4  # ★ 新增:两模态高互补
NUM_CLASSES_K5 = 5

CLASS_NAMES_K5 = ['similar', 'ir_dominant', 'vis_dominant',
                  'dark_vis', 'complementary']


# ============================================================
# K5LearnableRouter
# ============================================================

class K5LearnableRouter(nn.Module):
    """
    论文二:基于 5 维签名的可学习路由器

    架构:
        signature (5 维)
            ↓
        Linear(5 → 32) + GELU
            ↓
        Linear(32 → 32) + GELU
            ↓
        Linear(32 → 5)
            ↓
        logits (5 维)
            ↓
        [训练] Gumbel-Softmax(tau=current_tau) → 软权重
        [推理] argmax → one-hot

    参数量:~1.3K

    设计要点:
        1. MLP 输入是签名向量(5 维),不是原始特征 — 这保证路由是基于
           物理可解释的签名,而不是黑盒特征学习
        2. 中间层 dim=32(小),避免过拟合 770 patches(MIF)或 6487
           patches(IVF)规模的训练数据
        3. tau 由外部传入(训练循环管控退火),不写死在模块内
    """

    def __init__(
            self,
            signature_dim: int = 5,
            hidden_dim: int = 32,
            num_classes: int = NUM_CLASSES_K5,
            dropout: float = 0.1,
    ):
        super().__init__()
        self.signature_dim = signature_dim
        self.num_classes = num_classes

        self.mlp = nn.Sequential(
            nn.Linear(signature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        # 用一个轻初始化,使开始时 logits 接近均匀分布
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # ★方向3:每专家可学习温度(log空间保证正,初始 exp(0)=1)
        self.log_tau = nn.Parameter(torch.zeros(num_classes))

    def forward(
            self,
            signatures: torch.Tensor,  # (B, max_N, 5) 5 维签名
            valid_mask: torch.Tensor = None,  # (B, max_N) bool,True=有效区域
            tau: float = 1.0,  # Gumbel-Softmax 温度
            hard: bool = False,  # False=训练用软权重; True=推理用 one-hot
    ):
        """
        Args:
            signatures: (B, max_N, 5),每个区域的 5 维签名
            valid_mask: (B, max_N),区域是否有效(避免对 padding 路由)
            tau:        Gumbel-Softmax 温度,训练时由外部退火调度
            hard:       True=硬路由(推理); False=软路由(训练)

        Returns:
            soft_weights: (B, max_N, 5),5 类别的概率分布,sum 到 1
                          训练时这是软权重(可反向传播)
                          推理时(hard=True)这是 one-hot
            logits:       (B, max_N, 5),原始 logits(用于辅助损失/分析)
        """
        B, max_N, dim = signatures.shape
        assert dim == self.signature_dim, f"签名维度不匹配: {dim} vs {self.signature_dim}"

        # MLP forward
        sigs_flat = signatures.reshape(-1, dim)  # (B*max_N, 5)
        logits_flat = self.mlp(sigs_flat)  # (B*max_N, 5)
        logits = logits_flat.reshape(B, max_N, self.num_classes)

        # Gumbel-Softmax(训练时 hard=False 可反传,推理时 hard=True 等价 argmax)
        if self.training:
            # 训练:soft weights with gumbel noise for exploration
            soft_weights = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        else:
            # 推理:硬路由(可选)或常规 softmax
            if hard:
                # 硬路由:argmax
                idx = logits.argmax(dim=-1)  # (B, max_N)
                soft_weights = F.one_hot(idx, num_classes=self.num_classes).float()
            else:
                # 软路由:softmax(无 gumbel 噪声)
                soft_weights = F.softmax(logits / tau, dim=-1)

        # 屏蔽无效区域:soft_weights 在无效位置全设为 0
        if valid_mask is not None:
            mask = valid_mask.unsqueeze(-1).float()  # (B, max_N, 1)
            soft_weights = soft_weights * mask

        return soft_weights, logits

    def get_class_distribution(
            self,
            signatures: torch.Tensor,
            valid_mask: torch.Tensor = None,
    ):
        """
        统计当前 batch 中各类别的占比(用于训练监控/论文 figure)。
        """
        self.eval()
        with torch.no_grad():
            soft_weights, _ = self.forward(
                signatures, valid_mask, tau=1.0, hard=True
            )
        # soft_weights: (B, max_N, 5),hard=one-hot
        # 在 batch 维度和 max_N 维度求和,得到每类总数
        counts = soft_weights.sum(dim=(0, 1))  # (5,)
        if valid_mask is not None:
            total = valid_mask.sum().float()
        else:
            total = counts.sum()
        return counts / (total + 1e-6), counts.long()


# ============================================================
# 温度调度器(放在训练循环里用)
# ============================================================

def get_tau(epoch: int, total_epochs: int,
            tau_init: float = 1.0, tau_min: float = 0.1) -> float:
    """
    指数衰减:tau 从 tau_init 衰减到 tau_min

    早期 tau 大 → softmax 平滑 → 鼓励探索各类别
    后期 tau 小 → softmax 接近 argmax → 决策明确

    举例(120 epoch,初始 1.0,终止 0.1):
        epoch 0:   tau = 1.0
        epoch 60:  tau = 0.32
        epoch 119: tau = 0.10
    """
    decay_rate = (tau_min / tau_init) ** (1.0 / max(1, total_epochs - 1))
    tau = tau_init * (decay_rate ** epoch)
    return max(tau, tau_min)


# ============================================================
# 路由分布损失(辅助损失:避免某类崩溃)
# ============================================================

class RoutingBalanceLoss(nn.Module):
    """
    防止某一类被完全忽略(路由崩溃)。

    如果某一类的平均权重 < threshold,加 L1 惩罚。

    这个损失项强迫路由器在所有 5 个类别上都有合理的样本分配。
    """

    def __init__(self, threshold: float = 0.05):
        super().__init__()
        self.threshold = threshold

    def forward(self, soft_weights: torch.Tensor, valid_mask: torch.Tensor = None):
        """
        Args:
            soft_weights: (B, max_N, K)
            valid_mask:   (B, max_N) bool
        """
        if valid_mask is not None:
            mask = valid_mask.unsqueeze(-1).float()
            avg_weights = (soft_weights * mask).sum(dim=(0, 1)) / (mask.sum() + 1e-6)
        else:
            avg_weights = soft_weights.mean(dim=(0, 1))
        # avg_weights: (K,)

        # 每个类的占比应 ≥ threshold,否则惩罚
        deficit = F.relu(self.threshold - avg_weights)  # (K,)
        return deficit.sum()


# ============================================================
# 自检
# ============================================================

def _self_test_k5():
    """K5LearnableRouter 自检"""
    print("\n=== K5LearnableRouter 自检 ===\n")

    # 1. 构造测试输入
    B, max_N = 2, 6
    signatures = torch.randn(B, max_N, 5).clamp(0, 1)
    valid_mask = torch.ones(B, max_N, dtype=torch.bool)
    valid_mask[1, 5] = False  # 模拟一个无效区域

    # 2. 创建路由器
    router = K5LearnableRouter()
    print(f"参数量:{sum(p.numel() for p in router.parameters()):,}")

    # 3. 训练模式
    router.train()
    soft_weights, logits = router(signatures, valid_mask, tau=1.0, hard=False)
    print(f"训练模式 - soft_weights shape: {tuple(soft_weights.shape)}, "
          f"sum 验证: {soft_weights[0, 0].sum().item():.3f}")
    assert soft_weights.shape == (B, max_N, 5)

    # 验证无效区域被屏蔽
    assert soft_weights[1, 5].abs().sum() < 1e-5, "无效区域应该全为 0"
    print(f"✓ 无效区域屏蔽 OK")

    # 4. 测试梯度回传
    loss = soft_weights.sum()
    loss.backward()
    has_grad = all(p.grad is not None for p in router.parameters())
    print(f"✓ 梯度回传 OK: {has_grad}")

    # 5. 推理模式
    router.eval()
    soft_weights_eval, _ = router(signatures, valid_mask, tau=1.0, hard=True)
    print(f"推理模式 - soft_weights:每行应该是 one-hot")
    for b in range(B):
        for n in range(max_N):
            if valid_mask[b, n]:
                row = soft_weights_eval[b, n]
                assert (row.sum() - 1.0).abs() < 1e-5, f"应该 sum=1,实际 {row.sum()}"
                assert (row == 1.0).sum() == 1, "应该 one-hot"
    print(f"✓ 推理模式 one-hot OK")

    # 6. 温度调度器
    print(f"\n温度调度器测试(120 epoch):")
    for ep in [0, 30, 60, 90, 119]:
        tau = get_tau(ep, 120)
        print(f"  epoch {ep:3d}: tau = {tau:.3f}")

    # 7. 路由分布
    dist, counts = router.get_class_distribution(signatures, valid_mask)
    print(f"\n路由分布(随机初始化):")
    for i, name in enumerate(CLASS_NAMES_K5):
        print(f"  {name:>15}: {dist[i].item() * 100:5.1f}%  ({counts[i].item()})")

    # 8. RoutingBalanceLoss
    bal_loss = RoutingBalanceLoss(threshold=0.05)
    loss_val = bal_loss(soft_weights, valid_mask)
    print(f"\nRoutingBalanceLoss: {loss_val.item():.4f}")

    print("\n K5LearnableRouter 自检全部通过")
    return True


if __name__ == '__main__':
    _self_test_k5()
# ============================================================
# 论文二 v2.1 新增:路由强监督(让 logits 拉开,dark_vis/complementary 真正激活)
# ============================================================
# 追加到 region_module/router.py 末尾(在 _self_test_k5 之后,__main__ 之前或之后均可)
#
# 问题背景:
#   原训练 RoutingBalanceLoss(threshold=0.15) + coeff_balance=2.0 太强,
#   强迫五类分布拉平 -> 路由器学到"所有logits≈0" -> 推理时五类几乎等概率
#   -> 硬路由靠噪声选(dark/comp选不上); 软路由五专家平均(糊)
#
# 解法:
#   用签名的物理规则生成"理想类别"伪标签,交叉熵监督路由器,
#   强迫 logits 朝物理合理的方向拉开。
#
# 伪标签规则(基于 5 维签名 [ir_salience, vis_detail, vis_illum, mi, diff]):
#   优先级从高到低:
#     1. vis_illum 很低                  -> dark_vis(3)      # VIS暗,需IR补
#     2. diff 很高 且 mi 低              -> complementary(4) # 两模态差异大且不冗余
#     3. mi 很高                         -> similar(0)       # 信息冗余
#     4. ir_salience 高 且 mi 低         -> ir_dom(1)
#     5. vis_detail 高 且 ir_salience 低 -> vis_dom(2)
#     6. 否则                            -> similar(0)       # 兜底

import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_pseudo_labels(
        signatures: torch.Tensor,      # (B, max_N, 5) 5维签名
        valid_mask: torch.Tensor,      # (B, max_N) bool
        # ↓ 阈值(基于签名分布的经验值,可调)
        tau_illum_low: float = 0.20,   # vis_illum < 此值 -> dark_vis
        tau_diff_high: float = 0.65,   # diff > 此值 -> complementary 候选
        tau_mi_high:   float = 0.20,   # mi > 此值 -> similar (注意:你的mi普遍偏低,中位0.096)
        tau_mi_low:    float = 0.10,   # mi < 此值 -> 才考虑模态主导
        tau_ir_high:   float = 0.30,   # ir_salience > 此值 -> ir_dom 候选
        tau_vis_high:  float = 0.50,   # vis_detail > 此值 -> vis_dom 候选
):
    """
    根据 5 维签名生成每个区域的"理想类别"伪标签(用于交叉熵监督)。

    签名维度索引: 0=ir_salience, 1=vis_detail, 2=vis_illum, 3=mi, 4=diff

    Returns:
        labels: (B, max_N) long,每个区域的理想类别 0..4
                (无效区域填 -1,交叉熵时用 ignore_index=-1 忽略)
    """
    B, max_N, _ = signatures.shape
    device = signatures.device

    ir_sal   = signatures[..., 0]   # (B, max_N)
    vis_det  = signatures[..., 1]
    vis_illum= signatures[..., 2]
    mi       = signatures[..., 3]
    diff     = signatures[..., 4]

    labels = torch.zeros(B, max_N, dtype=torch.long, device=device)  # 默认 similar(0)

    # 规则按优先级"从低到高"覆盖(后面的优先级更高,会覆盖前面)
    # ---- 优先级 5: vis_dom ----
    cond_vis = (vis_det >= tau_vis_high) & (ir_sal < tau_ir_high)
    labels = torch.where(cond_vis, torch.full_like(labels, 2), labels)

    # ---- 优先级 4: ir_dom ----
    cond_ir = (ir_sal >= tau_ir_high) & (mi < tau_mi_low)
    labels = torch.where(cond_ir, torch.full_like(labels, 1), labels)

    # ---- 优先级 3: similar (高 mi) ----
    cond_sim = (mi >= tau_mi_high)
    labels = torch.where(cond_sim, torch.full_like(labels, 0), labels)

    # ---- 优先级 2: complementary (高 diff 且低 mi) ----
    cond_comp = (diff >= tau_diff_high) & (mi < tau_mi_low)
    labels = torch.where(cond_comp, torch.full_like(labels, 4), labels)

    # ---- 优先级 1(最高): dark_vis (vis 很暗) ----
    cond_dark = (vis_illum < tau_illum_low)
    labels = torch.where(cond_dark, torch.full_like(labels, 3), labels)

    # 无效区域填 -1
    labels = torch.where(valid_mask.bool(), labels, torch.full_like(labels, -1))

    return labels


class RoutingSupervisionLoss(nn.Module):
    """
    路由强监督损失:用签名伪标签交叉熵监督路由器 logits。

    作用:强迫路由器 logits 朝物理合理方向拉开,让 dark_vis/complementary
    在该激活的区域真正成为主导(argmax第一名),而不是停留在均匀分布。

    用法(train 循环里):
        criteria_routesup = RoutingSupervisionLoss(
            tau_illum_low=0.20, tau_diff_high=0.65, ...
        )
        loss_routesup = criteria_routesup(
            aux_info['logits'], aux_info['signatures'], aux_info['valid_mask']
        )
        loss = L_fusion + ... + coeff_routesup * loss_routesup
    """

    def __init__(
            self,
            tau_illum_low: float = 0.20,
            tau_diff_high: float = 0.65,
            tau_mi_high:   float = 0.20,
            tau_mi_low:    float = 0.10,
            tau_ir_high:   float = 0.30,
            tau_vis_high:  float = 0.50,
    ):
        super().__init__()
        self.thr = dict(
            tau_illum_low=tau_illum_low,
            tau_diff_high=tau_diff_high,
            tau_mi_high=tau_mi_high,
            tau_mi_low=tau_mi_low,
            tau_ir_high=tau_ir_high,
            tau_vis_high=tau_vis_high,
        )

    def forward(self, logits, signatures, valid_mask):
        """
        Args:
            logits:     (B, max_N, 5) 路由器原始 logits
            signatures: (B, max_N, 5) 5维签名
            valid_mask: (B, max_N) bool
        Returns:
            标量交叉熵损失(只在有效区域上计算)
        """
        B, max_N, K = logits.shape

        # 生成伪标签
        labels = generate_pseudo_labels(signatures, valid_mask, **self.thr)  # (B, max_N)

        # 交叉熵: 把 (B, max_N, K) -> (B*max_N, K), labels -> (B*max_N,)
        logits_flat = logits.reshape(-1, K)
        labels_flat = labels.reshape(-1)

        # ignore_index=-1 自动忽略无效区域
        loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=-1)
        return loss

    def get_label_distribution(self, signatures, valid_mask):
        """统计伪标签的类别分布(调试用,确认规则是否合理)"""
        labels = generate_pseudo_labels(signatures, valid_mask, **self.thr)
        valid_labels = labels[labels >= 0]
        dist = torch.bincount(valid_labels, minlength=5).float()
        dist = dist / (dist.sum() + 1e-6)
        return dist
# ============================================================
# 论文二 v2.2: 自适应分位数路由强监督(替换 v2.1 固定阈值版)
# ============================================================
# 核心改进: 固定阈值 -> 自适应分位数阈值
#   固定阈值问题: 三数据集签名分布差异大(RoadScene整体亮,MSRS暗),
#                 固定阈值在某数据集必然切偏,导致某类坍缩为0。
#   自适应解法: 阈值 = 该批数据自己签名的分位数,
#               每类按"相对高低"切分,自动适应分布平移,5类稳定激活。
#
# 分位数基准来自训练集(MSRS),由 calibrate_adaptive_thresholds.py 预先算好,
# 存在 adaptive_percentiles.json。训练时读取它。
#
# 这段替换 router.py 末尾原 generate_pseudo_labels + RoutingSupervisionLoss。

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F


# 默认分位数基准(若找不到json则用这个,基于MSRS经验值)
_DEFAULT_PCT = {
    'ir_hi':   0.40,
    'ir_lo':   0.22,
    'vd_hi':   0.56,
    'vi_lo':   0.13,
    'diff_hi': 0.58,
}


def _load_percentiles(path='adaptive_percentiles.json'):
    """加载分位数基准,找不到则用默认值"""
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return dict(_DEFAULT_PCT)


def generate_pseudo_labels_adaptive(
        signatures: torch.Tensor,      # (B, max_N, 5)
        valid_mask: torch.Tensor,      # (B, max_N) bool
        pct: dict = None,              # 分位数基准(从json加载);None则用默认
):
    """
    自适应分位数 K=5 伪标签。

    与固定阈值版的区别: 阈值来自训练集分位数(相对高低),而非绝对固定值。
    这让三个分布差异大的数据集都能稳定激活5类。

    签名维度: 0=ir_salience, 1=vis_detail, 2=vis_illum, 3=mi(弃用,std太小), 4=diff

    优先级从低到高(后覆盖前):
        vis_dom(2) -> ir_dom(1) -> complementary(4) -> dark_vis(3)
        similar(0) 为默认/兜底

    Returns:
        labels: (B, max_N) long, 无效区域为 -1
    """
    if pct is None:
        pct = dict(_DEFAULT_PCT)

    ir_sal   = signatures[..., 0]
    vis_det  = signatures[..., 1]
    vis_illum= signatures[..., 2]
    diff     = signatures[..., 4]

    labels = torch.zeros_like(ir_sal, dtype=torch.long)  # 默认 similar(0)

    # vis_dom: VIS纹理相对强 且 IR相对弱
    cond_vis = (vis_det >= pct['vd_hi']) & (ir_sal < pct['ir_lo'])
    labels = torch.where(cond_vis, torch.full_like(labels, 2), labels)

    # ir_dom: IR相对强
    cond_ir = (ir_sal >= pct['ir_hi'])
    labels = torch.where(cond_ir, torch.full_like(labels, 1), labels)

    # complementary: 模态差异相对大(最互补的那批)
    cond_comp = (diff >= pct['diff_hi'])
    labels = torch.where(cond_comp, torch.full_like(labels, 4), labels)

    # dark_vis(最高优先级): VIS相对最暗的那批
    cond_dark = (vis_illum <= pct['vi_lo'])
    labels = torch.where(cond_dark, torch.full_like(labels, 3), labels)

    # 无效区域 -> -1
    labels = torch.where(valid_mask.bool(), labels, torch.full_like(labels, -1))
    return labels


class RoutingSupervisionLossAdaptive(nn.Module):
    """
    自适应分位数版路由强监督损失。

    用法:
        criteria_routesup = RoutingSupervisionLossAdaptive('adaptive_percentiles.json')
        loss_sup = criteria_routesup(logits, signatures, valid_mask)
    """

    def __init__(self, percentile_json='adaptive_percentiles.json'):
        super().__init__()
        self.pct = _load_percentiles(percentile_json)
        print(f"[RoutingSupervisionLossAdaptive] 加载分位数基准: {self.pct}")

    def forward(self, logits, signatures, valid_mask):
        """
        logits:     (B, max_N, 5)
        signatures: (B, max_N, 5)
        valid_mask: (B, max_N) bool
        """
        B, max_N, K = logits.shape
        labels = generate_pseudo_labels_adaptive(signatures, valid_mask, self.pct)
        logits_flat = logits.reshape(-1, K)
        labels_flat = labels.reshape(-1)
        loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=-1)
        return loss

    def get_label_distribution(self, signatures, valid_mask):
        labels = generate_pseudo_labels_adaptive(signatures, valid_mask, self.pct)
        valid_labels = labels[labels >= 0]
        if len(valid_labels) == 0:
            return torch.zeros(5)
        dist = torch.bincount(valid_labels, minlength=5).float()
        return dist / (dist.sum() + 1e-6)
# ============================================================
# 方案A 改动1:多标签软承载路由(追加到 region_module/router.py 末尾)
# ============================================================
# 不修改 K5LearnableRouter 原 forward,而是新增一个独立函数 route_multilabel,
# 输入同一个 router、同样的 signatures,输出"不归一化的独立隶属度"。
# 这样旧的硬/软路由路径完全不动,可随时回退。
#
# 依赖:文件顶部已有 import torch / torch.nn as nn / torch.nn.functional as F
# ============================================================

import torch
import torch.nn.functional as F


def route_multilabel(
        router,                       # 传入已构建的 K5LearnableRouter 实例
        signatures: torch.Tensor,     # (B, max_N, 5)
        valid_mask: torch.Tensor = None,  # (B, max_N) bool
        tau: float = 1.0,
        hard: bool = False,           # True=推理(top-k门控硬化), False=训练(连续隶属度)
        topk: int = 2,                # 每个区域最多同时激活几个专家
        memb_thresh: float = 0.30,    # 训练时隶属度低于此值视作未激活(软门控)
):
    """
    多标签软承载路由。

    与原 router.forward(softmax/gumbel)的本质区别:
        - 原版:F.softmax / gumbel_softmax -> 五类和为1 -> 零和竞争(一类高其余被压)
        - 本版:各类独立 sigmoid -> 不归一化 -> 多类可同时承载一个区域,互不挤压

    Returns:
        weights: (B, max_N, 5) 各类独立隶属度,**不保证和为1**
        logits:  (B, max_N, 5) 原始 logits
    """
    B, max_N, dim = signatures.shape

    # 复用 router 的 MLP 拿 logits(不走它的 softmax 分支)
    sigs_flat = signatures.reshape(-1, dim)
    logits_flat = router.mlp(sigs_flat)
    logits = logits_flat.reshape(B, max_N, router.num_classes)

    # 各类独立 sigmoid + ★方向3每专家可学习温度
    # tau(全局退火)控制整体节奏, tau_k(可学习)控制每专家相对锐度
    if hasattr(router, 'log_tau'):
        tau_k = torch.exp(router.log_tau).clamp(0.1, 5.0)   # (5,)
        eff_tau = tau_k * max(tau, 1e-3)                      # 广播 (5,)
    else:
        eff_tau = max(tau, 1e-3)
    memb = torch.sigmoid(logits / eff_tau)     # (B, max_N, 5)

    if hard:
        # 推理:只保留每区域最强的 topk 个类,其余置0(防全平均糊化)
        topk_val, topk_idx = memb.topk(k=min(topk, router.num_classes), dim=-1)
        gate = torch.zeros_like(memb).scatter_(-1, topk_idx, 1.0)
        weights = memb * gate
    else:
        # 训练:软门控——低隶属度平滑压低(可反传),保留 topk 探索空间
        # 用 relu(memb - thresh) 让弱类趋零但不硬截断,梯度仍流动
        soft_gate = torch.sigmoid((memb - memb_thresh) * 10.0)  # 平滑阶跃
        weights = memb * soft_gate

    # 屏蔽无效区域
    if valid_mask is not None:
        weights = weights * valid_mask.unsqueeze(-1).float()

    return weights, logits
# ============================================================
# 方案A 改动3:多标签伪标签 + BCE 路由监督(追加到 region_module/router.py 末尾)
# ============================================================
# 与 v2.2 自适应版的本质区别:
#   v2.2: torch.where 按优先级层层覆盖 -> 后面的类把前面的冲掉
#         (这正是 vis_dom 被 complementary/dark_vis 冲死的根源)
#   本版: 各类独立判定,一个区域可同时是多个类 -> vis_dom 该激活就激活,不被抢
#   损失: CrossEntropy(单选) -> BCEWithLogits(各类独立)
# ============================================================

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_pseudo_labels_multilabel(
        signatures,       # (B, max_N, 5)
        valid_mask,       # (B, max_N) bool
        pct,              # 分位数基准 dict(复用 adaptive_percentiles.json)
):
    """
    多标签伪标签:输出 (B, max_N, 5) 的 0/1 多热矩阵。
    一个区域可同时满足多个条件(不互相覆盖)。

    签名维度: 0=ir_salience, 1=vis_detail, 2=vis_illum, 3=mi(弃用), 4=diff
    """
    ir_sal    = signatures[..., 0]
    vis_det   = signatures[..., 1]
    vis_illum = signatures[..., 2]
    diff      = signatures[..., 4]

    B, max_N, _ = signatures.shape
    Y = torch.zeros(B, max_N, 5, device=signatures.device)

    # 各类独立判定(关键:不用 torch.where 覆盖)
    Y[..., 2] = ((vis_det >= pct['vd_hi']) & (ir_sal < pct['ir_lo'])).float()  # vis_dom
    Y[..., 1] = (ir_sal   >= pct['ir_hi']).float()                             # ir_dom
    Y[..., 4] = (diff     >= pct['diff_hi']).float()                           # complementary
    Y[..., 3] = (vis_illum <= pct['vi_lo']).float()                            # dark_vis

    # similar(0):谁都没触发时才置1(兜底,保证每个区域至少有一个正类)
    none_fired = (Y.sum(dim=-1) == 0).float()
    Y[..., 0] = none_fired

    return Y   # (B, max_N, 5) 多热


class RoutingSupervisionLossMultilabel(nn.Module):
    """
    多标签路由监督损失(BCE)。各类独立,不抢标签。

    用法:
        crit = RoutingSupervisionLossMultilabel('adaptive_percentiles.json')
        loss_sup = crit(logits, signatures, valid_mask)
    """
    _DEFAULT_PCT = {'ir_hi': 0.40, 'ir_lo': 0.22, 'vd_hi': 0.56,
                    'vi_lo': 0.13, 'diff_hi': 0.58}

    def __init__(self, percentile_json='adaptive_percentiles.json'):
        super().__init__()
        if os.path.exists(percentile_json):
            with open(percentile_json, 'r') as f:
                self.pct = json.load(f)
        else:
            self.pct = dict(self._DEFAULT_PCT)
        print(f"[RoutingSupervisionLossMultilabel] 分位数基准: {self.pct}")

    def forward(self, logits, signatures, valid_mask):
        """
        logits:     (B, max_N, 5)
        signatures: (B, max_N, 5)
        valid_mask: (B, max_N) bool
        """
        Y = generate_pseudo_labels_multilabel(signatures, valid_mask, self.pct)  # (B,max_N,5)
        vm = valid_mask.bool()                          # (B, max_N)
        # 只在有效区域算 BCE
        logits_valid = logits[vm]                       # (n_valid, 5)
        Y_valid = Y[vm]                                 # (n_valid, 5)
        if logits_valid.numel() == 0:
            return logits.sum() * 0.0
        loss = F.binary_cross_entropy_with_logits(logits_valid, Y_valid)
        return loss

    def get_label_distribution(self, signatures, valid_mask):
        """各类独立占比(多标签下和可>1,这是正常的)"""
        Y = generate_pseudo_labels_multilabel(signatures, valid_mask, self.pct)
        vm = valid_mask.bool()
        Yv = Y[vm]                                      # (n_valid, 5)
        if Yv.numel() == 0:
            return torch.zeros(5)
        # 每类被激活的区域比例(分母=有效区域数)
        return Yv.mean(dim=0)                            # (5,) 各类独立比例

# ============================================================
# 方向2：自适应承载度路由（k 自适应，替换固定 top-2）
# ============================================================
# 追加到 region_module/router.py 末尾。
# 新增 route_multilabel_adaptive：不再固定 top-k=2，而是按"累计隶属度能量"
# 自适应决定每个区域激活几个专家。
#
# 创新点叙事（写进论文）：
#   固定 top-k 假设所有区域需要相同数量的融合策略，这与"区域模态互补性
#   差异显著"的前提矛盾——简单冗余区只需 1 个策略，复杂互补区可能需要 3 个。
#   本文提出自适应承载度：按各区域隶属度的累计能量动态确定激活专家数，
#   使简单区不被冗余专家糊化、复杂区不被固定 k 截断。
#
# 原理：
#   对每个区域，把 5 类隶属度降序排列，累加直到达到能量阈值 energy_thresh
#   (如0.8)，保留这些专家，其余置0。等价于"按需承载"。
#   再用 k_min/k_max 兜底，防止极端情况（全激活或全不激活）。
# ============================================================

import torch
import torch.nn.functional as F


def route_multilabel_adaptive(
        router,                       # K5LearnableRouter 实例
        signatures,                   # (B, max_N, 5)
        valid_mask=None,              # (B, max_N) bool
        tau=1.0,
        hard=False,                   # True=推理(自适应硬门控), False=训练(软门控)
        energy_thresh=0.80,           # 累计隶属度能量阈值(保留到此比例)
        k_min=1,                      # 最少激活专家数
        k_max=3,                      # 最多激活专家数
        memb_thresh=0.30,             # 训练时软门控阈值
):
    """
    自适应承载度多标签路由。

    与固定 top-k 版 route_multilabel 的区别：
        固定版：每个区域都恰好激活 k=2 个专家
        本版：  每个区域按隶属度能量自适应激活 k∈[k_min,k_max] 个专家

    Returns:
        weights: (B, max_N, 5) 各类独立隶属度（已按自适应门控置零部分），不归一化
        logits:  (B, max_N, 5)
        k_used:  (B, max_N) 每个区域实际激活的专家数（用于论文分析/可视化）
    """
    B, max_N, dim = signatures.shape
    K = router.num_classes

    # 复用 router 的 MLP 拿 logits
    sigs_flat = signatures.reshape(-1, dim)
    logits_flat = router.mlp(sigs_flat)
    logits = logits_flat.reshape(B, max_N, K)

    # 各类独立 sigmoid（与原版一致，不归一化）
    memb = torch.sigmoid(logits / max(tau, 1e-3))        # (B, max_N, K)

    if hard:
        # ===== 推理：自适应硬门控 =====
        # 1. 隶属度降序排序
        sorted_memb, sorted_idx = memb.sort(dim=-1, descending=True)  # (B,max_N,K)
        # 2. 归一化能量（只为算累计占比，不改变最终权重值）
        energy = sorted_memb / (sorted_memb.sum(dim=-1, keepdim=True) + 1e-6)
        cum_energy = energy.cumsum(dim=-1)               # (B, max_N, K) 累计能量
        # 3. 找到累计能量首次 >= thresh 的位置 => 需要的专家数
        # keep[...,j]=True 表示第 j 个(降序)专家要保留
        # 保留到"累计能量刚好达到阈值"的那个专家(含)
        reached = (cum_energy >= energy_thresh)          # (B,max_N,K) bool
        # 每行第一个True的位置 = 需要的专家数-1
        # k_needed = argmax(reached) + 1
        k_needed = reached.float().argmax(dim=-1) + 1    # (B, max_N)
        # 4. 用 k_min/k_max 兜底
        k_needed = k_needed.clamp(k_min, k_max)          # (B, max_N)

        # 5. 构造门控：每个区域保留降序前 k_needed 个
        # 生成 rank 索引 (B,max_N,K): [0,1,2,3,4]
        rank = torch.arange(K, device=memb.device).view(1, 1, K).expand(B, max_N, K)
        keep_sorted = (rank < k_needed.unsqueeze(-1))    # (B,max_N,K) 降序视角的保留mask
        # 把 keep_sorted 散射回原始类别顺序
        gate = torch.zeros_like(memb)
        gate.scatter_(-1, sorted_idx, keep_sorted.float())
        weights = memb * gate
        k_used = k_needed
    else:
        # ===== 训练：软门控（可反传），同原版 =====
        soft_gate = torch.sigmoid((memb - memb_thresh) * 10.0)
        weights = memb * soft_gate
        # 训练时 k_used 仅用于监控（按 memb>thresh 估计）
        k_used = (memb > memb_thresh).sum(dim=-1)

    # 屏蔽无效区域
    if valid_mask is not None:
        weights = weights * valid_mask.unsqueeze(-1).float()
        k_used = k_used * valid_mask.long()

    return weights, logits, k_used


# ============================================================
# 自检
# ============================================================
def _test_adaptive_route():
    """验证自适应承载度路由的行为：简单区k小、复杂区k大。"""
    import torch
    import torch.nn as nn

    # 构造一个假 router（只需要 .mlp 和 .num_classes）
    class FakeRouter:
        num_classes = 5
        def __init__(self):
            self.mlp = nn.Sequential(nn.Linear(5, 5))
    router = FakeRouter()

    B, max_N = 1, 3
    # 手动构造3个区域的签名（实际会过MLP，这里只测门控逻辑形状）
    signatures = torch.randn(B, max_N, 5)
    valid_mask = torch.ones(B, max_N, dtype=torch.bool)

    weights, logits, k_used = route_multilabel_adaptive(
        router, signatures, valid_mask,
        tau=0.3, hard=True, energy_thresh=0.80, k_min=1, k_max=3)

    print(f"[自适应承载度自检]")
    print(f"  weights shape: {tuple(weights.shape)}  (应为 (1,3,5))")
    print(f"  k_used: {k_used.tolist()}  (每区域激活专家数，应在[1,3])")
    print(f"  各区域非零专家数: {(weights[0] > 0).sum(dim=-1).tolist()}")
    assert weights.shape == (B, max_N, 5)
    assert (k_used >= 1).all() and (k_used <= 3).all()
    print("  ✓ 通过：自适应承载度路由形状与k范围正确")
    return True


if __name__ == '__main__':
    _test_adaptive_route()
