"""V6 坐标转换：上游注入并完成 Support 一步之后，用 Support 与正常参照重解分类间隔。

Query 不能进入拟合。Class 卡只作为岭回归先验，不在 Support 一步之前加进分类头。
λ、β、正例权重、困难负例比例是可微元参数，由 Query 上的间隔损失更新；留出时冻结。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_PREFIX = "roi_heads.box_predictor.cls_score."
LOCAL_ROLES = frozenset({"SUPPORT", "R"})


def translate_block(config: dict | None = None) -> dict:
    if config is None:
        from training.retrieval_memory import load_retrieval_config

        config = load_retrieval_config()
    block = dict(config.get("translate") or {})
    block.setdefault("enabled", False)
    block.setdefault("ap_labels", False)
    block.setdefault("learn_phi", False)
    block.setdefault("ridge_lambda", 1.0)
    block.setdefault("beta", 1.0)
    block.setdefault("positive_weight", 1.0)
    block.setdefault("hard_negative_fraction", 0.5)
    block.setdefault("negative_to_positive", 4)
    block.setdefault("bias_scale", 0.01)
    block.setdefault("phi_lr", 0.05)
    return block


class TranslatePhi(nn.Module):
    """闭式解的控制量。内循环不逐步调分类头，这些标量在外循环学习。"""

    def __init__(self, block: dict | None = None):
        super().__init__()
        block = translate_block() if block is None else block
        self.bias_scale = float(block["bias_scale"])
        self.negative_to_positive = int(block["negative_to_positive"])
        self.raw_lambda = nn.Parameter(torch.tensor(_inv_softplus(float(block["ridge_lambda"]))))
        self.raw_beta = nn.Parameter(torch.tensor(_logit(float(block["beta"]))))
        self.raw_positive_weight = nn.Parameter(torch.tensor(_inv_softplus(float(block["positive_weight"]))))
        self.raw_hard_fraction = nn.Parameter(torch.tensor(_logit(float(block["hard_negative_fraction"]))))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(block["phi_lr"]))

    def values(self) -> dict[str, torch.Tensor]:
        return {
            "lambda": F.softplus(self.raw_lambda) + 1e-4,
            "beta": torch.sigmoid(self.raw_beta),
            "positive_weight": F.softplus(self.raw_positive_weight) + 1e-3,
            "hard_fraction": torch.sigmoid(self.raw_hard_fraction),
        }


def _inv_softplus(value: float) -> float:
    value = max(float(value), 1e-4)
    return float(torch.log(torch.expm1(torch.tensor(value))))


def _logit(value: float) -> float:
    value = min(max(float(value), 1e-4), 1.0 - 1e-4)
    return float(torch.log(torch.tensor(value / (1.0 - value))))


def split_upstream_prior(named: dict, prefixes: tuple[str, ...] = (CLASS_PREFIX,)) -> tuple[dict, dict]:
    """分类头增量留到岭回归先验，其余模块在 Support 一步之前注入。"""
    upstream, prior = {}, {}
    for name, value in named.items():
        if any(str(name).startswith(prefix) for prefix in prefixes):
            prior[name] = value
        else:
            upstream[name] = value
    return upstream, prior


def assert_local_records(records, *, allow_query: bool = False) -> None:
    allowed = set(LOCAL_ROLES)
    if allow_query:
        allowed.update({"QUERY", "QUERY_DEFECT", "QUERY_NORMAL"})
    for record in records:
        role = str(record.get("split_role") or "")
        if role and role not in allowed:
            raise ValueError(f"坐标转换只能读取 Support 和正常参照，收到 {role}")


def solve_class_margin(
    features: torch.Tensor,
    labels: torch.Tensor,
    margin_w: torch.Tensor,
    margin_b: torch.Tensor,
    lam: float | torch.Tensor,
    *,
    beta: float | torch.Tensor = 1.0,
    positive_weight: float | torch.Tensor = 1.0,
    sample_weight: torch.Tensor | None = None,
    bias_scale: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从当前间隔出发解加权岭回归，再按 β 融合回先验。特征本身不回传。"""
    fg = labels.reshape(-1) > 0
    if int(fg.sum()) < 1 or int((~fg).sum()) < 1:
        raise ValueError("翻译分类头需要同时有前景框和背景框")
    design = features.detach().float()
    target = torch.where(fg.to(device=design.device), design.new_ones(design.shape[0]), -design.new_ones(design.shape[0]))
    base_w = margin_w.detach().float().reshape(-1).to(design.device)
    base_b = margin_b.detach().float().reshape(()).to(design.device)
    if sample_weight is None:
        weight = design.new_ones(design.shape[0])
        pos = weight.new_tensor(positive_weight) if not torch.is_tensor(positive_weight) else positive_weight.to(weight)
        weight = torch.where(fg.to(device=weight.device), pos.expand_as(weight), weight)
    else:
        weight = sample_weight.float().reshape(-1).to(design.device)
    weight = weight.clamp_min(1e-6)
    residual = target - (design @ base_w + base_b)
    root = weight.sqrt().unsqueeze(1)
    matrix = torch.cat([design, design.new_ones(design.shape[0], 1)], dim=1) * root
    gram = matrix.transpose(0, 1) @ matrix
    scale = design.pow(2).mean().clamp_min(1e-8) * int(design.shape[0])
    regularizer = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    regularizer[-1, -1] = float(bias_scale)
    lam_t = gram.new_tensor(lam) if not torch.is_tensor(lam) else lam.to(dtype=gram.dtype, device=gram.device)
    beta_t = gram.new_tensor(beta) if not torch.is_tensor(beta) else beta.to(dtype=gram.dtype, device=gram.device)
    solved = torch.linalg.solve(
        gram + lam_t * scale * regularizer,
        matrix.transpose(0, 1) @ (residual * weight.sqrt()),
    )
    return base_w + beta_t * solved[:-1], base_b + beta_t * solved[-1]


def cap_background(
    features: torch.Tensor,
    labels: torch.Tensor,
    ratio: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """背景框多于前景的 ratio 倍时随机留下一部分。"""
    fg = labels.reshape(-1) > 0
    keep_fg = torch.where(fg)[0]
    keep_bg = torch.where(~fg)[0]
    quota = max(int(keep_fg.numel()) * int(ratio), 1)
    if int(keep_bg.numel()) > quota:
        choice = torch.randperm(int(keep_bg.numel()), generator=generator)[:quota]
        keep_bg = keep_bg[choice]
    chosen = torch.cat([keep_fg, keep_bg])
    return features[chosen], labels.reshape(-1)[chosen]


def blend_sample_weight(
    labels: torch.Tensor,
    scores: torch.Tensor,
    hard_fraction: torch.Tensor,
    positive_weight: torch.Tensor,
) -> torch.Tensor:
    """前景用正例权重；背景在均匀权重和按当前间隔的困难程度之间混合。"""
    fg = labels.reshape(-1) > 0
    centered = scores.detach().float().reshape(-1)
    bg = centered[~fg]
    if int(bg.numel()) > 0:
        scale = bg.std().clamp_min(1e-3)
        hardness = torch.sigmoid((centered - bg.mean()) / scale)
    else:
        hardness = torch.zeros_like(centered)
    hard = hard_fraction.to(dtype=centered.dtype, device=centered.device)
    background = (1.0 - hard) + hard * hardness
    pos = positive_weight.to(dtype=centered.dtype, device=centered.device)
    return torch.where(fg.to(device=centered.device), pos.expand_as(centered), background)


def margin_ranking_loss(features: torch.Tensor, labels: torch.Tensor, margin_w: torch.Tensor, margin_b: torch.Tensor) -> torch.Tensor:
    """正样本平均间隔应高于负样本。用于更新转换超参，不替代 AP50。"""
    fg = labels.reshape(-1) > 0
    scores = features.detach().float() @ margin_w.float().reshape(-1) + margin_b.float().reshape(())
    if int(fg.sum()) < 1 or int((~fg).sum()) < 1:
        raise ValueError("间隔损失需要正负样本")
    return F.softplus(scores[~fg.to(scores.device)].mean() - scores[fg.to(scores.device)].mean())


def fit_class_margin_(predictor, features: torch.Tensor, labels: torch.Tensor, lam: float, *, beta: float = 1.0) -> float:
    """把分类间隔写回检测头。返回修正后的正负间隔差。"""
    weight = predictor.cls_score.weight
    bias = predictor.cls_score.bias
    updated_w, updated_b = solve_class_margin(
        features, labels, weight[1] - weight[0], bias[1] - bias[0], lam, beta=beta,
    )
    with torch.no_grad():
        weight[1].copy_((updated_w / 2).to(dtype=weight.dtype))
        weight[0].copy_((-updated_w / 2).to(dtype=weight.dtype))
        bias[1].copy_((updated_b / 2).to(dtype=bias.dtype))
        bias[0].copy_((-updated_b / 2).to(dtype=bias.dtype))
    fg = labels.reshape(-1) > 0
    design = features.detach().float()
    scores = design @ updated_w.detach().float().reshape(-1) + updated_b.detach().float()
    return float(scores[fg].mean() - scores[~fg].mean())


def collect_roi_views(detector, records, device, ignore_iou: float, *, allow_query: bool = False) -> tuple[torch.Tensor, torch.Tensor] | None:
    from training.fomaml_roi import prepare_roi_example

    assert_local_records(records, allow_query=allow_query)
    was_training = detector.training
    detector.eval()
    features, labels = [], []
    for record in records:
        example = prepare_roi_example(detector, record, device, float(ignore_iou))
        if example is None or int(example.features.shape[0]) == 0:
            continue
        features.append(example.features.detach().float().cpu())
        labels.append(example.labels.detach().reshape(-1).cpu())
    if was_training:
        detector.train()
    if not features:
        return None
    return torch.cat(features), torch.cat(labels)


def translate_class_head_(
    detector,
    records,
    device,
    ignore_iou: float,
    phi: TranslatePhi,
    generator: torch.Generator,
) -> dict:
    """用 Support+R 的当前 RoI 特征重写分类头。失败时保持先验头。"""
    assert_local_records(records)
    pooled = collect_roi_views(detector, records, device, ignore_iou)
    if pooled is None:
        return {"applied": False, "reason": "no_boxes"}
    features, labels = cap_background(pooled[0], pooled[1], phi.negative_to_positive, generator)
    predictor = detector.roi_heads.box_predictor
    values = phi.values()
    with torch.no_grad():
        margin_w = predictor.cls_score.weight[1] - predictor.cls_score.weight[0]
        margin_b = predictor.cls_score.bias[1] - predictor.cls_score.bias[0]
        scores = features @ margin_w.detach().float().cpu().reshape(-1) + margin_b.detach().float().cpu()
    sample_weight = blend_sample_weight(labels, scores, values["hard_fraction"].detach(), values["positive_weight"].detach())
    try:
        updated_w, updated_b = solve_class_margin(
            features, labels, margin_w, margin_b, values["lambda"].detach(),
            beta=values["beta"].detach(), positive_weight=values["positive_weight"].detach(),
            sample_weight=sample_weight.detach(), bias_scale=phi.bias_scale,
        )
    except (ValueError, torch.linalg.LinAlgError):
        return {"applied": False, "reason": "singular"}
    with torch.no_grad():
        weight = predictor.cls_score.weight
        bias = predictor.cls_score.bias
        weight[1].copy_((updated_w / 2).to(dtype=weight.dtype, device=weight.device))
        weight[0].copy_((-updated_w / 2).to(dtype=weight.dtype, device=weight.device))
        bias[1].copy_((updated_b / 2).to(dtype=bias.dtype, device=bias.device))
        bias[0].copy_((-updated_b / 2).to(dtype=bias.dtype, device=bias.device))
    return {"applied": True, "boxes": int(features.shape[0])}


def phi_query_loss(detector, local_records, query_records, device, ignore_iou: float, phi: TranslatePhi, generator: torch.Generator) -> torch.Tensor | None:
    """在已经注入先验的分类头上，用 Query 间隔损失更新 φ。Query 不写进检测头。"""
    local = collect_roi_views(detector, local_records, device, ignore_iou)
    if local is None:
        return None
    features, labels = cap_background(local[0], local[1], phi.negative_to_positive, generator)
    query = collect_roi_views(detector, query_records, device, ignore_iou, allow_query=True)
    if query is None:
        return None
    predictor = detector.roi_heads.box_predictor
    margin_w = (predictor.cls_score.weight[1] - predictor.cls_score.weight[0]).detach()
    margin_b = (predictor.cls_score.bias[1] - predictor.cls_score.bias[0]).detach()
    values = phi.values()
    with torch.no_grad():
        scores = features @ margin_w.float().cpu().reshape(-1) + margin_b.float().cpu()
    sample_weight = blend_sample_weight(labels, scores, values["hard_fraction"], values["positive_weight"])
    try:
        updated_w, updated_b = solve_class_margin(
            features, labels, margin_w, margin_b, values["lambda"],
            beta=values["beta"], positive_weight=values["positive_weight"],
            sample_weight=sample_weight, bias_scale=phi.bias_scale,
        )
    except (ValueError, torch.linalg.LinAlgError):
        return None
    try:
        return margin_ranking_loss(query[0], query[1], updated_w, updated_b)
    except ValueError:
        return None


def goodness_module_utilities(plans: list[dict], loo_modules: list[str], goodness) -> tuple[dict, dict, dict]:
    """goodness 越大越好（AP50）。已注入：全开减去掉该模块；未注入：加上该模块减全开。"""
    full = {}
    by_module = {plan["module"]: plan for plan in plans}
    for plan in plans:
        if plan.get("inject"):
            full.update(plan["named"])
    full_value = float(goodness(full))
    utilities, kinds, baselines = {}, {}, {}
    for module in loo_modules:
        plan = by_module.get(module)
        if plan is None or not plan.get("valid"):
            utilities[module] = 0.0
            kinds[module] = "skip"
            continue
        if plan.get("inject"):
            without = {}
            for other in plans:
                if other["module"] == module or not other.get("inject"):
                    continue
                without.update(other["named"])
            base = float(goodness(without))
            baselines[module] = base
            utilities[module] = float(full_value - base)
            kinds[module] = "leave_one_out"
            continue
        baselines[module] = full_value
        candidate = plan.get("candidate_named") or {}
        if not candidate:
            utilities[module] = 0.0
            kinds[module] = "closed_empty"
            continue
        added = dict(full)
        added.update(candidate)
        utilities[module] = float(goodness(added) - full_value)
        kinds[module] = "add_one"
    return utilities, kinds, baselines


def partner_compatibility(bank: dict, module: str, meta: dict, partners: list[str]) -> float:
    """读取已写入、此前从未被 ψ 使用的跨模块 compatibility。"""
    if not partners:
        return 0.0
    from training.bank_storage import _card_key

    index = bank.get("card_index") or {}
    memory = bank.get("cards_memory") or {}
    cluster_id = int(meta.get("cluster_id", -1))
    values = []
    for group in meta.get("groups") or []:
        key = _card_key(module, cluster_id, int(group))
        row = index.get(key)
        if row is None:
            row = memory.get((module, cluster_id, int(group)))
        compat = {} if row is None else (row.get("compatibility") or {})
        for partner in partners:
            bucket = compat.get(partner) or {}
            if int(bucket.get("count") or 0) > 0:
                values.append(float(bucket.get("ema") or 0.0))
    if not values:
        return 0.0
    return float(sum(values) / len(values))
