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
NEGATIVE_KEEP_MODES = frozenset({"random", "hard_first"})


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
    block.setdefault("negative_keep", "random")
    block.setdefault("hard_negative_top_k", 8)
    block.setdefault("bias_scale", 0.01)
    block.setdefault("phi_lr", 0.05)
    keep = str(block["negative_keep"])
    if keep not in NEGATIVE_KEEP_MODES:
        raise ValueError(f"translate.negative_keep 须为 {sorted(NEGATIVE_KEEP_MODES)}，收到 {keep}")
    if int(block["hard_negative_top_k"]) < 0:
        raise ValueError("translate.hard_negative_top_k 必须 ≥ 0")
    return block


class TranslatePhi(nn.Module):
    """闭式解的控制量。内循环不逐步调分类头，这些标量在外循环学习；learn_phi=false 时精确冻结端点。"""

    def __init__(self, block: dict | None = None):
        super().__init__()
        block = translate_block() if block is None else block
        self.learn_phi = bool(block.get("learn_phi", False))
        self.bias_scale = float(block["bias_scale"])
        self.negative_to_positive = int(block["negative_to_positive"])
        self.negative_keep = str(block.get("negative_keep") or "random")
        self.hard_negative_top_k = max(0, int(block.get("hard_negative_top_k") or 8))
        self.fixed_values = {
            "lambda": float(block["ridge_lambda"]),
            "beta": float(block["beta"]),
            "positive_weight": float(block["positive_weight"]),
            "hard_fraction": float(block["hard_negative_fraction"]),
        }
        self.raw_lambda = nn.Parameter(torch.tensor(_inv_softplus(float(block["ridge_lambda"]))))
        self.raw_beta = nn.Parameter(torch.tensor(_logit(float(block["beta"]))))
        self.raw_positive_weight = nn.Parameter(torch.tensor(_inv_softplus(float(block["positive_weight"]))))
        self.raw_hard_fraction = nn.Parameter(torch.tensor(_logit(float(block["hard_negative_fraction"]))))
        if not self.learn_phi:
            for parameter in self.parameters():
                parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(block["phi_lr"]))

    def values(self) -> dict[str, torch.Tensor]:
        if not self.learn_phi:
            ref = self.raw_lambda
            return {
                key: ref.new_tensor(float(val))
                for key, val in self.fixed_values.items()
            }
        return {
            "lambda": F.softplus(self.raw_lambda) + 1e-4,
            "beta": torch.sigmoid(self.raw_beta),
            "positive_weight": F.softplus(self.raw_positive_weight) + 1e-3,
            "hard_fraction": torch.sigmoid(self.raw_hard_fraction),
        }

    def fixed_config(self) -> dict:
        return {
            "learn_phi": bool(self.learn_phi),
            "ridge_lambda": float(self.fixed_values["lambda"]),
            "beta": float(self.fixed_values["beta"]),
            "positive_weight": float(self.fixed_values["positive_weight"]),
            "hard_negative_fraction": float(self.fixed_values["hard_fraction"]),
            "negative_to_positive": int(self.negative_to_positive),
            "negative_keep": str(self.negative_keep),
            "hard_negative_top_k": int(self.hard_negative_top_k),
            "bias_scale": float(self.bias_scale),
        }

    def load_fixed_config(self, cfg: dict) -> None:
        if not isinstance(cfg, dict):
            return
        if "learn_phi" in cfg:
            self.learn_phi = bool(cfg["learn_phi"])
            for parameter in self.parameters():
                parameter.requires_grad_(self.learn_phi)
        if "ridge_lambda" in cfg:
            self.fixed_values["lambda"] = float(cfg["ridge_lambda"])
        if "beta" in cfg:
            self.fixed_values["beta"] = float(cfg["beta"])
        if "positive_weight" in cfg:
            self.fixed_values["positive_weight"] = float(cfg["positive_weight"])
        if "hard_negative_fraction" in cfg:
            self.fixed_values["hard_fraction"] = float(cfg["hard_negative_fraction"])
        if "negative_to_positive" in cfg:
            self.negative_to_positive = int(cfg["negative_to_positive"])
        if "negative_keep" in cfg:
            self.negative_keep = str(cfg["negative_keep"])
        if "hard_negative_top_k" in cfg:
            self.hard_negative_top_k = max(0, int(cfg["hard_negative_top_k"]))
        if "bias_scale" in cfg:
            self.bias_scale = float(cfg["bias_scale"])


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


def background_keep_indices(
    labels: torch.Tensor,
    ratio: int,
    generator: torch.Generator,
    *,
    scores: torch.Tensor | None = None,
    roles: torch.Tensor | None = None,
    keep: str = "random",
    hard_top_k: int = 8,
) -> torch.Tensor:
    """背景多于前景 ratio 倍时截断。random 与 P0 相同；hard_first 先留 R 高分框。"""
    mode = str(keep or "random")
    if mode not in NEGATIVE_KEEP_MODES:
        raise ValueError(f"负框截断方式须为 {sorted(NEGATIVE_KEEP_MODES)}，收到 {mode}")
    fg = labels.reshape(-1) > 0
    keep_fg = torch.where(fg)[0]
    keep_bg = torch.where(~fg)[0]
    quota = max(int(keep_fg.numel()) * int(ratio), 1)
    if int(keep_bg.numel()) <= quota:
        return torch.cat([keep_fg, keep_bg])
    reserved = keep_fg.new_empty((0,), dtype=torch.long)
    if mode == "hard_first":
        if scores is None:
            raise ValueError("hard_first 截断需要当前分类间隔分数")
        ranked = keep_bg
        if roles is not None:
            ranked = keep_bg[roles.reshape(-1)[keep_bg] == 1]
        if int(ranked.numel()) > 0:
            ranked_scores = scores.reshape(-1).to(device=ranked.device, dtype=torch.float32)[ranked]
            take = min(max(int(hard_top_k), 0), int(ranked.numel()), quota)
            if take > 0:
                reserved = ranked[torch.argsort(ranked_scores, descending=True)[:take]]
    remain = quota - int(reserved.numel())
    if remain <= 0:
        return torch.cat([keep_fg, reserved])
    pool = keep_bg
    if int(reserved.numel()) > 0:
        is_reserved = torch.zeros(int(labels.numel()), dtype=torch.bool, device=keep_bg.device)
        is_reserved[reserved] = True
        pool = keep_bg[~is_reserved[keep_bg]]
    if int(pool.numel()) > remain:
        choice = torch.randperm(int(pool.numel()), generator=generator)[:remain]
        pool = pool[choice]
    return torch.cat([keep_fg, reserved, pool])


def equal_replace_reference_negatives(
    chosen: torch.Tensor,
    labels: torch.Tensor,
    roles: torch.Tensor,
    scores: torch.Tensor,
) -> torch.Tensor:
    """从 A 已采背景框出发，用漏掉的高分 R 等量替换普通 R。正框和 Support 负框不变。"""
    chosen = chosen.reshape(-1)
    labels = labels.reshape(-1)
    roles = roles.reshape(-1)
    scores = scores.reshape(-1).to(device=chosen.device, dtype=torch.float32)
    is_fg = labels[chosen] > 0
    is_r = (roles[chosen] == 1) & (labels[chosen] <= 0)
    keep_fg = chosen[is_fg]
    keep_support = chosen[(~is_fg) & (~is_r)]
    quota = int(is_r.sum())
    all_r = ((roles == 1) & (labels <= 0)).nonzero().flatten()
    if quota <= 0 or int(all_r.numel()) <= 0:
        return chosen
    take = min(quota, int(all_r.numel()))
    top = all_r[torch.argsort(scores[all_r], descending=True)[:take]]
    return torch.cat([keep_fg, keep_support, top])


def cap_background(
    features: torch.Tensor,
    labels: torch.Tensor,
    ratio: int,
    generator: torch.Generator,
    *,
    scores: torch.Tensor | None = None,
    roles: torch.Tensor | None = None,
    keep: str = "random",
    hard_top_k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """背景框多于前景的 ratio 倍时按 keep 留下一部分。"""
    chosen = background_keep_indices(
        labels, ratio, generator, scores=scores, roles=roles, keep=keep, hard_top_k=hard_top_k,
    )
    return features[chosen], labels.reshape(-1)[chosen]


def reference_keep_report(
    roles: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    chosen: torch.Tensor,
    *,
    top_k: int = 8,
) -> dict:
    """随机截断前后，R 上当前间隔最高的 top_k 框还剩几条。"""
    kept = set(int(index) for index in chosen.tolist())
    reference_negative = ((roles.reshape(-1) == 1) & (labels.reshape(-1) <= 0)).nonzero().flatten()
    report = {"reference_topk": 0, "reference_topk_kept": 0}
    if int(reference_negative.numel()) <= 0:
        return report
    order = torch.argsort(scores.reshape(-1)[reference_negative], descending=True)[: max(int(top_k), 0)]
    top = reference_negative[order]
    report["reference_topk"] = int(top.numel())
    report["reference_topk_kept"] = int(sum(int(index) in kept for index in top.tolist()))
    return report


def commit_phi_(phi: TranslatePhi) -> dict:
    """在反事实 AP 全部打完之后，再提交已经算好的 φ 梯度。"""
    before = {name: parameter.detach().clone() for name, parameter in phi.named_parameters()}
    grads = {}
    for name, parameter in phi.named_parameters():
        grads[name] = None if parameter.grad is None else float(parameter.grad.detach().abs().sum())
    phi.optimizer.step()
    phi.optimizer.zero_grad(set_to_none=True)
    delta = {
        name: float((parameter.detach() - before[name]).abs().sum())
        for name, parameter in phi.named_parameters()
    }
    return {"grad_l1": grads, "delta_l1": delta, "values": {key: float(value.detach()) for key, value in phi.values().items()}}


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


def _use_uniform_p0_weights(phi: TranslatePhi, values: dict[str, torch.Tensor]) -> bool:
    return (
        not bool(getattr(phi, "learn_phi", True))
        and float(values["hard_fraction"].detach()) == 0.0
        and float(values["positive_weight"].detach()) == 1.0
    )


def fit_class_margin_with_phi_(predictor, features: torch.Tensor, labels: torch.Tensor, phi: TranslatePhi) -> float:
    """用冻结的 V6 φ 写分类头。不更新 φ。"""
    values = phi.values()
    margin_w, margin_b = current_class_margin(predictor)
    if _use_uniform_p0_weights(phi, values):
        sample_weight = None
    else:
        scores = features.detach().float() @ margin_w.reshape(-1) + margin_b
        sample_weight = blend_sample_weight(
            labels, scores, values["hard_fraction"].detach(), values["positive_weight"].detach(),
        ).detach()
    updated_w, updated_b = solve_class_margin(
        features, labels, margin_w, margin_b, values["lambda"].detach(),
        beta=values["beta"].detach(), positive_weight=values["positive_weight"].detach(),
        sample_weight=sample_weight, bias_scale=phi.bias_scale,
    )
    with torch.no_grad():
        _write_margin_(predictor, updated_w, updated_b)
    fg = labels.reshape(-1) > 0
    design = features.detach().float()
    scores = design @ updated_w.detach().float().reshape(-1) + updated_b.detach().float()
    return float(scores[fg].mean() - scores[~fg].mean())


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


def collect_roi_views(detector, records, device, ignore_iou: float, *, allow_query: bool = False, with_roles: bool = False):
    from training.fomaml_roi import prepare_roi_example

    assert_local_records(records, allow_query=allow_query)
    was_training = detector.training
    detector.eval()
    features, labels, roles = [], [], []
    for record in records:
        example = prepare_roi_example(detector, record, device, float(ignore_iou))
        if example is None or int(example.features.shape[0]) == 0:
            continue
        features.append(example.features.detach().float().cpu())
        count = int(example.labels.reshape(-1).shape[0])
        labels.append(example.labels.detach().reshape(-1).cpu())
        roles.append(torch.full((count,), 1 if str(record.get("split_role")) == "R" else 0, dtype=torch.long))
    if was_training:
        detector.train()
    if not features:
        return None
    packed = (torch.cat(features), torch.cat(labels))
    if with_roles:
        return packed[0], packed[1], torch.cat(roles)
    return packed


def _write_margin_(predictor, updated_w: torch.Tensor, updated_b: torch.Tensor) -> None:
    weight = predictor.cls_score.weight
    bias = predictor.cls_score.bias
    weight[1].copy_((updated_w / 2).to(dtype=weight.dtype, device=weight.device))
    weight[0].copy_((-updated_w / 2).to(dtype=weight.dtype, device=weight.device))
    bias[1].copy_((updated_b / 2).to(dtype=bias.dtype, device=bias.device))
    bias[0].copy_((-updated_b / 2).to(dtype=bias.dtype, device=bias.device))


def current_class_margin(predictor) -> tuple[torch.Tensor, torch.Tensor]:
    weight = predictor.cls_score.weight
    bias = predictor.cls_score.bias
    return (weight[1] - weight[0]).detach().float().cpu(), (bias[1] - bias[0]).detach().float().cpu()


def foreground_margin_stats(margin_w: torch.Tensor, margin_b: torch.Tensor, features: torch.Tensor) -> dict:
    """二分类 softmax 下 P(fg)=σ(l1-l0)。"""
    scores = features.detach().float() @ margin_w.float().reshape(-1) + margin_b.float().reshape(())
    return {
        "mean_margin": float(scores.mean()),
        "mean_fg_prob": float(torch.sigmoid(scores).mean()),
    }


def symmetrize_class_head_(predictor) -> dict:
    """只把两行分类权重写成互为相反数，不跑岭回归。间隔 d=l1-l0 保持不变。"""
    margin_w, margin_b = current_class_margin(predictor)
    with torch.no_grad():
        _write_margin_(predictor, margin_w, margin_b)
    return {"applied": True, "reason": "symmetrize_only", "margin_w_l1": float(margin_w.abs().sum()), "margin_b": float(margin_b)}


def translate_class_head_(
    detector,
    records,
    device,
    ignore_iou: float,
    phi: TranslatePhi,
    generator: torch.Generator,
    *,
    query_records=None,
    update_phi: bool = False,
    defer_phi_step: bool = False,
    diagnose_margin: bool = False,
) -> dict:
    """用 Support+R 重写分类头。要更新 φ 时，Query 特征只用于损失，并和拟合共用同一次本地提特征。

    defer_phi_step 时只 backward，等本条 Episode 的反事实 AP 都用当前 φ 打完再 step。
    """
    assert_local_records(records)
    pooled = collect_roi_views(detector, records, device, ignore_iou, with_roles=True)
    if pooled is None:
        return {"applied": False, "reason": "no_boxes", "phi_pending": False}
    features_all, labels_all, roles_all = pooled
    positive = int((labels_all > 0).sum())
    negative = int((labels_all <= 0).sum())
    reference_negative = int(((roles_all == 1) & (labels_all <= 0)).sum())
    info = {
        "applied": False,
        "reason": "",
        "phi_pending": False,
        "positive_boxes": positive,
        "negative_boxes": negative,
        "reference_negative_before_cap": reference_negative,
        "added_gt_boxes": 0,
        "reference_topk_kept": None,
        "symmetrized_on_fail": False,
        "singular": False,
    }
    if positive < 1 or negative < 1:
        info["reason"] = "no_positive" if positive < 1 else "no_negative"
        return info
    predictor = detector.roi_heads.box_predictor
    with torch.no_grad():
        margin_w0 = (predictor.cls_score.weight[1] - predictor.cls_score.weight[0]).detach().float().cpu()
        margin_b0 = (predictor.cls_score.bias[1] - predictor.cls_score.bias[0]).detach().float().cpu()
        all_scores = features_all @ margin_w0.reshape(-1) + margin_b0
    chosen = background_keep_indices(
        labels_all, phi.negative_to_positive, generator,
        scores=all_scores, roles=roles_all,
        keep=phi.negative_keep, hard_top_k=phi.hard_negative_top_k,
    )
    info["negative_keep"] = phi.negative_keep
    info["reference_negative_after_cap"] = int(sum(
        1 for index in chosen.tolist() if int(roles_all[index]) == 1 and float(labels_all[index]) <= 0
    ))
    info.update(reference_keep_report(
        roles_all, labels_all, all_scores, chosen, top_k=int(phi.hard_negative_top_k) or 8,
    ))
    features, labels = features_all[chosen], labels_all[chosen]
    if diagnose_margin:
        info["margin_before"] = foreground_margin_stats(margin_w0, margin_b0, features_all)
        saved_w = predictor.cls_score.weight.detach().clone()
        saved_b = predictor.cls_score.bias.detach().clone()
        with torch.no_grad():
            _write_margin_(predictor, margin_w0, margin_b0)
            after_w, after_b = current_class_margin(predictor)
            info["margin_beta0"] = foreground_margin_stats(after_w, after_b, features_all)
            predictor.cls_score.weight.copy_(saved_w)
            predictor.cls_score.bias.copy_(saved_b)
        info["margin_beta0_delta"] = abs(
            float(info["margin_beta0"]["mean_margin"]) - float(info["margin_before"]["mean_margin"])
        )
        info["fg_prob_beta0_delta"] = abs(
            float(info["margin_beta0"]["mean_fg_prob"]) - float(info["margin_before"]["mean_fg_prob"])
        )
    if update_phi and query_records:
        query = collect_roi_views(detector, query_records, device, ignore_iou, allow_query=True)
        if query is not None:
            margin_w = (predictor.cls_score.weight[1] - predictor.cls_score.weight[0]).detach()
            margin_b = (predictor.cls_score.bias[1] - predictor.cls_score.bias[0]).detach()
            values = phi.values()
            with torch.no_grad():
                scores = features @ margin_w.float().cpu().reshape(-1) + margin_b.float().cpu()
            sample_weight = blend_sample_weight(
                labels, scores, values["hard_fraction"], values["positive_weight"],
            )
            try:
                solved_w, solved_b = solve_class_margin(
                    features, labels, margin_w, margin_b, values["lambda"],
                    beta=values["beta"], positive_weight=values["positive_weight"],
                    sample_weight=sample_weight, bias_scale=phi.bias_scale,
                )
                phi_loss = margin_ranking_loss(query[0], query[1], solved_w, solved_b)
            except (ValueError, torch.linalg.LinAlgError):
                phi_loss = None
            if phi_loss is not None and bool(phi_loss.requires_grad):
                phi.optimizer.zero_grad(set_to_none=True)
                phi_loss.backward()
                if defer_phi_step:
                    info["phi_pending"] = True
                else:
                    phi.optimizer.step()
                    phi.optimizer.zero_grad(set_to_none=True)
            del query, phi_loss
    values = phi.values()
    with torch.no_grad():
        margin_w = predictor.cls_score.weight[1] - predictor.cls_score.weight[0]
        margin_b = predictor.cls_score.bias[1] - predictor.cls_score.bias[0]
        if _use_uniform_p0_weights(phi, values):
            sample_weight = None
        else:
            scores = features @ margin_w.detach().float().cpu().reshape(-1) + margin_b.detach().float().cpu()
            sample_weight = blend_sample_weight(
                labels, scores, values["hard_fraction"].detach(), values["positive_weight"].detach(),
            ).detach()
        try:
            updated_w, updated_b = solve_class_margin(
                features, labels, margin_w, margin_b, values["lambda"].detach(),
                beta=values["beta"].detach(), positive_weight=values["positive_weight"].detach(),
                sample_weight=sample_weight, bias_scale=phi.bias_scale,
            )
        except (ValueError, torch.linalg.LinAlgError):
            info["reason"] = "singular"
            info["singular"] = True
            info["symmetrized_on_fail"] = True
            _write_margin_(predictor, margin_w.detach().float().cpu(), margin_b.detach().float().cpu())
            info["applied"] = True
            info["boxes"] = int(chosen.numel())
            return info
        _write_margin_(predictor, updated_w, updated_b)
        if diagnose_margin:
            info["margin_after"] = foreground_margin_stats(updated_w.detach().cpu(), updated_b.detach().cpu(), features_all)
    del features, labels, features_all, labels_all
    info["applied"] = True
    info["reason"] = ""
    info["boxes"] = int(chosen.numel())
    return info


def goodness_module_utilities(
    plans: list[dict],
    loo_modules: list[str],
    goodness,
    *,
    full_value: float | None = None,
) -> tuple[dict, dict, dict]:
    """goodness 越大越好（AP50）。已注入：全开减去掉该模块；未注入：加上该模块减全开。

    调用方已经在全开权重上算过 AP 时传入 full_value，避免把同一条臂再适应一次。
    """
    full = {}
    by_module = {plan["module"]: plan for plan in plans}
    for plan in plans:
        if plan.get("inject"):
            full.update(plan["named"])
    if full_value is None:
        full_value = float(goodness(full))
    else:
        full_value = float(full_value)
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
