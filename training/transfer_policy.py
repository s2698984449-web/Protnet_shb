"""条件化模块知识迁移 v6。

相似度只负责召回；MLP 选卡、硬门控 z、强度 ρ。
动作 a_m=(z_m, c_m, ρ_m)：z_m=0 时注入严格为 0。
Where / Box 默认锁住。Class 卡不进 Support 一步，只作为坐标转换的先验。
门控标签是翻译之后的 Query ΔAP50。不加载 v5.6–v5.8 的决策权重。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.retrieval_memory import MODULES, load_retrieval_config

_EPS = 1e-12
POLICY_KIND = "conditional_transfer_v6"
COMPATIBLE_POLICY_KINDS = frozenset({"conditional_transfer_v6"})
UTILITY_FEATURE_DIM = 4  # mean, std, log1p(count), neg_rate
# cos(g,d), ⟨g,d⟩/‖g‖, ‖d_⊥‖/‖d‖, log‖d‖, log‖g‖
ALIGN_FEATURE_DIM = 5
# 分项一阶可用的 Query 损失名（与 live_detection_loss_parts 对齐）。
FO_PART_NAMES = frozenset({
    "where", "roi", "positive", "ranking", "hard_negative", "localization", "roi_total", "total",
})

# Backbone → Where → RoiFeature → Class / Box
UPSTREAM_OF: dict[str, tuple[str, ...]] = {
    "Backbone": (),
    "Where": ("Backbone",),
    "RoiFeature": ("Backbone", "Where"),
    "Box": ("Backbone", "Where", "RoiFeature"),
    "Class": ("Backbone", "Where", "RoiFeature"),
}
MAX_UPSTREAM = 3


def upstream_slot_dim(key_dim: int) -> int:
    """每个上游模块：selected_key_embed[key_dim] + ρ + z。"""
    return int(key_dim) + 2


def upstream_state_dim(key_dim: int) -> int:
    return MAX_UPSTREAM * upstream_slot_dim(key_dim)


def smooth_utility_features(
    stats: dict | None,
    *,
    prior_count: float = 8.0,
    prior_mean: float = 0.0,
    prior_neg_rate: float = 0.5,
) -> torch.Tensor:
    """少量记录时向先验收缩：均值、标准差、log(1+count)、负迁移率。"""
    stats = stats or {}
    count = float(stats.get("count") or 0.0)
    raw_mean = float(stats.get("ema") if stats.get("ema") is not None else stats.get("mean") or 0.0)
    raw_var = float(stats.get("variance") or 0.0)
    raw_neg = float(stats.get("neg_rate") or prior_neg_rate)
    strength = count / (count + float(prior_count))
    mean = (1.0 - strength) * float(prior_mean) + strength * raw_mean
    if count > 1.0:
        sample_var = max(raw_var / max(count - 1.0, 1.0), 0.0)
    else:
        sample_var = 0.0
    std = math.sqrt((1.0 - strength) * 1.0 + strength * sample_var)
    neg = (1.0 - strength) * float(prior_neg_rate) + strength * raw_neg
    return torch.tensor(
        [mean, std, math.log1p(count), neg],
        dtype=torch.float32,
    )


def mix_selected_key_embed(
    card_weights: torch.Tensor,
    candidate_keys: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """用 Softmax 选卡权重对候选签名做软混合，得到本模块实际选用的卡片嵌入。"""
    keys = candidate_keys.detach().float()
    weights = card_weights.float().reshape(-1)
    if keys.ndim != 2:
        raise ValueError("candidate_keys 必须是 [K, key_dim]")
    if int(weights.numel()) != int(keys.shape[0]):
        raise ValueError("选卡权重与候选签名数量不一致")
    if int(mask.sum()) == 0:
        return torch.zeros(keys.shape[-1], dtype=torch.float32)
    return (weights.unsqueeze(1) * keys).sum(dim=0)


def encode_upstream_state(
    prior_plans: dict[str, dict],
    module: str,
    *,
    key_dim: int = 64,
) -> torch.Tensor:
    """上游已选卡片签名嵌入 + ρ + 硬门控 z，供下游条件化。"""
    slot = upstream_slot_dim(key_dim)
    parts: list[torch.Tensor] = []
    for name in UPSTREAM_OF[module]:
        plan = prior_plans.get(name) or {}
        embed = plan.get("selected_key_embed")
        if embed is None:
            embed = torch.zeros(key_dim, dtype=torch.float32)
        else:
            embed = embed.detach().float().reshape(-1)
            if int(embed.numel()) > key_dim:
                embed = embed[:key_dim]
            elif int(embed.numel()) < key_dim:
                embed = F.pad(embed, (0, key_dim - int(embed.numel())))
        rho = plan.get("rho")
        rho_v = float(rho.detach()) if torch.is_tensor(rho) else float(plan.get("rho") or 0.0)
        z = plan.get("borrow_gate")
        if torch.is_tensor(z):
            z_v = float(z.detach())
        else:
            z_v = float(plan.get("z_hard") or 0.0)
        parts.append(torch.cat([embed, torch.tensor([rho_v, z_v], dtype=torch.float32)]))
    while len(parts) < MAX_UPSTREAM:
        parts.append(torch.zeros(slot, dtype=torch.float32))
    return torch.cat(parts[:MAX_UPSTREAM])


def hard_borrow_gate(
    null_logit: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (z_ste, z_hard, p_null)。前向硬门控，反向走 (1-p_null)。"""
    p_null = torch.sigmoid(null_logit)
    z_soft = 1.0 - p_null
    z_hard = (p_null < float(threshold)).to(dtype=z_soft.dtype)
    z_ste = z_hard + z_soft - z_soft.detach()
    return z_ste, z_hard, p_null


def card_support_align_features(
    grad: torch.Tensor,
    direction: torch.Tensor,
) -> torch.Tensor:
    """Support 侧逐卡对齐特征（全部 stop-grad 友好：调用方应对输入 detach）。

    返回 [cos, ⟨g,d⟩/‖g‖, ‖d_⊥‖/‖d‖, log‖d‖, log‖g‖]。
    正交分量表示卡在 Support 步之外可能带来的新方向；不对齐就借。
    """
    g = grad.detach().float().reshape(-1)
    d = direction.detach().float().reshape(-1)
    if int(g.numel()) != int(d.numel()):
        raise AssertionError("对齐特征要求梯度与卡向量同维")
    g_norm = torch.linalg.vector_norm(g).clamp_min(_EPS)
    d_norm = torch.linalg.vector_norm(d).clamp_min(_EPS)
    dot = torch.dot(g, d)
    cos = dot / (g_norm * d_norm)
    scaled = dot / g_norm
    u_g = g / g_norm
    d_par = torch.dot(d, u_g) * u_g
    orth = torch.linalg.vector_norm(d - d_par) / d_norm
    return torch.stack(
        [
            cos,
            scaled,
            orth,
            torch.log(d_norm),
            torch.log(g_norm),
        ]
    )


def aggregate_align_features(align: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """对有效卡做 mean∥max 聚合，供 Null 头使用。"""
    feats = align.detach().float()
    if feats.ndim != 2 or int(feats.shape[-1]) != ALIGN_FEATURE_DIM:
        raise ValueError(f"align 须为 [K, {ALIGN_FEATURE_DIM}]")
    mask_f = mask.bool().reshape(-1)
    if int(mask_f.sum()) == 0:
        return torch.zeros(ALIGN_FEATURE_DIM * 2, dtype=torch.float32)
    valid = feats[mask_f]
    return torch.cat([valid.mean(dim=0), valid.max(dim=0).values], dim=0)


class ConditionalTransferMLP(nn.Module):
    """低维归一化标量直通 + 压缩上下文；输出选卡 logits、独立 Null logit、标量 ρ。

    v5.6：把 64 维 key 与 272 维 upstream 先压到 16 维并 LayerNorm，
    让 12 维每卡核心标量（sim/norm/diff/util/align）和 17 维门控摘要不再被高维噪声淹没。
    """

    def __init__(
        self,
        key_dim: int = 64,
        hidden: int = 128,
        max_candidates: int = 4,
        null_p_init: float = 0.5,
    ):
        super().__init__()
        self.key_dim = int(key_dim)
        self.max_candidates = int(max_candidates)
        self.utility_dim = UTILITY_FEATURE_DIM
        self.align_dim = ALIGN_FEATURE_DIM
        self.upstream_dim = upstream_state_dim(self.key_dim)
        self.scalar_dim = 3 + self.utility_dim + self.align_dim  # sim, norm, diff, util[4], align[5] = 12
        self.summary_dim = 3 + self.utility_dim + self.align_dim * 2  # sim_max/mean, diff_min, util_mean, align_mean/max = 17
        self.ctx_dim = 16
        self.module_emb = nn.Embedding(len(MODULES), self.ctx_dim)
        self.key_proj = nn.Sequential(
            nn.Linear(self.key_dim, self.ctx_dim),
            nn.LayerNorm(self.ctx_dim),
            nn.ReLU(inplace=True),
        )
        self.upstream_proj = nn.Sequential(
            nn.Linear(self.upstream_dim, self.ctx_dim),
            nn.LayerNorm(self.ctx_dim),
            nn.ReLU(inplace=True),
        )
        self.scalar_norm = nn.LayerNorm(self.scalar_dim)
        self.summary_norm = nn.LayerNorm(self.summary_dim)
        in_dim = self.scalar_dim + self.ctx_dim * 3  # 12 + 48 = 60
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
        )
        self.score_head = nn.Linear(hidden, 1)
        # Null 与 ρ 均直连归一化后的门控标量摘要，避免退化成与任务无关的常数偏置。
        null_direct_dim = self.summary_dim + self.ctx_dim * 3  # 17 + 48 = 65
        self.null_direct = nn.Sequential(
            nn.Linear(null_direct_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
        )
        self.null_fuse = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
        )
        # v5.7：每模块独立 null 输出，避免共享 bias 被某一模块负样本拖进全拒。
        self.null_head = nn.Linear(hidden, len(MODULES))
        p_null = min(max(float(null_p_init), 1e-4), 1.0 - 1e-4)
        nn.init.constant_(self.null_head.bias, math.log(p_null / (1.0 - p_null)))
        self.rho_fuse = nn.Sequential(
            nn.Linear(hidden + self.summary_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
        )
        self.rho_head = nn.Linear(hidden, 1)

    def _fit_key(self, key: torch.Tensor) -> torch.Tensor:
        key = key.detach().float().reshape(-1)
        if int(key.numel()) == self.key_dim:
            return key
        if int(key.numel()) > self.key_dim:
            return key[: self.key_dim]
        return F.pad(key, (0, self.key_dim - int(key.numel())))

    def forward(
        self,
        task_key: torch.Tensor,
        candidate_sims: torch.Tensor,
        candidate_norms: torch.Tensor,
        candidate_key_diffs: torch.Tensor,
        candidate_utilities: torch.Tensor,
        module: str,
        candidate_mask: torch.Tensor,
        upstream_state: torch.Tensor,
        candidate_align: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (card_logits[K], null_logit, rho_raw)。align 必须已 stop-grad。"""
        if module not in MODULES:
            raise ValueError(f"未知模块：{module}")
        module_index = MODULES.index(module)
        key = self._fit_key(task_key)
        emb = self.module_emb.weight[module_index]
        sims = candidate_sims.detach().float().reshape(-1)
        norms = candidate_norms.detach().float().reshape(-1)
        diffs = candidate_key_diffs.detach().float().reshape(-1)
        utilities = candidate_utilities.detach().float()
        if utilities.ndim == 1:
            utilities = utilities.reshape(self.max_candidates, self.utility_dim)
        mask = candidate_mask.bool().reshape(-1)
        upstream = upstream_state.detach().float().reshape(-1)
        if int(upstream.numel()) != self.upstream_dim:
            if int(upstream.numel()) > self.upstream_dim:
                upstream = upstream[: self.upstream_dim]
            else:
                upstream = F.pad(upstream, (0, self.upstream_dim - int(upstream.numel())))
        if candidate_align is None:
            align = torch.zeros(self.max_candidates, self.align_dim, dtype=torch.float32)
        else:
            align = candidate_align.detach().float()
            if align.ndim == 1:
                align = align.reshape(self.max_candidates, self.align_dim)
        if sims.numel() != self.max_candidates:
            raise ValueError("候选相似度长度必须等于 max_candidates")
        if int(utilities.shape[0]) != self.max_candidates or int(utilities.shape[-1]) != self.utility_dim:
            raise ValueError("候选效用特征形状必须是 [K, 4]")
        if int(align.shape[0]) != self.max_candidates or int(align.shape[-1]) != self.align_dim:
            raise ValueError(f"候选对齐特征形状必须是 [K, {self.align_dim}]")
        key_ctx = self.key_proj(key)
        up_ctx = self.upstream_proj(upstream)
        shared_ctx = torch.cat([key_ctx, emb, up_ctx], dim=0)
        scores = []
        pooled = []
        for index in range(self.max_candidates):
            scalars = self.scalar_norm(torch.cat(
                [
                    sims[index].reshape(1), norms[index].reshape(1), diffs[index].reshape(1),
                    utilities[index].reshape(-1), align[index].reshape(-1),
                ],
                dim=0,
            ))
            hidden = self.trunk(torch.cat([scalars, shared_ctx], dim=0))
            pooled.append(hidden)
            logit = self.score_head(hidden).reshape(())
            if not bool(mask[index]):
                logit = logit - 1e6
            scores.append(logit)
        stacked = torch.stack(pooled)
        card_logits = torch.stack(scores)
        mask_f = mask.to(dtype=stacked.dtype).unsqueeze(1)
        mask_sum = mask_f.sum().clamp_min(1.0)
        cand_context = (stacked * mask_f).sum(dim=0) / mask_sum
        if int(mask.sum()) == 0:
            cand_context = torch.zeros_like(cand_context)
            sim_max = sims.new_zeros(1)
            sim_mean = sims.new_zeros(1)
            diff_min = diffs.new_zeros(1)
            util_mean = utilities.new_zeros(self.utility_dim)
        else:
            valid_sims = sims[mask]
            valid_diffs = diffs[mask]
            sim_max = valid_sims.max().reshape(1)
            sim_mean = valid_sims.mean().reshape(1)
            diff_min = valid_diffs.min().reshape(1)
            util_mean = utilities[mask].mean(dim=0)
        align_agg = aggregate_align_features(align, mask)
        gate_summary = self.summary_norm(
            torch.cat([sim_max, sim_mean, diff_min, util_mean, align_agg], dim=0)
        )
        direct = self.null_direct(torch.cat([gate_summary, shared_ctx], dim=0))
        null_context = self.null_fuse(torch.cat([cand_context, direct], dim=0))
        null_logit = self.null_head(null_context).reshape(-1)[module_index]
        rho_context = self.rho_fuse(torch.cat([cand_context, gate_summary], dim=0))
        rho_raw = self.rho_head(rho_context).reshape(())
        return card_logits, null_logit, rho_raw


class ApUtilityHead(nn.Module):
    """由各模块决策摘要预测 AP50/AP75 差及其不确定性（与损失效用分账）。"""

    def __init__(self, module_count: int = 5, hidden: int = 64):
        super().__init__()
        in_dim = int(module_count) * 4  # rho, z, p_null, sim_max
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 4),  # mu50, log_sigma50, mu75, log_sigma75
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.net(features.float().reshape(1, -1)).reshape(-1)
        return {
            "mu_ap50": raw[0],
            "log_sigma_ap50": raw[1],
            "mu_ap75": raw[2],
            "log_sigma_ap75": raw[3],
        }


def plan_decision_features(plans: list[dict]) -> torch.Tensor:
    """拼装 AP 效用头输入；不含产品名。"""
    rows = []
    by_module = {plan["module"]: plan for plan in plans}
    for module in MODULES:
        plan = by_module.get(module) or {}
        rho = plan.get("rho")
        rho_v = float(rho.detach()) if torch.is_tensor(rho) else float(plan.get("rho") or 0.0)
        z_v = float(plan.get("z_hard") or 0.0)
        p_null = float(plan.get("null_probability") or 1.0)
        sim = float(plan.get("sim_max") or 0.0)
        rows.extend([rho_v, z_v, p_null, sim])
    return torch.tensor(rows, dtype=torch.float32)


def ap_utility_nll(
    prediction: dict[str, torch.Tensor],
    target_ap50: float,
    target_ap75: float | None = None,
) -> torch.Tensor:
    """高斯负对数似然；缺 AP75 时只监督 AP50。"""
    loss = _gaussian_nll(prediction["mu_ap50"], prediction["log_sigma_ap50"], float(target_ap50))
    if target_ap75 is not None:
        loss = loss + _gaussian_nll(prediction["mu_ap75"], prediction["log_sigma_ap75"], float(target_ap75))
    return loss


def _gaussian_nll(mu: torch.Tensor, log_sigma: torch.Tensor, target: float) -> torch.Tensor:
    sigma = F.softplus(log_sigma) + 1e-3
    err = mu - float(target)
    return 0.5 * (err * err) / (sigma * sigma) + torch.log(sigma)


def risk_constrained_score(
    mu: float,
    log_sigma: float,
    *,
    risk_lambda: float = 1.0,
) -> float:
    """Score = μ − λσ；不足覆盖风险时调用方选 Null。"""
    sigma = float(F.softplus(torch.tensor(float(log_sigma))) + 1e-3)
    return float(mu) - float(risk_lambda) * sigma


class TransferPolicyController:
    """Top-K 召回后由 MLP 决策；硬 z 与 ρ 分离。"""

    def __init__(self, config: dict | None = None):
        config = load_retrieval_config() if config is None else config
        self.rho_max = float(config.get("rho_max", 0.3))
        if not 0 < self.rho_max <= 1:
            raise ValueError("ρ 上限必须在 (0, 1]")
        raw_rho_map = config.get("rho_max_by_module") or {}
        if not isinstance(raw_rho_map, dict):
            raise ValueError("rho_max_by_module 须为 {module: float}")
        self.rho_max_by_module: dict[str, float] = {module: self.rho_max for module in MODULES}
        for module, value in raw_rho_map.items():
            name = str(module)
            if name not in MODULES:
                raise ValueError(f"rho_max_by_module 含未知模块：{name}")
            cap = float(value)
            if not 0.0 < cap <= 1.0:
                raise ValueError(f"rho_max_by_module[{name}] 必须在 (0, 1]，收到 {cap}")
            self.rho_max_by_module[name] = cap
        self.utility_prior_count = float(config.get("utility_prior_count", 8.0))
        self.null_eval_threshold = float(config.get("null_eval_threshold", 0.5))
        self.key_dim = int(config.get("pca_dim", 64))
        self.max_candidates = int(config.get("max_top_k", 4))
        loo = config.get("module_loo") or {}
        self.loo_enabled = bool(loo.get("enabled", True))
        self.loo_modules_per_step = max(1, int(loo.get("modules_per_step", 1)))
        self.force_close_prob = float(loo.get("force_close_prob", 0.25))
        if not 0.0 <= self.force_close_prob <= 1.0:
            raise ValueError("module_loo.force_close_prob 必须在 [0, 1]")
        probes = loo.get("rho_probes")
        if probes is None:
            probes = [0.1, 0.2, 0.3]
        self.rho_probes = [float(value) for value in probes]
        for value in self.rho_probes:
            if not 0.0 < value <= self.rho_max + 1e-8:
                raise ValueError(f"module_loo.rho_probes 须在 (0, rho_max]，收到 {value}")
        self.rho_pairwise = bool(loo.get("rho_pairwise", True))
        self.card_probe = bool(loo.get("card_probe", True))
        self.card_pairwise = bool(loo.get("card_pairwise", True))
        # 每步只做 ρ 或卡其一，把 outer 反事实适配次数砍半。
        self.probe_alternate = bool(loo.get("probe_alternate", True))
        # 相对死区：ε = max(EMA, rho_deadzone_rel * max(|Ua|,|Ub|))；不再做同 RNG 双评。
        self.rho_deadzone_rel = float(loo.get("rho_deadzone_rel", 0.05))
        if self.rho_deadzone_rel < 0.0:
            raise ValueError("module_loo.rho_deadzone_rel 必须 ≥ 0")
        # v5.2：对 null_logit 做符号边际监督，纠正留出 null_p≈0.49 卡阈值。
        self.null_sign_refuse_weight = float(loo.get("null_sign_refuse_weight", 2.0))
        self.null_sign_accept_weight = float(loo.get("null_sign_accept_weight", 1.0))
        self.null_sign_margin = float(loo.get("null_sign_margin", 0.5))
        if self.null_sign_refuse_weight < 0.0 or self.null_sign_accept_weight < 0.0:
            raise ValueError("module_loo.null_sign_*_weight 必须 ≥ 0")
        if self.null_sign_margin < 0.0:
            raise ValueError("module_loo.null_sign_margin 必须 ≥ 0")
        # 卡 Softmax 温度 <1 更锐；配对项可加权。
        self.card_temperature = float(loo.get("card_temperature", 0.5))
        if self.card_temperature <= 0.0:
            raise ValueError("module_loo.card_temperature 必须 > 0")
        # 0 表示全候选 Softmax。析因里 Top-1 没有稳定优于 4 卡，且有单条大幅回撤。
        self.card_sparse_top_k = int(loo.get("card_sparse_top_k", 0))
        if self.card_sparse_top_k < 0 or self.card_sparse_top_k > self.max_candidates:
            raise ValueError("module_loo.card_sparse_top_k 必须在 [0, max_top_k]")
        raw_locked = config.get("locked_modules") or []
        self.locked_modules = tuple(dict.fromkeys(str(name) for name in raw_locked))
        unknown_locked = set(self.locked_modules) - set(MODULES)
        if unknown_locked:
            raise ValueError(f"locked_modules 含未知模块：{sorted(unknown_locked)}")
        raw_prior = config.get("prior_modules") or []
        self.prior_modules = tuple(dict.fromkeys(str(name) for name in raw_prior))
        unknown_prior = set(self.prior_modules) - set(MODULES)
        if unknown_prior:
            raise ValueError(f"prior_modules 含未知模块：{sorted(unknown_prior)}")
        overlap = set(self.prior_modules) & set(self.locked_modules)
        if overlap:
            raise ValueError(f"模块不能同时锁住又当先验：{sorted(overlap)}")
        self.prior_rho = float(config.get("prior_rho", 0.1))
        if self.prior_rho <= 0.0:
            raise ValueError("prior_rho 必须 > 0")
        block = config.get("translate") or {}
        self.translate_enabled = bool(block.get("enabled", False))
        self.translate_ap_labels = bool(self.translate_enabled and block.get("ap_labels", False))
        self.translate_learn_phi = bool(self.translate_enabled and block.get("learn_phi", False))
        self.phi_warmup_epochs = max(0, int(block.get("phi_warmup_epochs", 0)))
        self.neutral_bank_features = bool(config.get("neutral_bank_features", False))
        self.null_p_init = float(config.get("null_p_init", 0.5))
        if not 0.0 < self.null_p_init < 1.0:
            raise ValueError("null_p_init 必须在 (0, 1)")
        self.borrow_rate_warmup_epochs = max(0, int((config.get("first_order") or {}).get("borrow_rate_warmup_epochs", 0)))
        from training.coordinate_translate import TranslatePhi

        self.translate_phi = TranslatePhi(block if block else None)
        self.card_pair_loss_weight = float(loo.get("card_pair_loss_weight", 2.0))
        if self.card_pair_loss_weight < 0.0:
            raise ValueError("module_loo.card_pair_loss_weight 必须 ≥ 0")
        # 是否把 LOO/卡探针损失效用回写到卡片；冻结 θ 诊断显示其与 AP 反号，默认开、可关。
        self.card_utility_credit = bool(config.get("card_utility_credit", True))
        # ψ Adam 梯度累积步数：缓解每步只监督 1 个模块的高方差。
        self.policy_grad_accum_steps = max(1, int(config.get("policy_grad_accum_steps", 1)))
        self._policy_accum_count = 0
        fo = config.get("first_order") or {}
        # 稠密一阶可按模块白名单监督；日志 corr 需足够多有效卡。
        self.fo_enabled = bool(fo.get("enabled", True))
        self.fo_feed_policy = bool(fo.get("feed_policy", True))
        self.fo_supervise = bool(fo.get("supervise", False))
        raw_modules = fo.get("supervise_modules")
        if raw_modules is None:
            raw_modules = ["Backbone", "RoiFeature"]
        self.fo_supervise_modules = {str(name) for name in raw_modules}
        unknown = self.fo_supervise_modules - set(MODULES)
        if unknown:
            raise ValueError(f"first_order.supervise_modules 含未知模块：{sorted(unknown)}")
        self.fo_corr_min_cards = max(2, int(fo.get("corr_min_cards", 3)))
        self.fo_card_loss_weight = float(fo.get("card_loss_weight", 0.1))
        self.fo_gate_loss_weight = float(fo.get("gate_loss_weight", 0.1))
        self.fo_listwise_tau = float(fo.get("listwise_tau", 0.1))
        self.fo_gate_deadzone = float(fo.get("gate_deadzone", 5e-4))
        self.fo_null_sign_scale = float(fo.get("null_sign_scale", 0.0))
        self.fo_borrow_rate_min = float(fo.get("borrow_rate_min", 0.20))
        self.fo_borrow_rate_max = float(fo.get("borrow_rate_max", 0.95))
        self.fo_borrow_rate_stop = bool(fo.get("borrow_rate_stop", False))
        if self.fo_card_loss_weight < 0.0 or self.fo_gate_loss_weight < 0.0:
            raise ValueError("first_order.*_loss_weight 必须 ≥ 0")
        if self.fo_listwise_tau <= 0.0:
            raise ValueError("first_order.listwise_tau 必须 > 0")
        if self.fo_gate_deadzone < 0.0:
            raise ValueError("first_order.gate_deadzone 必须 ≥ 0")
        if self.fo_null_sign_scale < 0.0:
            raise ValueError("first_order.null_sign_scale 必须 ≥ 0")
        if not 0.0 <= self.fo_borrow_rate_min <= self.fo_borrow_rate_max <= 1.0:
            raise ValueError("first_order.borrow_rate_min/max 须满足 0≤min≤max≤1")
        # 模块→分项：用更贴近 AP 的损失子项造稠密标签；空=仍用全损失。
        raw_parts = fo.get("label_parts") or {}
        if not isinstance(raw_parts, dict):
            raise ValueError("first_order.label_parts 须为 {module: [part,...]}")
        self.fo_label_parts: dict[str, tuple[str, ...]] = {}
        for module, parts in raw_parts.items():
            name = str(module)
            if name not in MODULES:
                raise ValueError(f"first_order.label_parts 含未知模块：{name}")
            if not parts:
                raise ValueError(f"first_order.label_parts[{name}] 不能为空")
            cleaned = tuple(str(part) for part in parts)
            unknown_parts = set(cleaned) - FO_PART_NAMES
            if unknown_parts:
                raise ValueError(f"first_order.label_parts[{name}] 含未知分项：{sorted(unknown_parts)}")
            self.fo_label_parts[name] = cleaned
        # 注入否决只能用 Support 分项梯度（留出不可读 Query）；训练与留出同一路径。
        self.fo_inject_parts_gate = bool(fo.get("inject_parts_gate", False))
        raw_gate_modules = fo.get("gate_loss_modules")
        if raw_gate_modules is None:
            raw_gate_modules = sorted(self.fo_label_parts)
        self.fo_gate_loss_modules = {str(name) for name in raw_gate_modules}
        unknown_gate = self.fo_gate_loss_modules - set(MODULES)
        if unknown_gate:
            raise ValueError(f"first_order.gate_loss_modules 含未知模块：{sorted(unknown_gate)}")
        package = config.get("package_select") or {}
        self.package_select_enabled = bool(package.get("enabled", False))
        self.package_select_rho = float(package.get("rho", 0.1))
        self.package_select_slots = max(1, int(package.get("slots", 2)))
        self.package_select_deadzone = float(package.get("deadzone", 0.005))
        self.package_select_loss_weight = float(package.get("loss_weight", 1.0))
        self.package_select_weight_mode = str(package.get("weight_mode", "magnitude"))
        if self.package_select_weight_mode not in {"magnitude", "uniform"}:
            raise ValueError(
                f"package_select.weight_mode 须为 magnitude 或 uniform，收到 {self.package_select_weight_mode}"
            )
        self.package_select_magnitude_cap = float(package.get("magnitude_cap", 0.10))
        self.package_select_magnitude_scale = float(package.get("magnitude_scale", 0.02))
        if self.package_select_rho <= 0.0:
            raise ValueError("package_select.rho 必须 > 0")
        if self.package_select_deadzone < 0.0 or self.package_select_loss_weight < 0.0:
            raise ValueError("package_select.deadzone/loss_weight 必须 ≥ 0")
        if self.package_select_magnitude_cap <= 0.0 or self.package_select_magnitude_scale <= 0.0:
            raise ValueError("package_select.magnitude_cap/magnitude_scale 必须 > 0")
        if self.package_select_slots > self.max_candidates:
            raise ValueError("package_select.slots 不能超过 max_top_k")
        exact = config.get("exact_gate") or {}
        # 精确 LOO/Add-One 效用直接监督 null_logit；支持 magnitude（对称截顶幅度加权）或 class_balance。
        # 五选一开启时强制关掉，避免与整套 AP 标签抢梯度。
        self.exact_gate_enabled = bool(exact.get("enabled", True)) and not self.package_select_enabled
        self.exact_gate_loss_weight = float(exact.get("loss_weight", 1.0))
        self.exact_gate_deadzone = float(exact.get("deadzone", 1e-4))
        self.exact_gate_weight_mode = str(exact.get("weight_mode", "class_balance"))
        if self.exact_gate_weight_mode not in {"class_balance", "magnitude"}:
            raise ValueError(f"exact_gate.weight_mode 须为 class_balance 或 magnitude，收到 {self.exact_gate_weight_mode}")
        self.exact_gate_magnitude_cap = float(exact.get("magnitude_cap", 0.10))
        self.exact_gate_magnitude_scale = float(exact.get("magnitude_scale", 0.02))
        if self.exact_gate_magnitude_cap <= 0.0 or self.exact_gate_magnitude_scale <= 0.0:
            raise ValueError("exact_gate.magnitude_cap/magnitude_scale 必须 > 0")
        self.exact_gate_negative_multiplier = float(exact.get("negative_multiplier", 1.0))
        if self.exact_gate_negative_multiplier < 1.0:
            raise ValueError("exact_gate.negative_multiplier 必须 ≥ 1")
        self.exact_gate_max_class_weight = float(exact.get("max_class_weight", 4.0))
        if self.exact_gate_loss_weight < 0.0 or self.exact_gate_deadzone < 0.0:
            raise ValueError("exact_gate.loss_weight/deadzone 必须 ≥ 0")
        if self.exact_gate_max_class_weight < 1.0:
            raise ValueError("exact_gate.max_class_weight 必须 ≥ 1")
        self._exact_gate_counts = {module: [0, 0] for module in MODULES}
        self._loo_cursor = 0
        self._rho_probe_cursor = 0
        self._rho_pair_cursor = 0
        self._card_probe_cursor = 0
        self._card_pair_cursor = 0
        self._probe_noise_eps = 0.0
        self._probe_phase_by_module = {module: 0 for module in MODULES}
        self._policy_step_count = 0
        self.last_policy_step = None
        ap_cfg = config.get("ap_utility") or {}
        # AP Head 默认隔离：不进主决策损失；every_n=0 关闭训练步。
        self.ap_utility_enabled = bool(ap_cfg.get("enabled", False))
        self.ap_utility_every_n_steps = max(0, int(ap_cfg.get("every_n_steps", 0)))
        self.policy = ConditionalTransferMLP(
            key_dim=self.key_dim,
            hidden=int(config.get("policy_hidden", 128)),
            max_candidates=self.max_candidates,
            null_p_init=self.null_p_init,
        )
        self.ap_head = ApUtilityHead(module_count=len(MODULES), hidden=int(ap_cfg.get("hidden", 64)))
        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.ap_head.parameters()),
            lr=float(config.get("policy_adam_lr", 0.001)),
        )

    def begin_policy_backward(self) -> None:
        """累积首步清空梯度；中间步保留。"""
        if int(self._policy_accum_count) == 0:
            self.optimizer.zero_grad(set_to_none=True)

    def finish_policy_backward(self, loss: torch.Tensor) -> None:
        """按 policy_grad_accum_steps 缩放后反传；满窗口再 step。"""
        self.last_policy_step = None
        scale = float(max(1, int(self.policy_grad_accum_steps)))
        (loss / scale).backward()
        self._policy_accum_count = int(self._policy_accum_count) + 1
        if int(self._policy_accum_count) >= int(self.policy_grad_accum_steps):
            self._commit_policy_step()

    def flush_policy_grads(self) -> dict | None:
        """epoch 结束时若还有未满的累积窗口，强制 step。空窗口不改 last_policy_step。"""
        if int(self._policy_accum_count) <= 0:
            return None
        return self._commit_policy_step()

    def _commit_policy_step(self) -> dict:
        """真正 optimizer.step() 时记下学习率和参数变化。"""
        before = {name: parameter.detach().clone() for name, parameter in self.policy.named_parameters()}
        lr = float(self.optimizer.param_groups[0]["lr"])
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._policy_accum_count = 0
        self._policy_step_count = int(self._policy_step_count) + 1
        delta = 0.0
        bias_delta = 0.0
        for name, parameter in self.policy.named_parameters():
            change = float((parameter.detach() - before[name]).abs().sum())
            delta += change
            if name == "null_head.bias":
                bias_delta = change
        report = {
            "step": int(self._policy_step_count),
            "lr": lr,
            "delta_l1": delta,
            "null_bias_delta": bias_delta,
            "null_bias": [float(value) for value in self.policy.null_head.bias.detach().reshape(-1).tolist()],
        }
        self.last_policy_step = report
        return report

    def fo_supervises(self, module: str) -> bool:
        """是否对该模块施加稠密一阶辅助损失。"""
        return bool(self.fo_enabled) and bool(self.fo_supervise) and module in self.fo_supervise_modules

    def fo_parts_for(self, module: str) -> tuple[str, ...] | None:
        """该模块稠密标签、精确门控标签与注入否决用的损失分项；None 表示全损失。"""
        parts = self.fo_label_parts.get(module)
        return None if not parts else tuple(parts)

    def exact_gate_class_weights(self, module: str) -> tuple[float, float]:
        """按该模块累计正负标签数给 (w_pos, w_neg)，Laplace 平滑并截断。"""
        pos, neg = self._exact_gate_counts.get(module, [0, 0])
        pos_s = float(pos) + 1.0
        neg_s = float(neg) + 1.0
        total = pos_s + neg_s
        cap = float(self.exact_gate_max_class_weight)
        w_pos = min(cap, max(1.0 / cap, total / (2.0 * pos_s)))
        w_neg = min(cap, max(1.0 / cap, total / (2.0 * neg_s) * float(self.exact_gate_negative_multiplier)))
        return w_pos, w_neg

    def exact_gate_sample_weight(self, module: str, utility: float) -> tuple[float, bool]:
        """返回精确门控样本权重与是否触顶。magnitude 模式正负同权：min(|U|, cap) / scale。"""
        if self.exact_gate_weight_mode == "magnitude":
            abs_u = abs(float(utility))
            cap = float(self.exact_gate_magnitude_cap)
            scale = float(self.exact_gate_magnitude_scale)
            return float(min(abs_u, cap) / scale), bool(abs_u >= cap - 1e-12)
        w_pos, w_neg = self.exact_gate_class_weights(module)
        return (float(w_pos) if float(utility) > 0.0 else float(w_neg)), False

    def record_exact_gate_label(self, module: str, target: float) -> None:
        counts = self._exact_gate_counts.setdefault(module, [0, 0])
        if float(target) > 0.5:
            counts[0] += 1
        else:
            counts[1] += 1

    def next_loo_modules(self) -> list[str]:
        """轮换抽出本步要做 Leave-One-Out 的模块。锁住的和固定先验模块不参与。"""
        if not self.loo_enabled:
            return []
        skipped = set(self.locked_modules) | set(self.prior_modules)
        pool = [module for module in MODULES if module not in skipped]
        if not pool:
            return []
        count = min(self.loo_modules_per_step, len(pool))
        chosen = []
        for _ in range(count):
            chosen.append(pool[self._loo_cursor % len(pool)])
            self._loo_cursor += 1
        return chosen

    def next_probe_kinds(self, module: str) -> tuple[bool, bool]:
        """该模块本步探 ρ 还是探卡。每模块单独交替，避免和 LOO 轮换绑死。"""
        if not self.probe_alternate:
            return True, True
        phase = int(self._probe_phase_by_module.get(module, 0) or 0)
        self._probe_phase_by_module[module] = phase + 1
        do_rho = (phase % 2 == 0)
        return do_rho, not do_rho

    def rho_max_for(self, module: str | None = None) -> float:
        if module is None:
            return float(self.rho_max)
        return float(self.rho_max_by_module.get(str(module), self.rho_max))

    def rho_probes_for(self, module: str | None = None) -> list[float]:
        """按模块 ρ 上限返回探针档；若全局档超出该模块上限则按比例缩放 3 档。"""
        cap = self.rho_max_for(module)
        if not self.rho_probes:
            return []
        valid = [float(v) for v in self.rho_probes if float(v) <= cap + 1e-8]
        if len(valid) >= 2:
            return valid
        return [round(cap * ratio, 4) for ratio in (0.35, 0.70, 1.0)]

    def next_rho_probe(self, module: str | None = None) -> float | None:
        """轮换一档 ρ 探针；无配置则跳过。"""
        values = self.rho_probes_for(module)
        if not values:
            return None
        value = float(values[self._rho_probe_cursor % len(values)])
        self._rho_probe_cursor += 1
        return value

    def rho_probe_pairs(self, module: str | None = None) -> list[tuple[float, float]]:
        """同任务配对：(0.1,0.2)、(0.2,0.3)、(0.1,0.3)（或按模块上限缩放的 3 档）。"""
        values = self.rho_probes_for(module)
        if len(values) < 2:
            return []
        pairs: list[tuple[float, float]] = []
        for left in range(len(values)):
            for right in range(left + 1, len(values)):
                pairs.append((float(values[left]), float(values[right])))
        # 固定轮换顺序：相邻优先，再跨档
        ordered: list[tuple[float, float]] = []
        for index in range(len(values) - 1):
            ordered.append((float(values[index]), float(values[index + 1])))
        for pair in pairs:
            if pair not in ordered and (pair[1], pair[0]) not in ordered:
                ordered.append(pair)
        return ordered

    def next_rho_pair(self, module: str | None = None) -> tuple[float, float] | None:
        """轮换一对 ρ；不足两档则退回单档 (ρ, None 用单探针路径)。"""
        values = self.rho_probes_for(module)
        if not self.rho_pairwise or len(values) < 2:
            single = self.next_rho_probe(module)
            return None if single is None else (float(single), float(single))
        pairs = self.rho_probe_pairs(module)
        if not pairs:
            return None
        pair = pairs[self._rho_pair_cursor % len(pairs)]
        self._rho_pair_cursor += 1
        return float(pair[0]), float(pair[1])

    def next_card_probe_index(self, mask: torch.Tensor) -> int | None:
        """在有效候选中轮换一张卡；无有效候选则跳过。"""
        if not self.card_probe:
            return None
        valid = [index for index, flag in enumerate(mask.bool().reshape(-1).tolist()) if flag]
        if not valid:
            return None
        choice = valid[self._card_probe_cursor % len(valid)]
        self._card_probe_cursor += 1
        return int(choice)

    def next_card_probe_pair(self, mask: torch.Tensor) -> tuple[int, int] | None:
        """轮换两张有效卡做配对；不足两张则返回 None（退回单卡）。"""
        if not self.card_probe or not self.card_pairwise:
            return None
        valid = [index for index, flag in enumerate(mask.bool().reshape(-1).tolist()) if flag]
        if len(valid) < 2:
            return None
        pairs = [(valid[i], valid[j]) for i in range(len(valid)) for j in range(i + 1, len(valid))]
        choice = pairs[self._card_pair_cursor % len(pairs)]
        self._card_pair_cursor += 1
        return int(choice[0]), int(choice[1])

    def state_dict(self) -> dict:
        return {
            "policy": self.policy.state_dict(),
            "ap_head": self.ap_head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "policy_optimizer_state": self.optimizer.state_dict(),
            "rho_max": self.rho_max,
            "rho_max_by_module": {module: float(value) for module, value in self.rho_max_by_module.items()},
            "key_dim": self.key_dim,
            "loo_cursor": int(self._loo_cursor),
            "rho_probe_cursor": int(self._rho_probe_cursor),
            "rho_pair_cursor": int(self._rho_pair_cursor),
            "card_probe_cursor": int(self._card_probe_cursor),
            "card_pair_cursor": int(self._card_pair_cursor),
            "probe_phase_by_module": {module: int(value) for module, value in self._probe_phase_by_module.items()},
            "policy_step_count": int(self._policy_step_count),
            "exact_gate_counts": {module: list(value) for module, value in self._exact_gate_counts.items()},
            "translate_phi": self.translate_phi.state_dict(),
            "translate_phi_config": self.translate_phi.fixed_config(),
            "kind": POLICY_KIND,
        }

    def load_state_dict(self, payload: dict) -> None:
        kind = payload.get("kind")
        if kind is not None and kind not in COMPATIBLE_POLICY_KINDS:
            raise ValueError(
                f"决策网络须为 {sorted(COMPATIBLE_POLICY_KINDS)} 之一，收到 {kind}，请重新训练"
            )
        if "key_dim" in payload and int(payload["key_dim"]) != self.key_dim:
            raise ValueError("决策网络 key_dim 与当前配置不一致")
        policy_state = dict(payload["policy"])
        weight = policy_state.get("null_head.weight")
        target_w = self.policy.null_head.weight
        if torch.is_tensor(weight) and tuple(weight.shape) != tuple(target_w.shape):
            raise ValueError(
                f"null_head 形状不兼容：checkpoint={tuple(weight.shape)} "
                f"current={tuple(target_w.shape)}。v6 不迁移旧决策头"
            )
        self.policy.load_state_dict(policy_state)
        if payload.get("ap_head") is not None:
            self.ap_head.load_state_dict(payload["ap_head"])
        if payload.get("translate_phi") is not None:
            self.translate_phi.load_state_dict(payload["translate_phi"])
        if payload.get("translate_phi_config") is not None:
            self.translate_phi.load_fixed_config(payload["translate_phi_config"])
        if kind in {None, POLICY_KIND}:
            opt_state = payload.get("policy_optimizer_state") or payload.get("optimizer")
            if opt_state is not None:
                self.optimizer.load_state_dict(opt_state)
        self._policy_accum_count = 0
        if "rho_max" in payload:
            self.rho_max = float(payload["rho_max"])
        if isinstance(payload.get("rho_max_by_module"), dict):
            for module, value in payload["rho_max_by_module"].items():
                if module in self.rho_max_by_module:
                    self.rho_max_by_module[module] = float(value)
        if "loo_cursor" in payload:
            self._loo_cursor = int(payload["loo_cursor"])
        if "rho_probe_cursor" in payload:
            self._rho_probe_cursor = int(payload["rho_probe_cursor"])
        if "rho_pair_cursor" in payload:
            self._rho_pair_cursor = int(payload["rho_pair_cursor"])
        if "card_probe_cursor" in payload:
            self._card_probe_cursor = int(payload["card_probe_cursor"])
        if "card_pair_cursor" in payload:
            self._card_pair_cursor = int(payload["card_pair_cursor"])
        if isinstance(payload.get("probe_phase_by_module"), dict):
            for module, value in payload["probe_phase_by_module"].items():
                if module in self._probe_phase_by_module:
                    self._probe_phase_by_module[module] = int(value)
        if "policy_step_count" in payload:
            self._policy_step_count = int(payload["policy_step_count"])
        for module, value in (payload.get("exact_gate_counts") or {}).items():
            if module in self._exact_gate_counts and len(value) == 2:
                self._exact_gate_counts[module] = [int(value[0]), int(value[1])]

    def effective_rho(self, raw: torch.Tensor, module: str) -> torch.Tensor:
        return self.rho_max_for(module) * torch.sigmoid(raw)


def pad_candidates(
    vectors: list[torch.Tensor],
    sims: list[float],
    width: int,
    max_candidates: int,
    key_diffs: list[float] | None = None,
    candidate_keys: list[torch.Tensor] | None = None,
    candidate_utilities: list[torch.Tensor] | None = None,
    key_dim: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 units、sims、norms、mask、key_diffs、candidate_keys、utilities。"""
    units = []
    sim_values = []
    norms = []
    mask = []
    diffs = []
    keys = []
    utilities = []
    for index in range(max_candidates):
        if index < len(vectors) and vectors[index] is not None:
            vector = vectors[index].detach().float().reshape(-1)
            if int(vector.numel()) != width:
                raise AssertionError("候选向量宽度不一致")
            norm = float(torch.linalg.vector_norm(vector))
            units.append(vector if norm >= _EPS else torch.zeros(width))
            sim_values.append(float(sims[index]) if index < len(sims) else 0.0)
            norms.append(norm)
            mask.append(norm >= _EPS)
            diffs.append(float(key_diffs[index]) if key_diffs is not None and index < len(key_diffs) else 0.0)
            if candidate_keys is not None and index < len(candidate_keys) and candidate_keys[index] is not None:
                key = candidate_keys[index].detach().float().reshape(-1)
                if int(key.numel()) > key_dim:
                    key = key[:key_dim]
                elif int(key.numel()) < key_dim:
                    key = F.pad(key, (0, key_dim - int(key.numel())))
                keys.append(key)
            else:
                keys.append(torch.zeros(key_dim))
            if candidate_utilities is not None and index < len(candidate_utilities) and candidate_utilities[index] is not None:
                util = candidate_utilities[index].detach().float().reshape(-1)
                if int(util.numel()) != UTILITY_FEATURE_DIM:
                    raise AssertionError("效用特征维度必须为 4")
                utilities.append(util)
            else:
                utilities.append(smooth_utility_features(None))
        else:
            units.append(torch.zeros(width))
            sim_values.append(0.0)
            norms.append(0.0)
            mask.append(False)
            diffs.append(0.0)
            keys.append(torch.zeros(key_dim))
            utilities.append(smooth_utility_features(None))
    return (
        torch.stack(units),
        torch.tensor(sim_values, dtype=torch.float32),
        torch.tensor(norms, dtype=torch.float32),
        torch.tensor(mask, dtype=torch.bool),
        torch.tensor(diffs, dtype=torch.float32),
        torch.stack(keys),
        torch.stack(utilities),
    )


def mix_cards_from_logits(
    card_logits: torch.Tensor,
    units: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """仅对真实候选 Softmax；Null/z 不进入该 Softmax。temperature<1 更锐。

    top_k 非空时，在 Softmax 前把非 Top-K 候选打成 −∞，实现稀疏路由。
    """
    logits = card_logits.clone()
    if int(mask.sum()) == 0:
        weights = torch.zeros_like(logits)
        return torch.zeros(units.shape[-1]), weights
    keep = mask.bool()
    if top_k is not None and int(top_k) > 0 and int(keep.sum()) > int(top_k):
        masked_scores = torch.where(keep, logits, torch.full_like(logits, -1e9))
        _, chosen = torch.topk(masked_scores, k=int(top_k), dim=0)
        sparse = torch.zeros_like(keep)
        sparse[chosen] = True
        keep = keep & sparse
    temp = max(float(temperature), 1e-3)
    logits = torch.where(keep, logits / temp, torch.full_like(logits, -1e6))
    weights = torch.softmax(logits, dim=0)
    weights = torch.where(keep, weights, torch.zeros_like(weights))
    total = weights.sum().clamp_min(_EPS)
    weights = weights / total
    mix = (weights.unsqueeze(1) * units).sum(dim=0)
    return mix, weights


def decide_inject(
    *,
    allow_borrow: bool,
    retrieved_valid: bool,
    z_hard: float,
    applied_l2: float,
    step: float,
) -> bool:
    """z_hard=0 时绝不注入。"""
    if not allow_borrow or not retrieved_valid or step <= 0.0:
        return False
    if float(z_hard) < 0.5:
        return False
    return applied_l2 > 1e-8


def null_sign_policy_loss(
    plan: dict,
    utility: float,
    *,
    refuse_weight: float = 2.0,
    accept_weight: float = 1.0,
    margin: float = 0.5,
) -> torch.Tensor:
    """按 U_m 符号把 null_logit 推过阈值边际：U≤0→Null，U>0→Borrow。

    幅度损失在 null_p≈0.5 时梯度弱；本项直接监督 logit，拒借侧默认加权更高。
    """
    null_logit = plan.get("null_logit")
    if not torch.is_tensor(null_logit) or not bool(null_logit.requires_grad):
        raise ValueError("Null 符号监督需要可微的 null_logit")
    if float(utility) <= 0.0:
        # 目标 null_logit ≥ +margin（p_null 明显高于 0.5）
        return float(refuse_weight) * F.softplus(-(null_logit - float(margin)))
    # 目标 null_logit ≤ −margin
    return float(accept_weight) * F.softplus(null_logit + float(margin))


def counterfactual_policy_loss(
    plans: list[dict],
    module_utilities: dict[str, float],
    *,
    null_sign_refuse_weight: float = 2.0,
    null_sign_accept_weight: float = 1.0,
    null_sign_margin: float = 0.5,
) -> torch.Tensor:
    """按模块条件贡献 U_m 更新选卡与 ρ；不得把整任务 U 广播到所有模块。

    幅度项 = ρ · step · ||mix||。门控与 mix 都停梯度：z 只由 exact_gate 学，
    避免总损失效用把浅层模块推开。锁住的模块不产生该项。
    """
    total = None
    for plan in plans:
        module = plan["module"]
        if plan.get("locked"):
            continue
        if module not in module_utilities:
            continue
        if not plan.get("valid"):
            continue
        utility = float(module_utilities[module])
        gate = plan.get("borrow_gate")
        rho = plan.get("rho")
        mix = plan.get("vector")
        if not torch.is_tensor(gate) or not torch.is_tensor(rho) or not torch.is_tensor(mix):
            continue
        if not (bool(gate.requires_grad) or bool(rho.requires_grad)):
            continue
        step = float(plan.get("support_step_l2") or 1.0)
        if step <= 0.0:
            continue
        # 门控与 mix 停梯度：幅度项只更新 ρ。z 交给 exact_gate。
        amplitude = rho * step * torch.linalg.vector_norm(mix.detach().float().reshape(-1))
        weighted = (-utility) * amplitude
        try:
            weighted = weighted + null_sign_policy_loss(
                plan,
                utility,
                refuse_weight=null_sign_refuse_weight,
                accept_weight=null_sign_accept_weight,
                margin=null_sign_margin,
            )
        except ValueError:
            pass
        total = weighted if total is None else total + weighted
    if total is None:
        raise ValueError("没有可微的模块条件贡献")
    return total


def rho_probe_policy_loss(plan: dict, utility: float, rho_probe: float) -> torch.Tensor:
    """单档强度探针（配对不可用时的回退）：U>0 拉向 ρ_probe，U<0 拉向 0。"""
    rho = plan.get("rho")
    if not torch.is_tensor(rho) or not bool(rho.requires_grad):
        raise ValueError("ρ 探针需要可微的 rho")
    target = float(rho_probe) if float(utility) > 0.0 else 0.0
    return (rho - rho.new_tensor(target)) ** 2


def rho_pair_policy_loss(
    plan: dict,
    rho_a: float,
    utility_a: float,
    rho_b: float,
    utility_b: float,
    eps: float,
) -> torch.Tensor:
    """同任务双档排序：|ΔU|>ε 时把 ρ 拉向优胜档；死区内不监督。"""
    rho = plan.get("rho")
    if not torch.is_tensor(rho) or not bool(rho.requires_grad):
        raise ValueError("ρ 配对需要可微的 rho")
    delta = float(utility_a) - float(utility_b)
    if abs(delta) <= float(eps):
        raise ValueError("ρ 配对落在噪声死区")
    if abs(float(rho_a) - float(rho_b)) <= 1e-12:
        raise ValueError("ρ 配对两档相同")
    winner = float(rho_a) if delta > 0.0 else float(rho_b)
    return (rho - rho.new_tensor(winner)) ** 2


def card_probe_policy_loss(plan: dict, utility: float, card_index: int) -> torch.Tensor:
    """单卡探针：只更新对应 card_logit，正 U 抬高、负 U 压低。"""
    logits = plan.get("card_logits")
    if not torch.is_tensor(logits) or not bool(logits.requires_grad):
        raise ValueError("卡探针需要可微的 card_logits")
    index = int(card_index)
    if index < 0 or index >= int(logits.numel()):
        raise ValueError("卡探针下标越界")
    return (-float(utility)) * logits[index]


def card_pair_policy_loss(
    plan: dict,
    index_a: int,
    utility_a: float,
    index_b: int,
    utility_b: float,
    eps: float,
) -> torch.Tensor:
    """单卡绝对效用 + 配对排序：死区内只保留绝对项。"""
    logits = plan.get("card_logits")
    if not torch.is_tensor(logits) or not bool(logits.requires_grad):
        raise ValueError("卡配对需要可微的 card_logits")
    a = int(index_a)
    b = int(index_b)
    if a < 0 or b < 0 or a >= int(logits.numel()) or b >= int(logits.numel()):
        raise ValueError("卡配对下标越界")
    if a == b:
        raise ValueError("卡配对下标相同")
    loss = (-float(utility_a)) * logits[a] + (-float(utility_b)) * logits[b]
    delta = float(utility_a) - float(utility_b)
    if abs(delta) > float(eps):
        # 抬高优胜卡、压低劣势卡
        if delta > 0.0:
            loss = loss + torch.nn.functional.softplus(logits[b] - logits[a])
        else:
            loss = loss + torch.nn.functional.softplus(logits[a] - logits[b])
    return loss


def utility_ap_sign_agreement(
    utility: float,
    delta_ap: float | None,
    *,
    eps_u: float = 0.0,
    eps_ap: float = 0.0,
) -> dict | None:
    """诊断：Query 效用与 ΔAP 符号是否一致（排除近零噪声）。"""
    if delta_ap is None:
        return None
    u_value = float(utility)
    ap_value = float(delta_ap)
    if abs(u_value) <= float(eps_u) or abs(ap_value) <= float(eps_ap):
        return {"comparable": False, "agree": None, "utility": u_value, "delta_ap": ap_value}
    agree = (u_value > 0.0) == (ap_value > 0.0)
    return {"comparable": True, "agree": bool(agree), "utility": u_value, "delta_ap": ap_value}


def _masked_pearson(x: torch.Tensor, y: torch.Tensor) -> float | None:
    if int(x.numel()) < 2:
        return None
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    if float(denom) <= _EPS:
        return None
    return float(torch.dot(x, y) / denom)


def first_order_card_listwise_loss(
    plan: dict,
    utilities: torch.Tensor,
    *,
    tau: float = 0.1,
) -> torch.Tensor:
    """对有效卡做 listwise：CE(softmax(logits), softmax(u/τ))。"""
    logits = plan.get("card_logits")
    mask = plan.get("candidate_mask")
    if not torch.is_tensor(logits) or not bool(logits.requires_grad):
        raise ValueError("一阶卡监督需要可微的 card_logits")
    if not torch.is_tensor(mask):
        raise ValueError("一阶卡监督需要 candidate_mask")
    u = utilities.detach().float().reshape(-1)
    if int(u.numel()) != int(logits.numel()):
        raise ValueError("一阶卡效用长度须等于候选数")
    valid = mask.bool().reshape(-1)
    if int(valid.sum()) == 0:
        raise ValueError("一阶卡监督没有有效候选")
    temp = max(float(tau), 1e-3)
    masked_logits = torch.where(valid, logits, torch.full_like(logits, -1e6))
    log_p = F.log_softmax(masked_logits, dim=0)
    target_logits = torch.where(valid, u / temp, torch.full_like(u, -1e6))
    target = F.softmax(target_logits, dim=0)
    target = torch.where(valid, target, torch.zeros_like(target))
    target = target / target.sum().clamp_min(_EPS)
    return -(target * log_p).sum()


def first_order_gate_loss(
    plan: dict,
    utilities: torch.Tensor,
    *,
    deadzone: float = 5e-4,
) -> tuple[torch.Tensor, float]:
    """按 max_c u 的符号监督 Borrow/Null；死区内跳过。

    返回 (loss, target)：target∈{0,1}。单样本 BCE 对正负目标对称；
    跨模块类别不平衡由调用方按正负样本数再平衡。
    """
    null_logit = plan.get("null_logit")
    mask = plan.get("candidate_mask")
    if not torch.is_tensor(null_logit) or not bool(null_logit.requires_grad):
        raise ValueError("一阶门控监督需要可微的 null_logit")
    if not torch.is_tensor(mask):
        raise ValueError("一阶门控监督需要 candidate_mask")
    u = utilities.detach().float().reshape(-1)
    valid = mask.bool().reshape(-1)
    if int(valid.sum()) == 0:
        raise ValueError("一阶门控监督没有有效候选")
    max_u = float(u[valid].max())
    if abs(max_u) <= float(deadzone):
        raise ValueError("一阶门控落在死区")
    target = 1.0 if max_u > 0.0 else 0.0
    loss = F.binary_cross_entropy_with_logits(
        -null_logit, null_logit.new_tensor(target),
    )
    return loss, target


def exact_gate_loss(
    plan: dict,
    utility: float,
    *,
    deadzone: float,
    pos_weight: float = 1.0,
    neg_weight: float = 1.0,
    sample_weight: float | None = None,
) -> tuple[torch.Tensor, float]:
    """精确模块效用的符号直接监督 Borrow/Null：U>dz→借，U<−dz→拒；死区内跳过。"""
    null_logit = plan.get("null_logit")
    if not torch.is_tensor(null_logit) or not bool(null_logit.requires_grad):
        raise ValueError("精确门控监督需要可微的 null_logit")
    value = float(utility)
    if abs(value) <= float(deadzone):
        raise ValueError("精确门控落在死区")
    target = 1.0 if value > 0.0 else 0.0
    if sample_weight is not None:
        weight = float(sample_weight)
    else:
        weight = float(pos_weight) if target > 0.5 else float(neg_weight)
    loss = weight * F.binary_cross_entropy_with_logits(-null_logit, null_logit.new_tensor(target))
    return loss, target


PACKAGE_NAMES = ("none", "bb0", "bb1", "roi0", "roi1")
PACKAGE_MODULE = {
    "none": None,
    "bb0": ("Backbone", 0),
    "bb1": ("Backbone", 1),
    "roi0": ("RoiFeature", 0),
    "roi1": ("RoiFeature", 1),
}


def package_names_for_slots(slots: int = 2) -> tuple[str, ...]:
    """按可用槽位数截断的五选一名字；slots=2 → 全五套。"""
    count = max(1, int(slots))
    names = ["none"]
    for index in range(count):
        names.append(f"bb{index}")
    for index in range(count):
        names.append(f"roi{index}")
    return tuple(names)


def _module_card_available(plan: dict | None, slot: int) -> bool:
    if plan is None or not plan.get("valid"):
        return False
    mask = plan.get("candidate_mask")
    candidates = list(plan.get("candidates") or [])
    if slot < 0 or slot >= len(candidates):
        return False
    if torch.is_tensor(mask):
        if slot >= int(mask.numel()) or not bool(mask[slot]):
            return False
    return True


def package_availability(plans: list[dict], *, slots: int = 2) -> dict[str, bool]:
    """每套方案是否有卡可借；none 始终可用。"""
    by_module = {plan["module"]: plan for plan in plans}
    bb = by_module.get("Backbone")
    roi = by_module.get("RoiFeature")
    available = {"none": True}
    for index in range(max(1, int(slots))):
        available[f"bb{index}"] = _module_card_available(bb, index)
        available[f"roi{index}"] = _module_card_available(roi, index)
    return available


def package_log_probs(
    plans: list[dict],
    *,
    slots: int = 2,
    temperature: float = 0.5,
) -> tuple[torch.Tensor, tuple[str, ...], dict[str, bool]]:
    """用现有 null_logit / card_logits 组成互斥五选一的 log 概率。

    none：两模块都拒借；bb_i：只开 Backbone 第 i 张；roi_j：只开 Roi 第 j 张。
    """
    by_module = {plan["module"]: plan for plan in plans}
    bb = by_module.get("Backbone")
    roi = by_module.get("RoiFeature")
    if bb is None or roi is None:
        raise ValueError("五选一需要 Backbone 与 RoiFeature 规划")
    null_bb = bb.get("null_logit")
    null_roi = roi.get("null_logit")
    logits_bb = bb.get("card_logits")
    logits_roi = roi.get("card_logits")
    if not all(torch.is_tensor(value) for value in (null_bb, null_roi, logits_bb, logits_roi)):
        raise ValueError("五选一需要可微的 null_logit 与 card_logits")
    names = package_names_for_slots(slots)
    available = package_availability(plans, slots=slots)
    temp = max(float(temperature), 1e-3)
    mask_bb = bb.get("candidate_mask")
    mask_roi = roi.get("candidate_mask")
    if not torch.is_tensor(mask_bb) or not torch.is_tensor(mask_roi):
        raise ValueError("五选一需要 candidate_mask")
    card_bb = torch.where(mask_bb.bool(), logits_bb / temp, logits_bb.new_full(logits_bb.shape, -1e6))
    card_roi = torch.where(mask_roi.bool(), logits_roi / temp, logits_roi.new_full(logits_roi.shape, -1e6))
    log_card_bb = F.log_softmax(card_bb, dim=0)
    log_card_roi = F.log_softmax(card_roi, dim=0)
    log_null_bb = -F.softplus(-null_bb)
    log_borrow_bb = -F.softplus(null_bb)
    log_null_roi = -F.softplus(-null_roi)
    log_borrow_roi = -F.softplus(null_roi)
    scores = []
    for name in names:
        if name == "none":
            score = log_null_bb + log_null_roi
        elif name.startswith("bb"):
            slot = int(name[2:])
            score = log_borrow_bb + log_card_bb[slot] + log_null_roi
        else:
            slot = int(name[3:])
            score = log_null_bb + log_borrow_roi + log_card_roi[slot]
        if not available.get(name, False):
            score = score + score.new_tensor(-1e6)
        scores.append(score)
    stacked = torch.stack(scores)
    return F.log_softmax(stacked, dim=0), names, available


def package_select_loss(
    log_probs: torch.Tensor,
    names: tuple[str, ...],
    available: dict[str, bool],
    package_aps: dict[str, float],
    *,
    deadzone: float,
    loss_weight: float = 1.0,
    weight_mode: str = "magnitude",
    magnitude_cap: float = 0.10,
    magnitude_scale: float = 0.02,
) -> tuple[torch.Tensor | None, dict]:
    """整套 Query AP 监督五选一：最优相对次优越过死区才反传。"""
    usable = [
        (index, name, float(package_aps[name]))
        for index, name in enumerate(names)
        if available.get(name) and name in package_aps
    ]
    if len(usable) < 2:
        return None, {"skipped": "need_two_packages", "target": None, "gap": None, "weight": 0.0}
    ranked = sorted(usable, key=lambda row: row[2], reverse=True)
    best_index, best_name, best_ap = ranked[0]
    second_ap = ranked[1][2]
    gap = float(best_ap - second_ap)
    if gap <= float(deadzone):
        return None, {
            "skipped": "deadzone",
            "target": best_name,
            "gap": gap,
            "weight": 0.0,
            "best_ap": best_ap,
            "second_ap": second_ap,
        }
    if weight_mode == "uniform":
        weight = 1.0
    else:
        weight = min(gap, float(magnitude_cap)) / float(magnitude_scale)
    target = log_probs.new_tensor(int(best_index), dtype=torch.long)
    loss = float(loss_weight) * float(weight) * F.nll_loss(log_probs.unsqueeze(0), target.unsqueeze(0))
    return loss, {
        "skipped": None,
        "target": best_name,
        "gap": gap,
        "weight": float(weight),
        "best_ap": best_ap,
        "second_ap": second_ap,
        "choice_index": int(best_index),
    }


def hard_package_choice(
    log_probs: torch.Tensor,
    names: tuple[str, ...],
    available: dict[str, bool],
) -> str:
    """推理：在可用方案里取 log 概率最大的一套。"""
    best_name = "none"
    best_score = None
    for index, name in enumerate(names):
        if not available.get(name, False):
            continue
        score = float(log_probs[index].detach())
        if best_score is None or score > best_score:
            best_score = score
            best_name = name
    return best_name


_AUTONOMOUS_CHOICES = frozenset({"Borrow", "Null"})
_EXCLUDED_CHOICES = frozenset({
    "Empty", "Prior", "PriorEmpty", "Locked", "ForceClosed", "NoBorrow",
})


def autonomous_module_choice(snap: dict, *, allow_borrow: bool = True) -> str:
    """force_close 前的自主决策。强关后仍按这份快照计 Borrow/Null。"""
    if not allow_borrow:
        return "NoBorrow"
    if snap.get("prior_fixed"):
        return "Prior" if snap.get("inject") else "PriorEmpty"
    if snap.get("locked"):
        return "Locked"
    if snap.get("empty"):
        return "Empty"
    if snap.get("inject"):
        return "Borrow"
    return "Null"


def epoch_borrow_report(
    episodes: list[dict],
    *,
    skip_modules: tuple[str, ...] = (),
    autonomous_modules: tuple[str, ...] | None = None,
) -> dict:
    """只统计自主决策。分模块 Borrow/(Borrow+Null)，另报 Empty。

    固定先验、锁定、强制试关/试开、无卡 Empty 都不进借用率。
    """
    skipped = set(skip_modules)
    wanted = None if autonomous_modules is None else set(autonomous_modules)
    by_module: dict[str, dict[str, int]] = {}
    for row in episodes:
        for module, choice in (row.get("module_choices") or {}).items():
            if module in skipped:
                continue
            if wanted is not None and module not in wanted:
                continue
            bucket = by_module.setdefault(
                module, {"borrow": 0, "null": 0, "empty": 0, "other": 0},
            )
            if choice == "Borrow":
                bucket["borrow"] += 1
            elif choice == "Null":
                bucket["null"] += 1
            elif choice == "Empty":
                bucket["empty"] += 1
            else:
                bucket["other"] += 1
    modules = {}
    borrow = 0
    null = 0
    empty = 0
    for module, bucket in by_module.items():
        labeled = int(bucket["borrow"]) + int(bucket["null"])
        modules[module] = {
            **bucket,
            "rate": None if labeled <= 0 else float(bucket["borrow"]) / float(labeled),
        }
        borrow += int(bucket["borrow"])
        null += int(bucket["null"])
        empty += int(bucket["empty"])
    labeled = borrow + null
    return {
        "rate": None if labeled <= 0 else float(borrow) / float(labeled),
        "borrow": borrow,
        "null": null,
        "empty": empty,
        "modules": modules,
    }


def epoch_borrow_rate(episodes: list[dict], *, skip_modules: tuple[str, ...] = ()) -> float | None:
    """自主决策 Borrow/(Borrow+Null)；Empty / 锁定 / 先验 / 强制开关不计。"""
    return epoch_borrow_report(episodes, skip_modules=skip_modules)["rate"]


def summarize_probe_cells(episodes: list[dict]) -> dict:
    """模块 × {卡片对, ρ 对} 的探针次数和死区外标签数。"""
    cells = {}
    for module in MODULES:
        for kind in ("rho_pair", "card_pair"):
            cells[f"{module}:{kind}"] = {"probes": 0, "labeled": 0}
    for row in episodes:
        for kind, key in (("rho_pair", "rho_probe"), ("card_pair", "card_probe")):
            probe = row.get(key) or {}
            module = probe.get("module")
            if not module or not probe.get("pairwise"):
                continue
            slot = cells.get(f"{module}:{kind}")
            if slot is None:
                continue
            slot["probes"] += 1
            if probe.get("outside_deadzone"):
                slot["labeled"] += 1
    return cells


def first_order_gate_report(
    plans: list[dict],
    module_utilities: dict[str, float] | None = None,
    *,
    eps: float = 1e-12,
    corr_min_cards: int = 3,
) -> dict:
    """日志闸门：Û↔U_m 符号一致率；分模块 corr(cos,u) / corr(orth,u)。

    corr 仅在有效卡数 ≥ corr_min_cards 时计算，避免 K=2 时 Pearson 恒为 ±1。
    """
    module_utilities = module_utilities or {}
    min_cards = max(2, int(corr_min_cards))
    agrees: list[bool] = []
    modules: dict[str, dict] = {}
    n_corr = 0
    for plan in plans:
        module = plan["module"]
        u_hat = plan.get("fo_module_utility")
        u_exact = module_utilities.get(module)
        sign_agree = None
        comparable = False
        if u_hat is not None and u_exact is not None:
            if abs(float(u_hat)) > float(eps) and abs(float(u_exact)) > float(eps):
                comparable = True
                sign_agree = (float(u_hat) > 0.0) == (float(u_exact) > 0.0)
                agrees.append(bool(sign_agree))
        corr_cos = None
        corr_orth = None
        n_valid = 0
        align = plan.get("candidate_align")
        fo_u = plan.get("fo_card_utilities")
        mask = plan.get("candidate_mask")
        if torch.is_tensor(align) and torch.is_tensor(fo_u) and torch.is_tensor(mask):
            valid = mask.bool().reshape(-1)
            n_valid = int(valid.sum())
            if n_valid >= min_cards and int(align.shape[-1]) >= 3:
                corr_cos = _masked_pearson(align[valid, 0], fo_u[valid])
                corr_orth = _masked_pearson(align[valid, 2], fo_u[valid])
                if corr_cos is not None or corr_orth is not None:
                    n_corr += 1
        max_u = None
        if torch.is_tensor(fo_u) and torch.is_tensor(mask) and int(mask.bool().sum()) > 0:
            max_u = float(fo_u[mask.bool()].max())
        modules[module] = {
            "fo_utility": None if u_hat is None else float(u_hat),
            "exact_utility": None if u_exact is None else float(u_exact),
            "comparable": comparable,
            "sign_agree": sign_agree,
            "corr_cos_u": corr_cos,
            "corr_orth_u": corr_orth,
            "n_valid_cards": n_valid,
            "max_card_u": max_u,
            "align_cos_selected": None if not plan.get("candidate_align_selected") else float(plan["candidate_align_selected"]),
        }
    rate = None if not agrees else float(sum(1 for row in agrees if row) / len(agrees))
    # 多数类基线：永远预测 exact U 的多数符号时的一致率；lift=agree−maj。
    maj = None
    lift = None
    if agrees:
        exact_pos = 0
        for plan in plans:
            module = plan["module"]
            info = modules.get(module) or {}
            if not info.get("comparable"):
                continue
            if float(info["exact_utility"]) > 0.0:
                exact_pos += 1
        n = len(agrees)
        maj = float(max(exact_pos, n - exact_pos) / n)
        lift = float(rate - maj) if rate is not None else None
    return {
        "sign_agree_rate": rate,
        "sign_agree_majority": maj,
        "sign_agree_lift": lift,
        "n_comparable": len(agrees),
        "n_corr_eligible": n_corr,
        "corr_min_cards": min_cards,
        "modules": modules,
    }
