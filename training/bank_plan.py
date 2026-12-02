"""五模块检索、图序借用规划、控制器与诊断报告。"""

from __future__ import annotations

from math import log

import torch
import torch.nn.functional as F

from training.bank_storage import (
    _candidate_utility_stats, _lookup_card, unpack_named,
)
from training.retrieval_memory import (
    KEY_FOR_MODULE, MODULES, adaptive_topk, load_retrieval_config, merge_groups, mix_cards,
    project_l2,
)


def _empty_retrieval(module: str, sim_max: float = 0.0, concentration: float = 0.0) -> dict:
    return {
        "valid": False, "module": module, "vector": None, "named": {}, "candidates": [],
        "source_groups": [], "cluster_ids": [], "weights": [],
        "sim_max": float(sim_max), "concentration": float(concentration),
    }


def retrieve_module_experience(
    bank: dict, module: str, key: torch.Tensor, excluded_group: int | None,
    allowed_families: set[str] | None = None,
) -> dict:
    """用任务签名检索一个模块。excluded_group 是训练任务自己的经验组；外部目标传 None。

    allowed_families 给出这条任务可以使用的源族。卡片里只要有一个成员不在其中，整张卡片不用。
    """
    if module not in KEY_FOR_MODULE:
        raise ValueError(f"未知模块：{module}")
    key_name = KEY_FOR_MODULE[module]
    projected = project_l2(key.detach().float().cpu(), bank["pca"][key_name])
    valid = bank["center_valid"][key_name]
    centers = bank["centers"][key_name]
    usable = torch.where(valid)[0]
    if int(usable.numel()) == 0 or float(torch.linalg.vector_norm(projected)) < 1e-12:
        return _empty_retrieval(module)
    similarities = centers[usable] @ projected
    picked = adaptive_topk(
        similarities, float(bank["top_mass_threshold"]), int(bank["max_top_k"]), float(bank["temperature"]),
    )
    cluster_ids = [int(usable[index]) for index in picked["indices"]]
    raw_weights = [float(value) for value in picked["weights"]]
    vectors, weights, used_groups, candidates = [], [], [], []
    width = int(bank["layouts"][module][-1]["offset"] + bank["layouts"][module][-1]["numel"]) if bank["layouts"][module] else 0
    groups = int(bank["experience_groups"])
    center_sims = {int(usable[index]): float(similarities[index]) for index in range(int(usable.numel()))}
    for cluster_id, weight in zip(cluster_ids, raw_weights):
        units, counts, coherences, present = [], [], [], []
        for group in range(groups):
            card = _lookup_card(bank, module, cluster_id, group)
            if excluded_group is not None and group == int(excluded_group):
                units.append(torch.zeros(width))
                counts.append(0)
                coherences.append(torch.zeros(()))
                continue
            if card is None or not card["valid"] or card["member_count"] < 1:
                units.append(torch.zeros(width))
                counts.append(0)
                coherences.append(torch.zeros(()))
                continue
            families = {str(family) for family in card.get("families") or []}
            if allowed_families is not None and (not families or not families <= set(allowed_families)):
                units.append(torch.zeros(width))
                counts.append(0)
                coherences.append(torch.zeros(()))
                continue
            units.append(card["unit"])
            counts.append(int(card["member_count"]))
            coherences.append(torch.tensor(float(card["coherence"])))
            present.append(group)
        merged = merge_groups(units, counts, coherences, None)
        if not merged["valid"]:
            continue
        if excluded_group is not None and int(excluded_group) in present:
            raise AssertionError("检索结果包含了被排除的经验组")
        vectors.append(merged["vector"])
        weights.append(weight)
        used_groups.extend(present)
        candidates.append({
            "vector": merged["vector"],
            "sim": float(center_sims.get(int(cluster_id), 0.0)),
            "cluster_id": int(cluster_id),
            "groups": list(present),
            "card_ids": [f"{module}/c{cluster_id}/g{group}" for group in present],
        })
    if not vectors:
        empty = _empty_retrieval(module, float(picked["sim_max"]), float(picked["concentration"]))
        empty["candidates"] = []
        return empty
    scale = sum(weights)
    mix = mix_cards(vectors, torch.tensor(weights) / scale)
    return {
        "valid": True, "module": module, "vector": mix,
        "named": unpack_named(mix, bank["layouts"][module]),
        "candidates": candidates,
        "source_groups": sorted(set(used_groups)), "cluster_ids": cluster_ids, "weights": [value / scale for value in weights],
        "sim_max": float(picked["sim_max"]), "concentration": float(picked["concentration"]),
    }


def allowed_source_families(episode: dict) -> set[str]:
    """来源组掩码里的可用族。当前任务自己的族不参与借用。"""
    action_ids = episode.get("source_available_action_ids")
    if not isinstance(action_ids, list) or not action_ids:
        raise ValueError(f"任务缺少可用源掩码：{episode.get('episode_id')}")
    allowed = {str(family) for family in action_ids if family != "Null"}
    family = episode.get("family_id")
    if family in allowed:
        allowed.remove(family)
    return allowed


def excluded_experience_group(bank: dict, family_id: str) -> int | None:
    """源族排除自己的经验组。库外目标没有经验组，可以使用全部来源组。"""
    if family_id in bank["groups"]:
        return int(bank["groups"][family_id])
    return None


class GammaController:
    """条件化迁移决策网络包装（选卡 + Null + ρ）。保留类名以兼容训练循环调用点。"""

    def __init__(self, config: dict | None = None):
        from training.transfer_policy import TransferPolicyController

        self.policy = TransferPolicyController(config)
        self.rho_max = self.policy.rho_max

    def state_dict(self) -> dict:
        from training.transfer_policy import POLICY_KIND

        payload = self.policy.state_dict()
        return {
            "policy_state": payload,
            "policy_optimizer_state": payload.get("policy_optimizer_state") or payload.get("optimizer"),
            "kind": POLICY_KIND,
            "modules": list(MODULES),
        }

    def load_state_dict(self, payload: dict) -> None:
        from training.transfer_policy import COMPATIBLE_POLICY_KINDS, POLICY_KIND

        kind = payload.get("kind")
        if kind not in COMPATIBLE_POLICY_KINDS or "policy_state" not in payload:
            raise ValueError(
                f"决策权重须为 {sorted(COMPATIBLE_POLICY_KINDS)} 之一（当前写盘 {POLICY_KIND}），"
                "请用五模块条件化协议重新训练"
            )
        if payload.get("modules") and list(payload["modules"]) != list(MODULES):
            raise ValueError(
                f"决策网络模块是 {payload['modules']}，当前协议需要 {list(MODULES)}"
            )
        self.policy.load_state_dict(payload["policy_state"])
        self.rho_max = self.policy.rho_max


class InnerLRController:
    """各模块各自的 Support 学习率；与迁移强度 ρ 分开。"""

    def __init__(self, config: dict | None = None):
        from training.retrieval_memory import load_retrieval_config

        config = load_retrieval_config() if config is None else config
        if config.get("inner_lr_optimizer", "Adam") != "Adam":
            raise ValueError("内循环学习率目前只使用 Adam")
        self.minimum = float(config["inner_lr_min"])
        self.maximum = float(config["inner_lr_max"])
        initial = float(config["inner_lr_init"])
        if not self.minimum < initial < self.maximum:
            raise ValueError("内循环学习率初值必须落在上下界之间")
        raw_value = float(torch.log(torch.expm1(torch.tensor(initial))))
        self.raw = {
            module: torch.tensor(raw_value, dtype=torch.float32, requires_grad=True) for module in MODULES
        }
        self.optimizer = torch.optim.Adam(list(self.raw.values()), lr=float(config["inner_lr_meta_lr"]))

    def effective(self, module: str) -> torch.Tensor:
        return F.softplus(self.raw[module]).clamp(self.minimum, self.maximum)

    def current(self) -> tuple[dict[str, float], dict[str, str]]:
        values, hits = {}, {}
        for module in MODULES:
            positive = float(F.softplus(self.raw[module].detach()))
            if positive < self.minimum:
                hits[module] = "min"
            elif positive > self.maximum:
                hits[module] = "max"
            else:
                hits[module] = ""
            values[module] = float(min(self.maximum, max(self.minimum, positive)))
        return values, hits

    def state_dict(self) -> dict:
        values, hits = self.current()
        return {
            "raw": {module: self.raw[module].detach().cpu().clone() for module in MODULES},
            "optimizer": self.optimizer.state_dict(),
            "values": values,
            "bound_hits": hits,
        }

    def load_state_dict(self, payload: dict) -> None:
        with torch.no_grad():
            for module in MODULES:
                self.raw[module].copy_(payload["raw"][module])
        self.optimizer.load_state_dict(payload["optimizer"])


def plan_module_borrow(
    bank: dict, module: str, key: torch.Tensor, excluded_group: int | None,
    allowed_families: set[str], controller: GammaController, allow_borrow: bool,
    *, support_step_l2: float | None = None, projected_key: torch.Tensor | None = None,
    upstream_state: torch.Tensor | None = None, prior_plans: dict[str, dict] | None = None,
    support_grad: torch.Tensor | None = None,
) -> dict:
    """相似度只召回；MLP 结合历史效用与可选 Support 对齐特征选卡；硬 z 与 ρ 分离。"""
    from training.retrieval_memory import project_l2
    from training.transfer_policy import (
        ALIGN_FEATURE_DIM, card_support_align_features, decide_inject, encode_upstream_state,
        hard_borrow_gate, mix_cards_from_logits, mix_selected_key_embed, pad_candidates,
    )

    retrieved = retrieve_module_experience(
        bank, module, key, excluded_group, allowed_families=allowed_families,
    )
    anchor = torch.tensor(float(bank["anchors"][module]), dtype=torch.float32)
    width = int(bank["layouts"][module][-1]["offset"] + bank["layouts"][module][-1]["numel"]) if bank["layouts"][module] else 0
    candidates = list(retrieved.get("candidates") or [])
    vectors = [row["vector"] for row in candidates]
    sims = [float(row["sim"]) for row in candidates]
    key_name = KEY_FOR_MODULE[module]
    key_dim = int(controller.policy.key_dim)
    task_key = projected_key
    if task_key is None:
        task_key = project_l2(key.detach().float().cpu(), bank["pca"][key_name])
    centers = bank["centers"][key_name]
    key_diffs = []
    candidate_keys = []
    candidate_utilities = []
    candidate_meta = []
    for row in candidates:
        cluster_id = int(row.get("cluster_id", -1))
        util_info = _candidate_utility_stats(bank, module, row)
        candidate_utilities.append(util_info["features"])
        candidate_meta.append({
            "cluster_id": cluster_id,
            "card_ids": list(row.get("card_ids") or []),
            "groups": list(row.get("groups") or []),
            "sim": float(row.get("sim") or 0.0),
            "utility": dict(util_info["stats"]),
            "utility_features": [float(value) for value in util_info["features"].tolist()],
        })
        if 0 <= cluster_id < int(centers.shape[0]) and bool(bank["center_valid"][key_name][cluster_id]):
            center = centers[cluster_id].detach().float().reshape(-1)
            candidate_keys.append(center)
            denom = float(torch.linalg.vector_norm(center) * torch.linalg.vector_norm(task_key))
            cosine = 0.0 if denom < 1e-12 else float(torch.dot(center, task_key.reshape(-1)[: center.numel()]) / denom)
            key_diffs.append(1.0 - cosine)
        else:
            candidate_keys.append(torch.zeros(key_dim))
            key_diffs.append(1.0 - float(row.get("sim") or 0.0))
    units, sim_tensor, norm_tensor, mask, diff_tensor, key_tensor, util_tensor = pad_candidates(
        vectors, sims, width, controller.policy.max_candidates,
        key_diffs=key_diffs, candidate_keys=candidate_keys,
        candidate_utilities=candidate_utilities, key_dim=key_dim,
    )
    if upstream_state is None:
        upstream_state = encode_upstream_state(prior_plans or {}, module, key_dim=key_dim)
    # Support 对齐特征：只作 ψ 输入，不作硬规则；全部 stop-grad。
    align_rows = []
    for index in range(int(controller.policy.max_candidates)):
        if (
            support_grad is not None
            and bool(mask[index])
            and float(torch.linalg.vector_norm(units[index].reshape(-1))) > 1e-12
        ):
            align_rows.append(card_support_align_features(support_grad, units[index]))
        else:
            align_rows.append(torch.zeros(ALIGN_FEATURE_DIM, dtype=torch.float32))
    candidate_align = torch.stack(align_rows)
    if bool(getattr(controller.policy, "neutral_bank_features", False)):
        util_tensor = torch.zeros_like(util_tensor)
        candidate_align[:, 4] = 0
    else:
        from training.coordinate_translate import partner_compatibility

        partners = [
            name for name, earlier in (prior_plans or {}).items() if earlier.get("inject")
        ]
        for offset, meta in enumerate(candidate_meta):
            if offset >= int(candidate_align.shape[0]) or not bool(mask[offset]):
                continue
            candidate_align[offset, 4] = float(torch.tanh(torch.tensor(
                partner_compatibility(bank, module, meta, partners)
            )))
    feed_align = None
    if bool(getattr(controller.policy, "fo_feed_policy", True)):
        feed_align = candidate_align
    card_logits, null_logit, rho_raw = controller.policy.policy(
        task_key, sim_tensor, norm_tensor, diff_tensor, util_tensor, module, mask, upstream_state,
        candidate_align=feed_align,
    )
    mix, card_weights = mix_cards_from_logits(
        card_logits, units, mask,
        temperature=float(controller.policy.card_temperature),
        top_k=int(getattr(controller.policy, "card_sparse_top_k", 0) or 0) or None,
    )
    selected_key_embed = mix_selected_key_embed(card_weights, key_tensor, mask)
    threshold = float(controller.policy.null_eval_threshold)
    # a_m=(z,c,ρ)；硬门控 + STE，z=0 时 named 增量严格为 0。
    borrow_gate, z_hard_t, null_weight = hard_borrow_gate(null_logit, threshold=threshold)
    z_hard = float(z_hard_t.detach())
    null_probability = float(null_weight.detach())
    rho = controller.policy.effective_rho(rho_raw, module)
    step = 1.0 if support_step_l2 is None else float(support_step_l2)
    delta_vector = borrow_gate * rho * float(step) * mix
    # 候选增量（不含 z）：供 z=0 时 add-one 反事实；正式 named 仍严格乘 z_hard。
    candidate_delta = rho.detach() * float(step) * mix.detach()
    applied_l2 = float(torch.linalg.vector_norm(z_hard_t.detach() * candidate_delta))
    inject = decide_inject(
        allow_borrow=bool(allow_borrow),
        retrieved_valid=bool(retrieved["valid"]),
        z_hard=z_hard,
        applied_l2=applied_l2,
        step=float(step),
    )
    candidate_named = unpack_named(candidate_delta, bank["layouts"][module]) if float(torch.linalg.vector_norm(candidate_delta)) > 1e-8 else {}
    named = unpack_named(z_hard_t.detach() * candidate_delta, bank["layouts"][module]) if inject else {}
    card_weight_list = [float(value) for value in card_weights.detach().reshape(-1).tolist()]
    effective_card_weights = [z_hard * weight for weight in card_weight_list]
    reject = "" if retrieved["valid"] else "empty"
    selection_rows = []
    for offset, meta in enumerate(candidate_meta):
        weight = float(card_weights[offset].detach()) if offset < int(card_weights.numel()) else 0.0
        if weight < 1e-6 and offset >= len(candidates):
            continue
        selection_rows.append({
            **meta,
            "weight": weight,
            "why": (
                f"sim={meta['sim']:.3f}, util_mean={meta['utility_features'][0]:.3f}, "
                f"util_std={meta['utility_features'][1]:.3f}, count={meta['utility'].get('count', 0)}, "
                f"neg_rate={meta['utility_features'][3]:.3f}"
            ),
        })
    selection_rows.sort(key=lambda row: row["weight"], reverse=True)
    return {
        "module": module,
        "gamma": rho,
        "rho": rho,
        "rho_raw": rho_raw,
        "logits": card_logits,
        "card_logits": card_logits,
        "null_logit": null_logit,
        "card_weights": card_weights,
        "card_weight_list": card_weight_list,
        "effective_card_weights": effective_card_weights,
        "null_weight": null_weight,
        "null_probability": null_probability,
        "borrow_gate": borrow_gate,
        "z_hard": float(z_hard),
        "null_decision": "null" if not inject else "borrow",
        "selected_key_embed": selected_key_embed,
        "selection": selection_rows,
        "candidate_meta": candidate_meta,
        "inject": inject,
        "named": named,
        "candidate_named": candidate_named,
        "vector": mix,
        "units": units.detach().clone(),
        "candidate_mask": mask.detach().clone(),
        "candidate_align": candidate_align.detach().clone(),
        "candidate_align_selected": (
            None if int(mask.sum()) == 0
            else float(candidate_align[int(torch.argmax(card_weights.detach() * mask.float())) , 0])
        ),
        "delta_vector": delta_vector,
        "upstream_state": upstream_state.detach().clone(),
        "anchor": anchor,
        "sim_max": float(retrieved["sim_max"]),
        "utility_reject": reject,
        "concentration": float(retrieved["concentration"]),
        "valid": bool(retrieved["valid"]),
        "source_groups": list(retrieved["source_groups"]),
        "cluster_ids": list(retrieved["cluster_ids"]),
        "candidates": candidates,
        "candidate_card_ids": [cid for row in candidates for cid in row.get("card_ids") or []],
        "excluded_group": None if excluded_group is None else int(excluded_group),
        "support_step_l2": step,
        "candidate_borrow_l2": applied_l2,
        "applied_borrow_l2": applied_l2 if inject else 0.0,
        "borrow_over_step": None if step <= 0 else (applied_l2 / step if inject else 0.0),
    }


def plan_modules_in_graph_order(
    bank: dict, keys: dict, excluded_group: int | None, allowed_families: set[str],
    controller: GammaController, allow_borrow: bool, step_l2: dict[str, float],
    *,
    support_grads: dict[str, torch.Tensor] | None = None,
) -> list[dict]:
    """按 Backbone→Where→RoiFeature→Class/Box 顺序决策，下游读取上游卡片签名嵌入。"""
    from training.transfer_policy import encode_upstream_state

    decided: dict[str, dict] = {}
    plans = []
    key_dim = int(controller.policy.key_dim)
    for module in MODULES:
        upstream = encode_upstream_state(decided, module, key_dim=key_dim)
        grad = None if support_grads is None else support_grads.get(module)
        plan = plan_module_borrow(
            bank, module, keys[KEY_FOR_MODULE[module]], excluded_group, allowed_families,
            controller, allow_borrow, support_step_l2=float(step_l2.get(module, 0.0)),
            upstream_state=upstream, prior_plans=decided,             support_grad=grad,
        )
        if module in getattr(controller.policy, "prior_modules", ()):
            apply_fixed_prior_plan(
                plan, bank, rho=float(getattr(controller.policy, "prior_rho", 0.1)),
            )
        elif module in getattr(controller.policy, "locked_modules", ()):
            lock_closed_plan(plan)
        decided[module] = plan
        plans.append(plan)
    return plans


def apply_fixed_prior_plan(plan: dict, bank: dict, *, rho: float) -> None:
    """先验模块：固定相似度最高的一张卡和强度，不进 ψ 轮换。"""
    from training.bank_storage import unpack_named

    plan["prior_fixed"] = True
    candidates = list(plan.get("candidates") or [])
    units = plan.get("units")
    mask = plan.get("candidate_mask")
    if (
        not plan.get("valid")
        or units is None
        or mask is None
        or int(mask.sum()) < 1
        or not candidates
    ):
        force_close_plan(plan)
        plan["prior_fixed"] = True
        plan["null_decision"] = "prior_empty"
        return
    best = 0
    best_sim = -1e9
    for index, row in enumerate(candidates):
        if index >= int(mask.numel()) or not bool(mask[index]):
            continue
        sim = float(row.get("sim") or 0.0)
        if sim > best_sim:
            best_sim = sim
            best = index
    mix = units[best].detach()
    step = float(plan.get("support_step_l2") or 1.0)
    delta = mix * (float(rho) * step)
    named = {}
    if float(torch.linalg.vector_norm(delta)) > 1e-8:
        named = unpack_named(delta, bank["layouts"][plan["module"]])
    weights = torch.zeros(int(mask.numel()), dtype=torch.float32)
    weights[best] = 1.0
    inject = bool(named)
    plan["inject"] = inject
    plan["named"] = named
    plan["candidate_named"] = named
    plan["z_hard"] = 1.0 if inject else 0.0
    plan["rho"] = torch.tensor(float(rho), dtype=torch.float32)
    plan["gamma"] = plan["rho"]
    plan["borrow_gate"] = torch.tensor(1.0 if inject else 0.0, dtype=torch.float32)
    plan["card_weights"] = weights
    plan["card_weight_list"] = [float(value) for value in weights.tolist()]
    plan["effective_card_weights"] = list(plan["card_weight_list"])
    plan["vector"] = mix
    plan["null_decision"] = "prior" if inject else "prior_empty"
    plan["applied_borrow_l2"] = float(torch.linalg.vector_norm(delta)) if inject else 0.0
    plan["locked"] = False
    meta = list(plan.get("candidate_meta") or [])
    if meta:
        rebuilt = []
        for offset, item in enumerate(meta):
            weight = float(weights[offset]) if offset < int(weights.numel()) else 0.0
            rebuilt.append({**item, "weight": weight})
        rebuilt.sort(key=lambda row: (row["weight"], row["sim"]), reverse=True)
        plan["selection"] = rebuilt


def single_slot_named(plan: dict, bank: dict, *, slot: int, rho: float) -> dict:
    """按候选槽位取一张卡，强度 ρ·support_step_l2，展开为 named。"""
    candidates = list(plan.get("candidates") or [])
    mask = plan.get("candidate_mask")
    if slot < 0 or slot >= len(candidates):
        return {}
    if torch.is_tensor(mask) and (slot >= int(mask.numel()) or not bool(mask[slot])):
        return {}
    vector = candidates[slot].get("vector")
    step = float(plan.get("support_step_l2") or 0.0)
    if vector is None or step <= 1e-12:
        return {}
    scaled = float(rho) * step * vector.detach().float().reshape(-1)
    if float(torch.linalg.vector_norm(scaled)) <= 1e-8:
        return {}
    return unpack_named(scaled, bank["layouts"][plan["module"]])


def apply_fixed_slot_plan(plan: dict, bank: dict, *, slot: int, rho: float) -> bool:
    """强制只开某一槽位的单卡；成功返回 True。"""
    named = single_slot_named(plan, bank, slot=slot, rho=rho)
    mask = plan.get("candidate_mask")
    units = plan.get("units")
    if not named or units is None or mask is None:
        force_close_plan(plan)
        plan["package_forced"] = True
        return False
    mix = units[slot].detach()
    weights = torch.zeros(int(mask.numel()), dtype=torch.float32)
    weights[slot] = 1.0
    plan["inject"] = True
    plan["named"] = named
    plan["candidate_named"] = named
    plan["z_hard"] = 1.0
    plan["rho"] = torch.tensor(float(rho), dtype=torch.float32)
    plan["gamma"] = plan["rho"]
    plan["borrow_gate"] = torch.tensor(1.0, dtype=torch.float32)
    plan["card_weights"] = weights
    plan["card_weight_list"] = [float(value) for value in weights.tolist()]
    plan["effective_card_weights"] = list(plan["card_weight_list"])
    plan["vector"] = mix
    plan["null_decision"] = "borrow"
    plan["applied_borrow_l2"] = float(torch.linalg.vector_norm(
        float(rho) * float(plan.get("support_step_l2") or 0.0) * mix.reshape(-1)
    ))
    plan["force_closed"] = False
    plan["package_forced"] = True
    plan["package_slot"] = int(slot)
    meta = list(plan.get("candidate_meta") or [])
    if meta:
        rebuilt = []
        for offset, item in enumerate(meta):
            weight = float(weights[offset]) if offset < int(weights.numel()) else 0.0
            rebuilt.append({**item, "weight": weight})
        rebuilt.sort(key=lambda row: (row["weight"], row["sim"]), reverse=True)
        plan["selection"] = rebuilt
    return True


def package_named_catalog(plans: list[dict], bank: dict, *, rho: float, slots: int = 2) -> dict[str, dict]:
    """五套完整上游方案的 named（不含 Class 先验）。none 为空 dict。"""
    from training.transfer_policy import package_availability, package_names_for_slots

    by_module = {plan["module"]: plan for plan in plans}
    available = package_availability(plans, slots=slots)
    catalog = {}
    for name in package_names_for_slots(slots):
        if not available.get(name, False):
            continue
        if name == "none":
            catalog[name] = {}
            continue
        module, slot = (("Backbone", int(name[2:])) if name.startswith("bb")
                        else ("RoiFeature", int(name[3:])))
        plan = by_module.get(module)
        if plan is None:
            continue
        named = single_slot_named(plan, bank, slot=slot, rho=rho)
        if named:
            catalog[name] = named
    return catalog


def apply_package_choice(plans: list[dict], bank: dict, choice: str, *, rho: float) -> str:
    """把规划改写成互斥单套：关闭两块上游后只开 choice 指定的那张卡。"""
    by_module = {plan["module"]: plan for plan in plans}
    for module in ("Backbone", "RoiFeature"):
        plan = by_module.get(module)
        if plan is None or plan.get("prior_fixed") or plan.get("locked"):
            continue
        force_close_plan(plan)
        plan["package_forced"] = True
        plan.pop("package_slot", None)
    if choice == "none" or not choice:
        return "none"
    if choice.startswith("bb"):
        module, slot = "Backbone", int(choice[2:])
    elif choice.startswith("roi"):
        module, slot = "RoiFeature", int(choice[3:])
    else:
        raise ValueError(f"未知五选一方案：{choice}")
    plan = by_module.get(module)
    if plan is None:
        return "none"
    if apply_fixed_slot_plan(plan, bank, slot=slot, rho=rho):
        return choice
    return "none"


def prior_named_from_plans(plans: list[dict]) -> dict:
    """只取出先验模块已经固定写入的 named。"""
    named = {}
    for plan in plans:
        if plan.get("prior_fixed") and plan.get("inject"):
            named.update(plan["named"])
    return named


def lock_closed_plan(plan: dict) -> None:
    """锁住的模块前向不注入，下游读到的 z 为 0，并且不再给 ψ 梯度。"""
    force_close_plan(plan)
    gate = plan.get("borrow_gate")
    if torch.is_tensor(gate) and float(gate.detach()) != 0.0:
        plan["borrow_gate"] = gate * 0.0
    plan["z_hard"] = 0.0
    plan["locked"] = True
    plan["null_decision"] = "locked"


def force_close_plan(plan: dict) -> None:
    """训练探索：正式注入关掉；gate 前向为 0，反向经 STE 到 null_logit，供 Add-One 重开。"""
    plan["inject"] = False
    plan["named"] = {}
    plan["z_hard"] = 0.0
    plan["null_decision"] = "null"
    plan["applied_borrow_l2"] = 0.0
    plan["borrow_over_step"] = 0.0
    weights = list(plan.get("card_weight_list") or [])
    plan["effective_card_weights"] = [0.0 for _ in weights]
    gate = plan.get("borrow_gate")
    null_w = plan.get("null_weight")
    if torch.is_tensor(null_w) and bool(null_w.requires_grad):
        z_soft = 1.0 - null_w
        plan["borrow_gate"] = z_soft - z_soft.detach()
    elif torch.is_tensor(gate) and bool(gate.requires_grad):
        plan["borrow_gate"] = gate * 0.0
    plan["force_closed"] = True


def apply_force_close_and_replan(
    plans: list[dict],
    close_modules: list[str],
    *,
    bank: dict,
    keys: dict,
    excluded_group: int | None,
    allowed_families: set[str],
    controller: GammaController,
    allow_borrow: bool,
    step_l2: dict[str, float],
    support_grads: dict[str, torch.Tensor] | None = None,
) -> list[str]:
    """关闭指定模块后，仅重规划依赖它们的下游，使 upstream z 可见。"""
    from training.transfer_policy import UPSTREAM_OF, encode_upstream_state

    if not close_modules:
        return []
    closed = set()
    by_module = {plan["module"]: plan for plan in plans}
    for module in close_modules:
        plan = by_module.get(module)
        if plan is None or not plan.get("inject") or plan.get("prior_fixed"):
            continue
        if not (plan.get("candidate_named") or plan.get("valid")):
            continue
        force_close_plan(plan)
        closed.add(module)
    if not closed:
        return []
    key_dim = int(controller.policy.key_dim)
    decided = {plan["module"]: plan for plan in plans}
    for module in MODULES:
        upstream_names = UPSTREAM_OF.get(module) or ()
        if not any(name in closed for name in upstream_names):
            continue
        if module in closed:
            continue
        upstream = encode_upstream_state(decided, module, key_dim=key_dim)
        grad = None if support_grads is None else support_grads.get(module)
        plan = plan_module_borrow(
            bank, module, keys[KEY_FOR_MODULE[module]], excluded_group, allowed_families,
            controller, allow_borrow, support_step_l2=float(step_l2.get(module, 0.0)),
            upstream_state=upstream, prior_plans=decided,             support_grad=grad,
        )
        if module in getattr(controller.policy, "prior_modules", ()):
            apply_fixed_prior_plan(
                plan, bank, rho=float(getattr(controller.policy, "prior_rho", 0.1)),
            )
        elif module in getattr(controller.policy, "locked_modules", ()):
            lock_closed_plan(plan)
        decided[module] = plan
        for index, old in enumerate(plans):
            if old["module"] == module:
                plans[index] = plan
                break
    return sorted(closed)


def refuse_inject_plan(plan: dict, reason: str) -> None:
    """正式注入否决：与 force_close 同样关门（gate 前向 0、STE 反向），保留候选供日志。"""
    was_forced = bool(plan.get("force_closed"))
    force_close_plan(plan)
    plan["force_closed"] = was_forced
    plan["utility_reject"] = str(reason)
    plan["parts_gate_refused"] = True


def gate_inject_by_parts_fo(
    plans: list[dict],
    parts_grads: dict[str, torch.Tensor],
    *,
    label_parts: dict[str, tuple[str, ...]],
    deadzone: float = 5e-4,
) -> list[str]:
    """对配置了分项标签的模块：若分项一阶 Û≤deadzone 则拒借。

    Û = −⟨g_parts, z·ρ·step·mix⟩。parts_grads 必须来自 Support（留出不可读 Query）。
    """
    refused = []
    deadzone = float(deadzone)
    for plan in plans:
        module = plan["module"]
        parts = label_parts.get(module)
        if not parts or not plan.get("inject"):
            continue
        mix = plan.get("vector")
        if mix is None or module not in parts_grads:
            continue
        g_q = parts_grads[module].detach().float().reshape(-1)
        mix_flat = mix.detach().float().reshape(-1)
        if int(mix_flat.numel()) != int(g_q.numel()):
            raise AssertionError(f"{module} 分项梯度与 mix 维度不一致")
        step = float(plan.get("support_step_l2") or plan.get("alpha_grad_l2") or 0.0)
        rho = plan.get("rho")
        rho_v = float(rho.detach()) if torch.is_tensor(rho) else float(rho or 0.0)
        z = float(plan.get("z_hard") or 0.0)
        utility = -float(torch.dot(g_q, mix_flat)) * z * rho_v * step
        plan["fo_parts_utility"] = utility
        plan["fo_parts_names"] = list(parts)
        if utility <= deadzone:
            refuse_inject_plan(plan, "parts_fo_nonpositive")
            refused.append(module)
    return refused


def gate_borrow_by_support(plans: list[dict], module_grads: dict[str, torch.Tensor]) -> None:
    """只记录 Support 方向诊断，不再硬拒绝注入。迁移决策交给 MLP + Null。"""
    for plan in plans:
        module = plan["module"]
        grad = module_grads[module].detach().float().reshape(-1)
        grad_norm = float(torch.linalg.vector_norm(grad))
        plan["support_grad_l2"] = grad_norm
        mix = plan.get("vector")
        scale = float(plan.get("applied_borrow_l2") or plan.get("candidate_borrow_l2") or 0.0)
        if mix is None:
            plan["support_dot"] = 0.0
            continue
        mix_flat = mix.detach().float().reshape(-1)
        if int(mix_flat.numel()) != int(grad.numel()):
            raise AssertionError(f"{module} 的借用向量和 Support 梯度维度不一致")
        mix_norm = float(torch.linalg.vector_norm(mix_flat))
        direction = mix_flat if mix_norm < 1e-12 else mix_flat / mix_norm
        plan["support_dot"] = float(torch.dot(grad, direction)) * scale


def attach_first_order_ratio(
    plans: list[dict],
    support_grads: dict[str, torch.Tensor],
    query_grads: dict[str, torch.Tensor],
    alphas: dict[str, float],
) -> None:
    """在共享 θ 上记 R = ⟨g_Q, ρ ‖α g_S‖ û⟩ / ⟨g_Q, α g_S⟩，以及 ‖ρ B‖、‖α g_S‖。"""
    for plan in plans:
        module = plan["module"]
        g_q = query_grads[module].detach().float().reshape(-1)
        g_s = support_grads[module].detach().float().reshape(-1)
        alpha = float(alphas[module])
        mix = plan.get("vector")
        step_l2 = abs(alpha) * float(torch.linalg.vector_norm(g_s))
        scale = float(plan["rho"].detach()) * step_l2
        step_dot = float(torch.dot(g_q, g_s)) * alpha
        if mix is None:
            mix_norm = 0.0
            borrow_l2 = 0.0
            borrow_dot = 0.0
        else:
            mix_flat = mix.detach().float().reshape(-1)
            if int(mix_flat.numel()) != int(g_q.numel()):
                raise AssertionError(f"{module} 的借用向量和 Query 梯度维度不一致")
            mix_norm = float(torch.linalg.vector_norm(mix_flat))
            direction = mix_flat if mix_norm < 1e-12 else mix_flat / mix_norm
            borrow_l2 = abs(scale)
            borrow_dot = float(torch.dot(g_q, direction)) * scale
        plan["retrieved_mix_l2"] = mix_norm
        plan["retrieved_b_l2"] = mix_norm
        plan["candidate_borrow_l2"] = borrow_l2
        plan["alpha_grad_l2"] = step_l2
        plan["query_dot_borrow"] = borrow_dot
        plan["query_dot_step"] = step_dot
        plan["first_order_ratio"] = None if abs(step_dot) < 1e-12 else borrow_dot / step_dot


def attach_dense_first_order_labels(
    plans: list[dict],
    query_grads: dict[str, torch.Tensor],
    *,
    rho_ref: float = 0.1,
) -> None:
    """Null 臂 θ' 上的稠密一阶 Query 标签。

    u[m,c] = −⟨g_Q^{(m)}, ρ_ref · step · d_c⟩；
    Û_m = −⟨g_Q^{(m)}, z · ρ · step · mix⟩。
    与精确 U_m 同量纲（Query loss），默认只日志。
    """
    rho_ref = float(rho_ref)
    for plan in plans:
        module = plan["module"]
        g_q = query_grads[module].detach().float().reshape(-1)
        units = plan.get("units")
        mask = plan.get("candidate_mask")
        step = float(plan.get("support_step_l2") or 0.0)
        if not torch.is_tensor(units) or not torch.is_tensor(mask):
            plan["fo_card_utilities"] = torch.zeros(0)
            plan["fo_module_utility"] = 0.0
            continue
        utilities = torch.zeros(int(units.shape[0]), dtype=torch.float32)
        if step > 0.0:
            for index in range(int(units.shape[0])):
                if not bool(mask[index]):
                    continue
                direction = units[index].detach().float().reshape(-1)
                if int(direction.numel()) != int(g_q.numel()):
                    raise AssertionError(f"{module} 候选卡与 Query 梯度维度不一致")
                utilities[index] = -float(torch.dot(g_q, direction)) * rho_ref * step
        plan["fo_card_utilities"] = utilities
        mix = plan.get("vector")
        rho = plan.get("rho")
        z = float(plan.get("z_hard") or 0.0)
        rho_v = float(rho.detach()) if torch.is_tensor(rho) else float(rho or 0.0)
        if torch.is_tensor(mix) and step > 0.0:
            mix_flat = mix.detach().float().reshape(-1)
            if int(mix_flat.numel()) != int(g_q.numel()):
                raise AssertionError(f"{module} mix 与 Query 梯度维度不一致")
            plan["fo_module_utility"] = -float(torch.dot(g_q, mix_flat)) * z * rho_v * step
        else:
            plan["fo_module_utility"] = 0.0


def gamma_runtime_values(controller: GammaController) -> dict:
    """条件化决策网络运行时读数：ρ 上限与各模块 Null 头偏置。"""
    bias = controller.policy.policy.null_head.bias.detach().reshape(-1)
    null_bias_by_module = {
        module: float(bias[index]) if index < int(bias.numel()) else float(bias[-1])
        for index, module in enumerate(MODULES)
    }
    return {
        "rho_max": float(controller.rho_max),
        "rho_max_by_module": {
            module: float(controller.policy.rho_max_for(module))
            for module in MODULES
        },
        "null_bias": float(sum(null_bias_by_module.values()) / max(len(null_bias_by_module), 1)),
        "null_bias_by_module": null_bias_by_module,
        "kind": str(controller.state_dict().get("kind")),
        "force_close_prob": float(getattr(controller.policy, "force_close_prob", 0.0)),
        "null_eval_threshold": float(controller.policy.null_eval_threshold),
        "card_sparse_top_k": int(getattr(controller.policy, "card_sparse_top_k", 0) or 0),
        "policy_grad_accum_steps": int(getattr(controller.policy, "policy_grad_accum_steps", 1) or 1),
        "card_utility_credit": bool(getattr(controller.policy, "card_utility_credit", True)),
    }


def bank_card_attenuation(bank: dict) -> dict:
    """卡片侧衰减读数：合并后单位方向范数恒为 1，幅度由锚和成员数体现。成员 Δ 已删则标未测。"""
    from collections import Counter

    by_module = {}
    for module in MODULES:
        rows = [row for row in bank["card_index"].values() if row["module"] == module and row["valid"]]
        members = Counter(int(row["member_count"]) for row in rows)
        by_module[module] = {
            "valid_cards": len(rows),
            "member_counts": {str(key): int(value) for key, value in sorted(members.items())},
            "singleton_cards": int(members.get(1, 0)),
            "mean_coherence": None if not rows else float(sum(float(row["coherence"]) for row in rows) / len(rows)),
            "anchor": float(bank["anchors"][module]),
            "unit_l2": 1.0,
            "member_delta_l2": None,
            "member_delta_l2_note": "task_deltas 拼卡后已删除，成员 Δ 范数未测",
        }
    return by_module


def module_utility_report(plans: list[dict], alphas: dict[str, float]) -> dict:
    """留出和训练日志共用的模块读数。拒绝借用的块保留候选幅度，注入幅度记 0。"""
    report = {}
    for plan in plans:
        module = plan["module"]
        grad_l2 = float(plan.get("support_grad_l2") or 0.0)
        step_l2 = float(plan.get("alpha_grad_l2") if plan.get("alpha_grad_l2") is not None else alphas[module] * grad_l2)
        applied = float(plan.get("applied_borrow_l2") or 0.0) if plan["inject"] else 0.0
        top = (plan.get("selection") or [{}])[:3]
        card_weights = list(plan.get("card_weight_list") or [])
        if not card_weights and plan.get("card_weights") is not None:
            weights = plan["card_weights"]
            card_weights = [float(value) for value in weights.detach().reshape(-1).tolist()]
        null_p = float(plan.get("null_probability") or 0.0)
        effective = list(plan.get("effective_card_weights") or [(1.0 - null_p) * weight for weight in card_weights])
        report[module] = {
            "gamma": float(plan["gamma"].detach()),
            "rho": float(plan["rho"].detach()) if plan.get("rho") is not None else float(plan["gamma"].detach()),
            "null_probability": null_p,
            "null_decision": plan.get("null_decision") or ("borrow" if plan["inject"] else "null"),
            "card_weights": card_weights,
            "effective_card_weights": effective,
            "sim_max": float(plan["sim_max"]),
            "inject": bool(plan["inject"]),
            "utility_reject": plan.get("utility_reject") or "",
            "selected_cards": top,
            "support_dot": None if "support_dot" not in plan else float(plan["support_dot"]),
            "support_grad_l2": grad_l2,
            "alpha": float(alphas[module]),
            "alpha_grad_l2": step_l2,
            "retrieved_mix_l2": None if "retrieved_mix_l2" not in plan else float(plan["retrieved_mix_l2"]),
            "retrieved_b_l2": None if "retrieved_b_l2" not in plan else float(plan["retrieved_b_l2"]),
            "candidate_borrow_l2": float(plan.get("candidate_borrow_l2") or 0.0),
            "applied_borrow_l2": applied,
            "borrow_over_step": (
                plan["borrow_over_step"] if "borrow_over_step" in plan
                else (None if step_l2 <= 0.0 else applied / step_l2)
            ),
            "query_dot_borrow": None if "query_dot_borrow" not in plan else float(plan["query_dot_borrow"]),
            "query_dot_step": None if "query_dot_step" not in plan else float(plan["query_dot_step"]),
            "first_order_ratio": None if "first_order_ratio" not in plan else plan["first_order_ratio"],
        }
    return report


def module_utility_summary(episodes: dict) -> dict:
    """按块汇总留出 AP50 差。这是读数，不是全产品放行门槛。"""
    summary = {}
    for module in MODULES:
        injected, refused = [], []
        for row in episodes.values():
            info = row["modules"][module]
            bucket = injected if info["inject"] else refused
            bucket.append(float(row["ap50_delta"]))
        summary[module] = {
            "injected_episodes": len(injected),
            "refused_episodes": len(refused),
            "mean_ap50_delta_when_injected": None if not injected else float(sum(injected) / len(injected)),
            "mean_ap50_delta_when_refused": None if not refused else float(sum(refused) / len(refused)),
        }
    return summary


def holdout_borrow_plan(
    bank: dict, episode: dict, keys: dict, controller: GammaController, records=None,
    *, step_l2: dict[str, float] | None = None,
    null_eval_threshold: float | None = None,
    support_grads: dict[str, torch.Tensor] | None = None,
) -> list[dict]:
    """留出只读检索：硬门控；阈值可覆盖配置。不更新 θ/库/决策网。"""
    if records is not None:
        roles = {row["split_role"] for row in records}
        if roles - {"R", "SUPPORT"}:
            raise AssertionError(f"留出检索不能读取 Query：{sorted(roles)}")
    unexpected = set(keys) - {"Appearance", "Morphology", "Difference"}
    if unexpected:
        raise AssertionError(f"留出检索键只能来自外观、形态和差异：{sorted(unexpected)}")
    if null_eval_threshold is not None:
        controller.policy.null_eval_threshold = float(null_eval_threshold)
    family_id = str(episode["family_id"])
    allowed = allowed_source_families(episode)
    excluded = excluded_experience_group(bank, family_id)
    scales = step_l2 or {module: 1.0 for module in MODULES}
    return plan_modules_in_graph_order(
        bank, keys, excluded, allowed, controller, True, scales, support_grads=support_grads,
    )


