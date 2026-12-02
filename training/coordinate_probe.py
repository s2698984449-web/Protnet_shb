"""P0：冻结底座上比较「直接相加」和「翻译后再打分」的下游 AP 是否变号。

不更新 θ 和 ψ。上游卡按相似度取前两张，Class 卡固定为相似度最高的一张。
翻译只改分类头：在已经注入上游并完成 Support 一步之后，用 Support 与正常参照的 RoI 特征
把当前分类间隔平移到本地样本上。查询 AP 在这组权重上计算。
"""

from __future__ import annotations

from time import perf_counter

import torch

from training.coordinate_translate import (
    NEGATIVE_KEEP_MODES, TranslatePhi, background_keep_indices, cap_background,
    equal_replace_reference_negatives, fit_class_margin_, fit_class_margin_with_phi_,
    reference_keep_report, solve_class_margin,
)
from training.retrieval_memory import MODULES

RIDGE_BIAS_SCALE = 0.01
NEGATIVE_TO_POSITIVE = 4
AP_DEADZONE = 0.01


def binary_auc(positive: torch.Tensor, negative: torch.Tensor) -> float | None:
    """正样本分数高于负样本的比例。与间隔的绝对尺度无关。"""
    pos = positive.detach().float().reshape(-1)
    neg = negative.detach().float().reshape(-1)
    if int(pos.numel()) < 1 or int(neg.numel()) < 1:
        return None
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).float().mean() + 0.5 * (diff == 0).float().mean())


def support_loo_gap(
    support_views: list[tuple[torch.Tensor, torch.Tensor]],
    reference: tuple[torch.Tensor, torch.Tensor] | None,
    margin_w: torch.Tensor,
    margin_b: torch.Tensor,
    lam: float,
    generator: torch.Generator,
) -> float | None:
    """每次留出一张含缺陷框的 Support 图，用其余 Support 和正常参照重解，再给留出图打分。"""
    held = [index for index, (_feat, labels) in enumerate(support_views) if int((labels.reshape(-1) > 0).sum()) > 0]
    if not held:
        return None
    gaps = []
    for index in held:
        others = [support_views[other] for other in range(len(support_views)) if other != index]
        if reference is not None:
            others.append(reference)
        if not others:
            continue
        features = torch.cat([view[0] for view in others])
        labels = torch.cat([view[1].reshape(-1) for view in others])
        features, labels = cap_background(features, labels, NEGATIVE_TO_POSITIVE, generator)
        try:
            solved_w, solved_b = solve_class_margin(features, labels, margin_w, margin_b, lam)
        except (ValueError, torch.linalg.LinAlgError):
            continue
        held_features, held_labels = support_views[index]
        fg = held_labels.reshape(-1) > 0
        scores = held_features.detach().float() @ solved_w.to(held_features.device) + solved_b
        neg_pool = reference[0] if reference is not None and int((reference[1].reshape(-1) <= 0).sum()) > 0 else None
        if neg_pool is None:
            continue
        neg_labels = reference[1].reshape(-1) <= 0
        neg_scores = neg_pool.detach().float() @ solved_w + solved_b
        auc = binary_auc(scores[fg], neg_scores[neg_labels])
        if auc is not None:
            gaps.append(auc)
    if not gaps:
        return None
    return float(sum(gaps) / len(gaps))


def sign_defined(delta: float, deadzone: float = AP_DEADZONE) -> int | None:
    if abs(float(delta)) < float(deadzone):
        return None
    return 1 if float(delta) > 0.0 else -1


def pair_flipped(left: float, right: float, deadzone: float = AP_DEADZONE) -> bool | None:
    """两个上游边际都越过死区时，符号是否相反。死区内返回 None。"""
    left_sign = sign_defined(left, deadzone)
    right_sign = sign_defined(right, deadzone)
    if left_sign is None or right_sign is None:
        return None
    return left_sign != right_sign


def summarize_support_loo(episodes: dict) -> dict:
    """留一分数和查询 AP 是否同序：只翻译对 K1，以及翻译臂之间。"""
    if not episodes:
        raise ValueError("留一打分没有 Episode")
    rows = list(episodes.values())
    trans_vs_k1 = []
    crash_caught = []
    rank_hits = []
    for row in rows:
        arms = row["arms"]
        needed = ("k1", "trans")
        if not all(name in arms and arms[name].get("loo_gap") is not None for name in needed):
            continue
        ap_delta = float(arms["trans"]["ap50"]) - float(arms["k1"]["ap50"])
        loo_delta = float(arms["trans"]["loo_gap"]) - float(arms["k1"]["loo_gap"])
        if abs(ap_delta) >= AP_DEADZONE:
            trans_vs_k1.append((ap_delta > 0.0) == (loo_delta > 0.0))
        if "trans_bb0" in arms and arms["trans_bb0"].get("loo_gap") is not None:
            drop = float(arms["trans_bb0"]["ap50"]) - float(arms["trans"]["ap50"])
            if drop <= -0.02:
                crash_caught.append(float(arms["trans_bb0"]["loo_gap"]) < float(arms["trans"]["loo_gap"]))
        names = [
            name for name in ("trans", "trans_roi0", "trans_roi1", "trans_bb0", "trans_bb1")
            if name in arms and arms[name].get("loo_gap") is not None
        ]
        if len(names) < 2:
            continue
        ap_values = [float(arms[name]["ap50"]) for name in names]
        if max(ap_values) - min(ap_values) < AP_DEADZONE:
            continue
        best_ap = max(names, key=lambda name: float(arms[name]["ap50"]))
        best_loo = max(names, key=lambda name: float(arms[name]["loo_gap"]))
        rank_hits.append(best_ap == best_loo)
    def _rate(flags: list[bool]) -> float | None:
        return None if not flags else float(sum(flags) / len(flags))
    return {
        "episodes": len(rows),
        "trans_vs_k1_compared": len(trans_vs_k1),
        "trans_vs_k1_agree": _rate(trans_vs_k1),
        "backbone_crash_episodes": len(crash_caught),
        "backbone_crash_caught": _rate(crash_caught),
        "arm_rank_compared": len(rank_hits),
        "arm_rank_agree": _rate(rank_hits),
    }


def summarize_coordinate_probe(episodes: dict) -> dict:
    """汇总直接相加与翻译后的上游变号比例，以及各臂相对 K1 的 AP。"""
    if not episodes:
        raise ValueError("坐标探针没有 Episode")
    rows = list(episodes.values())
    families = {
        "roi_raw": ("raw_roi0_cls", "raw_roi1_cls", "raw_cls"),
        "backbone_raw": ("raw_bb0_cls", "raw_bb1_cls", "raw_cls"),
        "roi_translated": ("trans_roi0", "trans_roi1", "trans"),
        "backbone_translated": ("trans_bb0", "trans_bb1", "trans"),
    }
    flips = {}
    for name, (left_key, right_key, base_key) in families.items():
        decided = []
        for row in rows:
            arms = row["arms"]
            if not all(key in arms for key in (left_key, right_key, base_key)):
                continue
            flipped = pair_flipped(
                float(arms[left_key]["ap50"]) - float(arms[base_key]["ap50"]),
                float(arms[right_key]["ap50"]) - float(arms[base_key]["ap50"]),
            )
            if flipped is not None:
                decided.append(flipped)
        flips[name] = {
            "comparable_episodes": len(decided),
            "flip_rate": None if not decided else float(sum(decided) / len(decided)),
        }
    arm_names = sorted({
        key for row in rows for key in row["arms"] if not str(key).endswith("_equal")
    })
    arm_means = {}
    k1_values = [float(row["arms"]["k1"]["ap50"]) for row in rows]
    k1_mean = float(sum(k1_values) / len(k1_values))
    for name in arm_names:
        values = [float(row["arms"][name]["ap50"]) for row in rows if name in row["arms"]]
        arm_means[name] = {
            "episodes": len(values),
            "mean_ap50": float(sum(values) / len(values)),
            "mean_delta_vs_k1": float(sum(values) / len(values) - k1_mean),
        }
    aligned = []
    for row in rows:
        arms = row["arms"]
        needed = ("trans", "trans_roi0", "trans_roi1")
        if not all(key in arms and arms[key].get("support_gap") is not None for key in needed):
            continue
        best_support = max(needed, key=lambda key: float(arms[key]["support_gap"]))
        best_query = max(needed, key=lambda key: float(arms[key]["ap50"]))
        aligned.append(best_support == best_query)
    summary = {
        "episodes": len(rows),
        "k1_mean_ap50": k1_mean,
        "flip": flips,
        "arms": arm_means,
        "support_agrees_with_query": None if not aligned else float(sum(aligned) / len(aligned)),
        "support_compared_episodes": len(aligned),
        "deadzone": AP_DEADZONE,
    }
    keep_compare = summarize_negative_keep(episodes)
    if keep_compare is not None:
        summary["negative_keep"] = keep_compare
    return summary


def summarize_negative_keep(episodes: dict) -> dict | None:
    """V6 等量替换：逐 Episode 配对 AP50(B)−AP50(A)，产品族宏平均。"""
    def _arm_pairs(arm_name: str) -> list[dict]:
        rows = []
        for row in episodes.values():
            arms = row["arms"]
            left = arms.get(arm_name)
            right = arms.get(f"{arm_name}_equal")
            if left is None or right is None:
                continue
            rows.append({
                "episode_id": row.get("episode_id"),
                "family_id": row.get("family_id") or "unknown",
                "delta": float(right["ap50"]) - float(left["ap50"]),
                "random_topk_kept": left.get("reference_topk_kept"),
                "equal_topk_kept": right.get("reference_topk_kept"),
                "r_kept": left.get("reference_r_kept"),
            })
        return rows

    trans_rows = _arm_pairs("trans")
    if not trans_rows:
        return None
    by_family: dict[str, list[float]] = {}
    for item in trans_rows:
        by_family.setdefault(item["family_id"], []).append(float(item["delta"]))
    family_mean = {
        family: float(sum(values) / len(values)) for family, values in by_family.items()
    }
    deltas = [float(item["delta"]) for item in trans_rows]
    random_kept = [int(item["random_topk_kept"]) for item in trans_rows if item["random_topk_kept"] is not None]
    equal_kept = [int(item["equal_topk_kept"]) for item in trans_rows if item["equal_topk_kept"] is not None]
    r_kept = [int(item["r_kept"]) for item in trans_rows if item["r_kept"] is not None]
    extra = {}
    for name in ("trans_roi0", "trans_bb0"):
        rows = _arm_pairs(name)
        if rows:
            extra[name] = float(sum(float(item["delta"]) for item in rows) / len(rows))
    worst_family = min(family_mean, key=family_mean.get)
    return {
        "pairs": len(trans_rows),
        "family_macro": float(sum(family_mean.values()) / len(family_mean)),
        "family_mean": family_mean,
        "episode_mean": float(sum(deltas) / len(deltas)),
        "worst": float(min(deltas)),
        "worst_episode": trans_rows[int(deltas.index(min(deltas)))]["episode_id"],
        "worst_family": worst_family,
        "worst_family_delta": float(family_mean[worst_family]),
        "positive": sum(delta > 1e-4 for delta in deltas),
        "negative": sum(delta < -1e-4 for delta in deltas),
        "random_topk_kept_mean": None if not random_kept else float(sum(random_kept) / len(random_kept)),
        "equal_topk_kept_mean": None if not equal_kept else float(sum(equal_kept) / len(equal_kept)),
        "r_kept_mean": None if not r_kept else float(sum(r_kept) / len(r_kept)),
        "by_arm_episode_mean": extra,
    }


def _candidate_named(candidate: dict, layout: list[dict], gain: float) -> dict:
    from training.bank_storage import unpack_named

    vector = candidate["vector"].detach().float().reshape(-1) * float(gain)
    if float(torch.linalg.vector_norm(vector)) <= 1e-8:
        return {}
    return unpack_named(vector, layout)


def _top_candidates(retrieved: dict, count: int) -> list[dict]:
    ordered = sorted(retrieved.get("candidates") or [], key=lambda row: float(row["sim"]), reverse=True)
    return ordered[:count]


def ablation_arm_specs() -> list[dict]:
    """翻译链消融。每条都在查询 AP 上比较，上游借完后再翻译分类头。"""
    def arm(name: str, **flags) -> dict:
        flags["name"] = name
        flags.setdefault("borrow", ())
        return flags

    borrow = lambda module, rho: ((module, 0, rho),)
    return [
        arm("k1", sgd=True),
        arm("trans", sgd=True, translate=True, prior=True),
        arm("trans_noprior", sgd=True, translate=True),
        arm("nosgd_trans", translate=True),
        arm("nosgd_prior", translate=True, prior=True),
        arm("bb_r05", sgd=True, translate=True, prior=True, borrow=borrow("Backbone", 0.05)),
        arm("bb_r10", sgd=True, translate=True, prior=True, borrow=borrow("Backbone", 0.10)),
        arm("bb_r20", sgd=True, translate=True, prior=True, borrow=borrow("Backbone", 0.20)),
        arm("roi_r05", sgd=True, translate=True, prior=True, borrow=borrow("RoiFeature", 0.05)),
        arm("roi_r10", sgd=True, translate=True, prior=True, borrow=borrow("RoiFeature", 0.10)),
        arm("roi_r20", sgd=True, translate=True, prior=True, borrow=borrow("RoiFeature", 0.20)),
        arm("where_r10", sgd=True, translate=True, prior=True, borrow=borrow("Where", 0.10)),
        arm("bb_roi", sgd=True, translate=True, prior=True, borrow=(
            ("Backbone", 0, 0.10), ("RoiFeature", 0, 0.10),
        )),
        arm("bb_where", sgd=True, translate=True, prior=True, borrow=(
            ("Backbone", 0, 0.10), ("Where", 0, 0.10),
        )),
        arm("roi_where", sgd=True, translate=True, prior=True, borrow=(
            ("RoiFeature", 0, 0.10), ("Where", 0, 0.10),
        )),
        arm("bb_roi_where", sgd=True, translate=True, prior=True, borrow=(
            ("Backbone", 0, 0.10), ("RoiFeature", 0, 0.10), ("Where", 0, 0.10),
        )),
        arm("trans_box", sgd=True, translate=True, prior=True, box_step=True),
        arm("bb_r10_box", sgd=True, translate=True, prior=True, box_step=True, borrow=borrow("Backbone", 0.10)),
        arm("bb_r10_freeze_head", sgd=True, translate=True, prior=True, freeze_head=True, borrow=borrow("Backbone", 0.10)),
    ]


def summarize_translation_ablation(episodes: dict) -> dict:
    """各消融臂相对 K1 的平均、正负条数和最差单条。"""
    if not episodes:
        raise ValueError("翻译消融没有 Episode")
    rows = list(episodes.values())
    k1_mean = float(sum(float(row["arms"]["k1"]["ap50"]) for row in rows) / len(rows))
    names: list[str] = []
    for row in rows:
        for name in row["arms"]:
            if name not in names:
                names.append(name)
    arms = {}
    for name in names:
        deltas = []
        worst = None
        ap_values = []
        for row in rows:
            if name not in row["arms"]:
                continue
            ap50 = float(row["arms"][name]["ap50"])
            delta = ap50 - float(row["arms"]["k1"]["ap50"])
            ap_values.append(ap50)
            deltas.append(delta)
            if worst is None or delta < worst[0]:
                worst = (delta, row["episode_id"])
        arms[name] = {
            "episodes": len(deltas),
            "mean_ap50": float(sum(ap_values) / len(ap_values)),
            "mean_delta": float(sum(deltas) / len(deltas)),
            "positive": sum(delta > 1e-4 for delta in deltas),
            "negative": sum(delta < -1e-4 for delta in deltas),
            "worst": None if worst is None else worst[0],
            "worst_episode": None if worst is None else worst[1],
        }
    return {"k1_mean_ap50": k1_mean, "arms": arms}


JOINT_WORTH_MIN = 0.01
JOINT_TRANS_NAME = "joint_bbn_roin"
JOINT_SINGLE_NAMES = (
    "joint_bbn_roin",
    "joint_bb0_roin",
    "joint_bb1_roin",
    "joint_bbn_roi0",
    "joint_bbn_roi1",
)
JOINT_COMBO_NAMES = (
    "joint_bb0_roi0",
    "joint_bb0_roi1",
    "joint_bb1_roi0",
    "joint_bb1_roi1",
)


def joint_pair_arm_specs(rho: float = 0.1) -> list[dict]:
    """9 套完整方案：Backbone∈{不借,第1,第2} × Roi∈{不借,第1,第2}，全部含 Class 先验与转换。

    另加纯 K1，只用于主指标底数。`bbn/roin` 表示该模块不借。
    """
    slots = (("n", None), ("0", 0), ("1", 1))
    specs = [{"name": "k1", "borrow": (), "sgd": True, "translate": False, "prior": False}]
    for bb_tag, bb_slot in slots:
        for roi_tag, roi_slot in slots:
            borrow = []
            if bb_slot is not None:
                borrow.append(("Backbone", int(bb_slot), float(rho)))
            if roi_slot is not None:
                borrow.append(("RoiFeature", int(roi_slot), float(rho)))
            specs.append({
                "name": f"joint_bb{bb_tag}_roi{roi_tag}",
                "borrow": tuple(borrow),
                "sgd": True,
                "translate": True,
                "prior": True,
                "bb_slot": bb_slot,
                "roi_slot": roi_slot,
            })
    return specs


def _product_macro_mean(rows: list[dict], value_fn) -> float:
    by_product: dict[str, list[float]] = {}
    for row in rows:
        product = str(row.get("product") or row.get("family_id") or "unknown")
        by_product.setdefault(product, []).append(float(value_fn(row)))
    if not by_product:
        raise ValueError("没有可用于产品宏平均的样本")
    return float(sum(sum(values) / len(values) for values in by_product.values()) / len(by_product))


def summarize_joint_pair(episodes: dict, *, worth_min: float = JOINT_WORTH_MIN) -> dict:
    """联合配对：固定搭档后 Roi 名次是否反转，以及整套最优相对单模块最优的产品宏增益。"""
    if not episodes:
        raise ValueError("联合配对没有 Episode")
    rows = list(episodes.values())
    k1_mean = _product_macro_mean(rows, lambda row: row["arms"]["k1"]["ap50"])
    if JOINT_TRANS_NAME not in rows[0]["arms"]:
        raise ValueError("联合配对缺少 Class+Trans 臂 joint_bbn_roin")
    trans_mean = _product_macro_mean(rows, lambda row: row["arms"][JOINT_TRANS_NAME]["ap50"])
    arm_names = [spec["name"] for spec in joint_pair_arm_specs() if spec["name"] != "k1"]
    arms = {}
    for name in arm_names:
        usable = [row for row in rows if name in row["arms"]]
        if not usable:
            continue
        mean_ap = _product_macro_mean(usable, lambda row, key=name: row["arms"][key]["ap50"])
        deltas_k1 = [
            float(row["arms"][name]["ap50"]) - float(row["arms"]["k1"]["ap50"])
            for row in usable
        ]
        deltas_trans = [
            float(row["arms"][name]["ap50"]) - float(row["arms"][JOINT_TRANS_NAME]["ap50"])
            for row in usable
        ]
        worst_at = min(range(len(deltas_k1)), key=lambda index: deltas_k1[index])
        arms[name] = {
            "episodes": len(usable),
            "product_macro_ap50": mean_ap,
            "product_macro_delta_vs_k1": float(mean_ap - k1_mean),
            "product_macro_delta_vs_trans": float(mean_ap - trans_mean),
            "episode_mean_delta_vs_k1": float(sum(deltas_k1) / len(deltas_k1)),
            "episode_mean_delta_vs_trans": float(sum(deltas_trans) / len(deltas_trans)),
            "positive_vs_k1": sum(delta > 1e-4 for delta in deltas_k1),
            "negative_vs_k1": sum(delta < -1e-4 for delta in deltas_k1),
            "worst_vs_k1": float(deltas_k1[worst_at]),
            "worst_episode": usable[worst_at]["episode_id"],
        }

    flip_rows = []
    for row in rows:
        needed = JOINT_COMBO_NAMES
        if not all(name in row["arms"] for name in needed):
            continue
        under_bb0 = float(row["arms"]["joint_bb0_roi0"]["ap50"]) - float(row["arms"]["joint_bb0_roi1"]["ap50"])
        under_bb1 = float(row["arms"]["joint_bb1_roi0"]["ap50"]) - float(row["arms"]["joint_bb1_roi1"]["ap50"])
        flipped = pair_flipped(under_bb0, under_bb1)
        flip_rows.append({
            "episode_id": row["episode_id"],
            "under_bb0": under_bb0,
            "under_bb1": under_bb1,
            "flipped": flipped,
        })
    comparable = [item for item in flip_rows if item["flipped"] is not None]
    flip_rate = None if not comparable else float(sum(bool(item["flipped"]) for item in comparable) / len(comparable))

    oracle_joint = []
    oracle_single = []
    oracle_gain = []
    choice_counts: dict[str, int] = {}
    for row in rows:
        joint_names = [name for name in arm_names if name in row["arms"]]
        single_names = [name for name in JOINT_SINGLE_NAMES if name in row["arms"]]
        if not joint_names or not single_names:
            continue
        best_joint = max(joint_names, key=lambda name: float(row["arms"][name]["ap50"]))
        best_single = max(single_names, key=lambda name: float(row["arms"][name]["ap50"]))
        joint_ap = float(row["arms"][best_joint]["ap50"])
        single_ap = float(row["arms"][best_single]["ap50"])
        oracle_joint.append({"episode_id": row["episode_id"], "product": row.get("product"), "ap50": joint_ap, "arm": best_joint})
        oracle_single.append({"episode_id": row["episode_id"], "product": row.get("product"), "ap50": single_ap, "arm": best_single})
        oracle_gain.append(joint_ap - single_ap)
        choice_counts[best_joint] = choice_counts.get(best_joint, 0) + 1
    oracle_joint_macro = _product_macro_mean(
        [{"product": item["product"], "ap50": item["ap50"]} for item in oracle_joint],
        lambda row: row["ap50"],
    ) if oracle_joint else None
    oracle_single_macro = _product_macro_mean(
        [{"product": item["product"], "ap50": item["ap50"]} for item in oracle_single],
        lambda row: row["ap50"],
    ) if oracle_single else None
    oracle_gap = None if oracle_joint_macro is None or oracle_single_macro is None else float(
        oracle_joint_macro - oracle_single_macro
    )
    return {
        "k1_product_macro_ap50": k1_mean,
        "trans_product_macro_ap50": trans_mean,
        "arms": arms,
        "rank_flip": {
            "episodes": len(flip_rows),
            "comparable_episodes": len(comparable),
            "flip_rate": flip_rate,
            "deadzone": AP_DEADZONE,
            "rows": flip_rows,
        },
        "oracle": {
            "joint_product_macro_ap50": oracle_joint_macro,
            "single_product_macro_ap50": oracle_single_macro,
            "joint_minus_single": oracle_gap,
            "joint_minus_k1": None if oracle_joint_macro is None else float(oracle_joint_macro - k1_mean),
            "joint_minus_trans": None if oracle_joint_macro is None else float(oracle_joint_macro - trans_mean),
            "episode_mean_joint_minus_single": None if not oracle_gain else float(sum(oracle_gain) / len(oracle_gain)),
            "choice_counts": choice_counts,
            "worth_min": float(worth_min),
            "joint_worth_training": bool(oracle_gap is not None and oracle_gap >= float(worth_min)),
        },
    }


def run_coordinate_probe(
    supervised,
    checkpoint,
    bank_dir,
    run_name: str,
    *,
    device: str = "cuda",
    max_episodes: int = 0,
    rho: float = 0.1,
    ridge_lambda: float = 1.0,
    support_loo: bool = False,
    ablation: bool = False,
    joint_pair: bool = False,
    negative_keep: str = "random",
    compare_negative_keep: bool = False,
    eval_split: str = "meta_val",
) -> dict:
    """在 Meta-Val 上跑直接相加与翻译两套臂，写出 metrics.json。"""
    import json
    import os
    import re
    from pathlib import Path

    from training.bank_plan import InnerLRController, excluded_experience_group, retrieve_module_experience, allowed_source_families
    from training.checkpoints import b0_run_directory, load_checkpoint
    from training.experience_bank import _cache_directories, retrieval_support_adapt, support_packed_grads, task_signature
    from training.fomaml_roi import prepare_roi_example
    from training.meta_transfer import _completed_theta0, _score_adapted_episode
    from training.experience_bank import load_experience_bank
    from training.retrieval_memory import KEY_FOR_MODULE
    from training.theta0 import _add_named_delta, load_meta_val_episodes
    from common.io import load_config, named_config_path, project_root
    from data_proc.detection import UnifiedDetectionAdapter
    from models.detector import b0_model_config, build_faster_rcnn

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError("run-name 只能使用字母、数字、连字符和下划线")
    if rho <= 0.0 or ridge_lambda < 0.0:
        raise ValueError("ρ 必须 > 0，ridge λ 必须 ≥ 0")
    keep_mode = str(negative_keep or "random")
    if keep_mode not in NEGATIVE_KEEP_MODES:
        raise ValueError(f"负框截断须为 {sorted(NEGATIVE_KEEP_MODES)}，收到 {keep_mode}")
    mode_flags = [bool(ablation), bool(joint_pair), bool(support_loo), bool(compare_negative_keep)]
    if sum(int(flag) for flag in mode_flags) > 1:
        raise ValueError("翻译消融、联合配对、Support 留一、等量替换不要一起开")
    if str(eval_split) != "meta_val":
        raise ValueError("坐标探针必须 --eval-split meta_val，不能用留出 holdout")
    if compare_negative_keep and keep_mode != "random":
        raise ValueError("等量替换对比时 A 臂必须是 random，不要改成 hard_first")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device_t = torch.device(device)
    if device_t.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    checkpoint = Path(checkpoint).resolve(strict=True)
    last = checkpoint.parent / "last.pt"
    if not last.is_file():
        raise FileNotFoundError(f"坐标探针需要同目录 last.pt：{last}")
    last_payload = load_checkpoint(last)
    settings = dict(last_payload["provenance"]["fomaml_settings"])
    settings["ignore_iou"] = float(load_config(named_config_path("baseline.yaml"))["evaluation"]["ignore_iou"])
    loss_cfg = dict(settings.get("loss") or {})
    loss_cfg["defect_score"] = "margin"
    settings["loss"] = loss_cfg
    settings["batch_size"] = 1
    provenance = last_payload["provenance"]
    episodes = load_meta_val_episodes(provenance, 0, int(provenance["seed"]))
    if int(max_episodes) > 0:
        episodes = list(episodes)[: int(max_episodes)]
    family_ids = sorted({str(row["family_id"]) for row in episodes})
    episode_ids = [str(row["episode_id"]) for row in episodes]
    bank = load_experience_bank(Path(bank_dir).resolve(strict=True))
    payload = load_checkpoint(checkpoint)
    alpha = InnerLRController()
    alpha.load_state_dict(payload["inner_lr_state"])
    alphas, _hits = alpha.current()
    warmup, _hash = _completed_theta0(Path(supervised).resolve(strict=True))
    adapter = UnifiedDetectionAdapter(load_config(named_config_path("baseline.yaml")))
    model_config = b0_model_config(warmup["provenance"]["settings"]["model"])
    theta0_state = warmup["model"]
    del warmup

    holdout_cfg = load_config(named_config_path("holdout_eval.yaml"))
    root = project_root()
    run_dir = root / holdout_cfg["output_dir"] / f"fold_{int(provenance['fold_id'])}" / run_name
    evaluation = dict(load_config(named_config_path("baseline.yaml"))["evaluation"])
    evaluation["batch_size"] = 1
    evaluation["prefetch_images"] = False
    seed = int(holdout_cfg.get("seed", 20261120))
    protocol = "coordinate_probe_p0"
    if compare_negative_keep:
        protocol = "v6_equal_replace"
    elif joint_pair:
        protocol = "joint_pair_probe_p0"
    elif ablation:
        protocol = "translation_ablation"
    result = {
        "complete": False,
        "protocol": protocol,
        "provenance": {
            "checkpoint": str(checkpoint),
            "experience_bank": str(Path(bank_dir).resolve()),
            "rho": float(rho),
            "ridge_lambda": float(ridge_lambda),
            "support_loo": bool(support_loo),
            "ablation": bool(ablation),
            "joint_pair": bool(joint_pair),
            "negative_keep": keep_mode,
            "compare_negative_keep": bool(compare_negative_keep),
            "eval_split": "meta_val",
            "episodes": len(episodes),
            "family_ids": family_ids,
            "episode_ids": episode_ids,
        },
        "episodes": {},
        "summary": {},
    }
    path = run_dir / "metrics.json"

    def _write(payload_out: dict) -> None:
        path.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with b0_run_directory(run_dir, resume=False):
        _write(result)
        started = perf_counter()
        detector = build_faster_rcnn(model_config, initialize_backbone=False).to(device_t)
        detector.load_state_dict(payload["model"], strict=True)
        base_weights = {key: value.detach().cpu().clone() for key, value in detector.state_dict().items()}
        # 联合配对只读本 run 的特征缓存，避免银行目录里旧缓存把 K1 绝对值打偏。
        extra_caches = [] if joint_pair else [item for item in _cache_directories(bank) if Path(item).is_dir()]
        writable_cache = run_dir / "feature_cache"
        fixed_arms_cache = None
        cache_path = root / "output" / "meta_transfer" / "holdout" / f"fold_{int(provenance['fold_id'])}" / "fold0-h1-val-baseline" / "val_fixed_cache.json"
        if joint_pair and cache_path.is_file():
            fixed_arms_cache = json.loads(cache_path.read_text(encoding="utf-8")).get("fixed_arms_cache")
        print(
            f"坐标探针 split=meta_val 族={len(family_ids)} 条={len(episodes)} "
            f"ρ={rho:g}，ridge={ridge_lambda:g}"
            + ("，Support 留一打分" if support_loo else "")
            + ("，联合配对 9 格" if joint_pair else "")
            + ("，翻译链消融" if ablation else "")
            + (
                "，V6 等量替换对比（冻结 φ β≈0.5，不是 P0）"
                if compare_negative_keep else ("" if joint_pair or ablation else f"，负框={keep_mode}")
            )
            + ("，禁用银行特征缓存" if joint_pair else ""),
            flush=True,
        )
        print(f"坐标探针产品族：{', '.join(family_ids)}", flush=True)
        for row in episodes:
            print(f"  {row['episode_id']}  {row['family_id']}", flush=True)
        compare_phi = TranslatePhi() if compare_negative_keep else None
        if compare_phi is not None:
            compare_phi.eval()
            for parameter in compare_phi.parameters():
                parameter.requires_grad_(False)
            print(
                f"V6 负框对比：冻结初始 φ λ={float(compare_phi.values()['lambda']):.3f} "
                f"β={float(compare_phi.values()['beta']):.3f}（不是 P0 的 β=1）",
                flush=True,
            )

        def _seed(index: int) -> None:
            torch.manual_seed(seed + int(index))
            if device_t.type == "cuda":
                torch.cuda.manual_seed_all(seed + int(index))

        def _restore(snapshot) -> None:
            detector.load_state_dict(snapshot, strict=True)
            detector.eval()

        def _views(records) -> list[tuple[torch.Tensor, torch.Tensor]]:
            views = []
            detector.eval()
            for record in records:
                example = prepare_roi_example(detector, record, device_t, float(settings["ignore_iou"]))
                if example is None or int(example.features.shape[0]) == 0:
                    continue
                views.append((example.features, example.labels.reshape(-1)))
            return views

        def _pack_views(support_views, reference_view):
            feats, labs, roles = [], [], []
            for feat, lab in support_views:
                n = int(lab.reshape(-1).shape[0])
                feats.append(feat)
                labs.append(lab.reshape(-1))
                roles.append(torch.zeros(n, dtype=torch.long))
            if reference_view is not None:
                feat, lab = reference_view
                n = int(lab.reshape(-1).shape[0])
                feats.append(feat)
                labs.append(lab.reshape(-1))
                roles.append(torch.ones(n, dtype=torch.long))
            if not feats:
                return None
            return torch.cat(feats), torch.cat(labs), torch.cat(roles)

        def _fit_keep(predictor, packed, keep: str, gen_seed: int, *, chosen=None, phi=None):
            feats_all, labs_all, roles_all = packed
            margin_w = (predictor.cls_score.weight[1] - predictor.cls_score.weight[0]).detach().float().to(feats_all.device)
            margin_b = (predictor.cls_score.bias[1] - predictor.cls_score.bias[0]).detach().float().to(feats_all.device)
            scores_all = feats_all.detach().float() @ margin_w.reshape(-1) + margin_b
            if chosen is None:
                chosen = background_keep_indices(
                    labs_all, NEGATIVE_TO_POSITIVE, torch.Generator().manual_seed(gen_seed),
                    scores=scores_all, roles=roles_all, keep=keep,
                )
            stats = reference_keep_report(roles_all, labs_all, scores_all, chosen)
            stats["negative_keep"] = keep
            stats["reference_r_kept"] = int((
                (roles_all[chosen] == 1) & (labs_all.reshape(-1)[chosen] <= 0)
            ).sum())
            try:
                if phi is not None:
                    gap = fit_class_margin_with_phi_(
                        predictor, feats_all[chosen], labs_all.reshape(-1)[chosen], phi,
                    )
                else:
                    gap = fit_class_margin_(
                        predictor, feats_all[chosen], labs_all.reshape(-1)[chosen], ridge_lambda,
                    )
            except (ValueError, torch.linalg.LinAlgError):
                gap = None
            return gap, stats, chosen, scores_all

        for index, episode in enumerate(episodes, start=1):
            episode_started = perf_counter()
            # 每条从底座权重重开。联合/消融臂打分后若不复位，下一条会带着上一条的注入。
            _restore(base_weights)
            _seed(index)
            signature = task_signature(
                adapter, episode, bank, detector, device_t, settings, theta0_state,
                writable_cache=writable_cache, read_only=False, extra_caches=extra_caches,
            )
            support = signature["support_records"]
            reference = adapter.build_episode_records(episode, roles=("reference",))
            local_records = list(support) + list(reference)
            keys = {name: signature["keys"][name] for name in ("Appearance", "Morphology", "Difference")}
            snapshot = {key: value.detach().cpu().clone() for key, value in detector.state_dict().items()}
            grads = support_packed_grads(detector, support, device_t, settings, bank["layouts"])
            _restore(snapshot)
            step_l2 = {
                module: float(alphas[module]) * float(torch.linalg.vector_norm(grads[module].reshape(-1)))
                for module in MODULES
            }
            allowed = allowed_source_families(episode)
            excluded = excluded_experience_group(bank, str(episode["family_id"]))
            retrieve_modules = (
                ("RoiFeature", "Backbone", "Class", "Where") if ablation
                else ("RoiFeature", "Backbone", "Class")
            )
            retrieved = {
                module: retrieve_module_experience(
                    bank, module, keys[KEY_FOR_MODULE[module]], excluded, allowed,
                )
                for module in retrieve_modules
            }
            picked = {
                "roi": _top_candidates(retrieved["RoiFeature"], 2),
                "backbone": _top_candidates(retrieved["Backbone"], 2),
                "class": _top_candidates(retrieved["Class"], 1),
            }
            if ablation:
                picked["where"] = _top_candidates(retrieved["Where"], 1)
            if not picked["class"]:
                raise RuntimeError(f"{episode['episode_id']} 没有可用的 Class 卡")

            def _named(module: str, candidate: dict) -> dict:
                gain = float(rho) * float(step_l2[module])
                return _candidate_named(candidate, bank["layouts"][module], gain)

            class_named = _named("Class", picked["class"][0])
            if ablation or joint_pair:
                evaluation["batch_size"] = 1
                evaluation["prefetch_images"] = False if joint_pair else True
                arms = {}
                catalog = {
                    "Backbone": picked["backbone"],
                    "RoiFeature": picked["roi"],
                    "Where": picked.get("where") or [],
                }
                specs_all = joint_pair_arm_specs(rho) if joint_pair else ablation_arm_specs()
                grouped: dict[tuple, list] = {}
                for spec in specs_all:
                    key = (tuple(spec["borrow"]), bool(spec.get("sgd")), bool(spec.get("freeze_head")))
                    grouped.setdefault(key, []).append(spec)
                for (borrow_spec, do_sgd, do_freeze), specs in grouped.items():
                    borrow = {}
                    missing = False
                    for module, slot, arm_rho in borrow_spec:
                        choices = catalog.get(module) or []
                        if slot >= len(choices):
                            missing = True
                            break
                        gain = float(arm_rho) * float(step_l2[module])
                        borrow.update(_candidate_named(choices[slot], bank["layouts"][module], gain))
                    if missing:
                        continue
                    _restore(snapshot)
                    _seed(index)
                    if do_freeze:
                        head_saved = {
                            name: parameter.detach().clone()
                            for name, parameter in detector.named_parameters()
                            if name.startswith("roi_heads.box_predictor.")
                        }
                    if do_sgd:
                        detector.train()
                        retrieval_support_adapt(detector, support, device_t, settings, alphas, borrow)
                    elif borrow:
                        _add_named_delta(detector, borrow)
                    if do_freeze:
                        with torch.no_grad():
                            for name, parameter in detector.named_parameters():
                                if name in head_saved:
                                    parameter.copy_(head_saved[name])
                    detector.eval()
                    adapted = {key: value.detach().cpu().clone() for key, value in detector.state_dict().items()}
                    shared_fit = None
                    if any(spec.get("translate") for spec in specs):
                        views = _views(list(support) + list(reference))
                        if views:
                            shared_fit = cap_background(
                                torch.cat([view[0] for view in views]),
                                torch.cat([view[1] for view in views]),
                                NEGATIVE_TO_POSITIVE,
                                torch.Generator().manual_seed(seed + index),
                            )
                    for spec in specs:
                        _restore(adapted)
                        if spec.get("prior") and class_named:
                            _add_named_delta(detector, class_named)
                        if spec.get("translate") and shared_fit is not None:
                            try:
                                fit_class_margin_(
                                    detector.roi_heads.box_predictor, shared_fit[0], shared_fit[1], ridge_lambda,
                                )
                            except (ValueError, torch.linalg.LinAlgError):
                                pass
                        if spec.get("box_step"):
                            from training.experience_bank import MODULE_PREFIXES, apply_module_inner_step
                            from training.theta0 import _mean_module_grads

                            detector.train()
                            _box_loss, box_grads = _mean_module_grads(detector, support, device_t, settings)
                            del _box_loss
                            trainable = [name for name, parameter in detector.named_parameters() if parameter.requires_grad]
                            for grad, name in zip(box_grads, trainable):
                                owners = [label for label, prefixes in MODULE_PREFIXES.items() if name.startswith(prefixes)]
                                if owners != ["Box"]:
                                    grad.zero_()
                            apply_module_inner_step(detector, box_grads, alphas, float(settings["grad_clip_norm"]))
                            detector.eval()
                        score = _score_adapted_episode(detector, episode, adapter, device_t, evaluation)
                        delta = 0.0 if spec["name"] == "k1" else float(score["ap50"]) - float(arms["k1"]["ap50"])
                        arms[spec["name"]] = {
                            "ap50": float(score["ap50"]),
                            "ap75": score.get("ap75"),
                            "delta": delta,
                            "bb_slot": spec.get("bb_slot"),
                            "roi_slot": spec.get("roi_slot"),
                        }
                result["episodes"][episode["episode_id"]] = {
                    "episode_id": episode["episode_id"],
                    "family_id": episode["family_id"],
                    "product": f"{episode['dataset_id']}:{episode['product_id']}",
                    "cards": {
                        "class": picked["class"][0]["card_ids"],
                        "roi": [row["card_ids"] for row in picked["roi"]],
                        "backbone": [row["card_ids"] for row in picked["backbone"]],
                    },
                    "arms": arms,
                }
                if joint_pair and fixed_arms_cache is not None:
                    cached = fixed_arms_cache.get(str(episode["episode_id"]))
                    if cached is not None:
                        checks = {
                            "k1": ("null", "k1"),
                            "trans": ("trans", JOINT_TRANS_NAME),
                            "fixed_bb": ("fixed_bb", "joint_bb0_roin"),
                        }
                        diffs = {}
                        for label, (cache_key, arm_name) in checks.items():
                            if arm_name not in arms or cached.get(cache_key) is None:
                                continue
                            diffs[label] = abs(float(arms[arm_name]["ap50"]) - float(cached[cache_key]["ap50"]))
                        if diffs:
                            max_diff = max(diffs.values())
                            result.setdefault("cache_checks", []).append({
                                "episode_id": episode["episode_id"],
                                "max_diff": max_diff,
                                "diffs": diffs,
                            })
                            if max_diff > 1e-5:
                                raise RuntimeError(
                                    f"联合配对与 H1 固定三臂缓存不一致：{episode['episode_id']} diffs={diffs}"
                                )
                def _delta(name: str) -> str:
                    if name not in arms:
                        return "na"
                    return f"{arms[name]['delta']:+.3f}"
                if joint_pair:
                    best_name = max(
                        (name for name in arms if name != "k1"),
                        key=lambda name: float(arms[name]["ap50"]),
                        default="na",
                    )
                    print(
                        f"联合 {index}/{len(episodes)} {episode['episode_id']} "
                        f"k1={arms['k1']['ap50']:.3f} trans={_delta(JOINT_TRANS_NAME)} "
                        f"best={best_name}:{_delta(best_name)} "
                        f"bb0={_delta('joint_bb0_roin')} bb1={_delta('joint_bb1_roin')} "
                        f"roi0={_delta('joint_bbn_roi0')} roi1={_delta('joint_bbn_roi1')} "
                        f"sec={perf_counter() - episode_started:.0f}",
                        flush=True,
                    )
                else:
                    print(
                        f"消融 {index}/{len(episodes)} {episode['episode_id']} "
                        f"k1={arms['k1']['ap50']:.3f} trans={_delta('trans')} "
                        f"bb={_delta('bb_r05')}/{_delta('bb_r10')}/{_delta('bb_r20')} "
                        f"roi={_delta('roi_r10')} where={_delta('where_r10')} "
                        f"combo={_delta('bb_roi_where')} sec={perf_counter() - episode_started:.0f}",
                        flush=True,
                    )
                _restore(base_weights)
                _write(result)
                del grads, snapshot
                continue
            plans = {"k1": ({}, False), "trans": ({}, True)}
            if not support_loo:
                plans["raw_cls"] = (class_named, False)
            for slot, candidate in enumerate(picked["roi"]):
                plans[f"trans_roi{slot}"] = (_named("RoiFeature", candidate), True)
                if not support_loo:
                    plans[f"raw_roi{slot}_cls"] = ({**_named("RoiFeature", candidate), **class_named}, False)
            for slot, candidate in enumerate(picked["backbone"]):
                plans[f"trans_bb{slot}"] = (_named("Backbone", candidate), True)
                if not support_loo:
                    plans[f"raw_bb{slot}_cls"] = ({**_named("Backbone", candidate), **class_named}, False)

            arms = {}
            for name, (borrow, translate) in plans.items():
                _seed(index)
                detector.train()
                retrieval_support_adapt(detector, support, device_t, settings, alphas, borrow)
                detector.eval()
                support_gap = None
                loo_gap = None
                predictor = detector.roi_heads.box_predictor
                if class_named and (translate or support_loo and name == "k1"):
                    if translate:
                        _add_named_delta(detector, class_named)
                if translate or (support_loo and name == "k1"):
                    support_views = _views(support)
                    reference_views = _views(reference)
                    reference_view = None
                    if reference_views:
                        reference_view = (
                            torch.cat([view[0] for view in reference_views]),
                            torch.cat([view[1] for view in reference_views]),
                        )
                    margin_w = (predictor.cls_score.weight[1] - predictor.cls_score.weight[0]).detach()
                    margin_b = (predictor.cls_score.bias[1] - predictor.cls_score.bias[0]).detach()
                    if name == "k1":
                        fg_features = [view[0][view[1] > 0] for view in support_views if int((view[1] > 0).sum()) > 0]
                        if fg_features and reference_view is not None and int((reference_view[1] <= 0).sum()) > 0:
                            design = torch.cat(fg_features).detach().float()
                            bg = reference_view[0][reference_view[1] <= 0].detach().float()
                            loo_gap = binary_auc(
                                design @ margin_w.detach().float().cpu() + margin_b.detach().float().cpu(),
                                bg @ margin_w.detach().float().cpu() + margin_b.detach().float().cpu(),
                            )
                    elif support_views:
                        loo_gap = support_loo_gap(
                            support_views, reference_view, margin_w, margin_b, ridge_lambda,
                            torch.Generator().manual_seed(seed + index),
                        )
                        packed = _pack_views(support_views, reference_view)
                        if packed is not None:
                            saved_w = predictor.cls_score.weight.detach().clone()
                            saved_b = predictor.cls_score.bias.detach().clone()
                            support_gap, keep_stats, chosen_a, scores_all = _fit_keep(
                                predictor, packed, keep_mode, seed + index,
                                phi=compare_phi,
                            )
                            score = _score_adapted_episode(detector, episode, adapter, device_t, evaluation)
                            arms[name] = {
                                "ap50": float(score["ap50"]),
                                "ap75": score.get("ap75"),
                                "support_gap": support_gap,
                                "loo_gap": loo_gap,
                                **keep_stats,
                            }
                            if compare_negative_keep and translate:
                                with torch.no_grad():
                                    predictor.cls_score.weight.copy_(saved_w)
                                    predictor.cls_score.bias.copy_(saved_b)
                                chosen_b = equal_replace_reference_negatives(
                                    chosen_a, packed[1], packed[2], scores_all,
                                )
                                equal_gap, equal_stats, _, _ = _fit_keep(
                                    predictor, packed, "equal_replace", seed + index,
                                    chosen=chosen_b, phi=compare_phi,
                                )
                                equal_score = _score_adapted_episode(
                                    detector, episode, adapter, device_t, evaluation,
                                )
                                arms[f"{name}_equal"] = {
                                    "ap50": float(equal_score["ap50"]),
                                    "ap75": equal_score.get("ap75"),
                                    "support_gap": equal_gap,
                                    "loo_gap": loo_gap,
                                    **equal_stats,
                                }
                            _restore(snapshot)
                            loo_txt = "" if loo_gap is None else f" loo={loo_gap:+.3f}"
                            print(
                                (
                                    f"  {name} ap50={score['ap50']:.4f} "
                                    f"d={score['ap50'] - arms['k1']['ap50']:+.4f}{loo_txt}"
                                    + (
                                        f" B-A={equal_score['ap50'] - score['ap50']:+.4f}"
                                        f" top8={keep_stats.get('reference_topk_kept')}/"
                                        f"{equal_stats.get('reference_topk_kept')}"
                                        f" R={keep_stats.get('reference_r_kept')}/"
                                        f"{equal_stats.get('reference_r_kept')}"
                                        if compare_negative_keep and translate else ""
                                    )
                                ) if name != "k1" else f"  k1 ap50={score['ap50']:.4f}{loo_txt}",
                                flush=True,
                            )
                            continue
                score = _score_adapted_episode(detector, episode, adapter, device_t, evaluation)
                _restore(snapshot)
                arms[name] = {
                    "ap50": float(score["ap50"]),
                    "ap75": score.get("ap75"),
                    "support_gap": support_gap,
                    "loo_gap": loo_gap,
                }
                loo_txt = "" if loo_gap is None else f" loo={loo_gap:+.3f}"
                print(
                    (
                        f"  {name} ap50={score['ap50']:.4f} "
                        f"d={score['ap50'] - arms['k1']['ap50']:+.4f}{loo_txt}"
                    ) if name != "k1" else f"  k1 ap50={score['ap50']:.4f}{loo_txt}",
                    flush=True,
                )
            result["episodes"][episode["episode_id"]] = {
                "episode_id": episode["episode_id"],
                "family_id": episode["family_id"],
                "product": f"{episode['dataset_id']}:{episode['product_id']}",
                "cards": {
                    "class": picked["class"][0]["card_ids"],
                    "roi": [row["card_ids"] for row in picked["roi"]],
                    "backbone": [row["card_ids"] for row in picked["backbone"]],
                },
                "arms": arms,
            }
            print(
                f"坐标 {index}/{len(episodes)} {episode['episode_id']} "
                f"k1={arms['k1']['ap50']:.4f} sec={perf_counter() - episode_started:.0f}",
                flush=True,
            )
            _restore(base_weights)
            _write(result)
            del grads, snapshot

        result["summary"] = (
            summarize_joint_pair(result["episodes"]) if joint_pair
            else summarize_translation_ablation(result["episodes"]) if ablation
            else summarize_support_loo(result["episodes"]) if support_loo
            else summarize_coordinate_probe(result["episodes"])
        )
        result["elapsed_seconds"] = perf_counter() - started
        result["complete"] = True
        _write(result)
        summary = result["summary"]
        if joint_pair:
            oracle = summary["oracle"]
            flip = summary["rank_flip"]
            print(
                f"联合配对完成 k1={summary['k1_product_macro_ap50']:.4f} "
                f"trans={summary['trans_product_macro_ap50']:.4f} "
                f"oracle_joint={oracle['joint_product_macro_ap50']:.4f} "
                f"oracle_single={oracle['single_product_macro_ap50']:.4f} "
                f"joint-single={oracle['joint_minus_single']:+.4f} "
                f"worth={oracle['joint_worth_training']} "
                f"flip={flip['comparable_episodes']}/{flip['episodes']} "
                f"rate={'na' if flip['flip_rate'] is None else format(flip['flip_rate'], '.3f')}",
                flush=True,
            )
            ordered = sorted(
                summary["arms"].items(),
                key=lambda item: item[1]["product_macro_delta_vs_k1"],
                reverse=True,
            )
            for name, info in ordered:
                print(
                    f"臂 {name} ap={info['product_macro_ap50']:.4f} "
                    f"dK1={info['product_macro_delta_vs_k1']:+.4f} "
                    f"dTrans={info['product_macro_delta_vs_trans']:+.4f} "
                    f"+{info['positive_vs_k1']}/-{info['negative_vs_k1']} "
                    f"worst={info['worst_vs_k1']:+.4f} {info['worst_episode']}",
                    flush=True,
                )
            print(f"oracle 选择计数 {oracle['choice_counts']}", flush=True)
        elif ablation:
            print(f"翻译消融完成 k1={summary['k1_mean_ap50']:.4f}", flush=True)
            ordered = sorted(summary["arms"].items(), key=lambda item: item[1]["mean_delta"], reverse=True)
            for name, info in ordered:
                print(
                    f"臂 {name} d={info['mean_delta']:+.4f} "
                    f"+{info['positive']}/-{info['negative']} "
                    f"worst={info['worst']:+.4f} {info['worst_episode']}",
                    flush=True,
                )
        elif support_loo:
            agree = summary["trans_vs_k1_agree"]
            rank = summary["arm_rank_agree"]
            caught = summary["backbone_crash_caught"]
            print(
                f"留一打分完成 翻译对K1 {summary['trans_vs_k1_compared']} 条"
                f" 同序={'na' if agree is None else f'{agree:.3f}'}"
                f" 臂排序同序={'na' if rank is None else f'{rank:.3f}'}"
                f" 崩溃拦住={'na' if caught is None else f'{caught:.3f}'}"
                f"/{summary['backbone_crash_episodes']}",
                flush=True,
            )
        else:
            print(
                f"坐标探针完成 k1={summary['k1_mean_ap50']:.4f} "
                f"support_agrees={summary['support_agrees_with_query']}",
                flush=True,
            )
            for name, info in summary["flip"].items():
                rate = info["flip_rate"]
                rate_txt = "na" if rate is None else f"{rate:.3f}"
                print(f"变号 {name} n={info['comparable_episodes']} rate={rate_txt}", flush=True)
            for name, info in summary["arms"].items():
                print(f"臂 {name} mean={info['mean_ap50']:.4f} d={info['mean_delta_vs_k1']:+.4f}", flush=True)
            keep_info = summary.get("negative_keep")
            if keep_info:
                print(
                    f"等量替换 family_macro B−A={keep_info['family_macro']:+.4f} "
                    f"episode_mean={keep_info['episode_mean']:+.4f} "
                    f"worst={keep_info['worst']:+.4f} {keep_info['worst_episode']} "
                    f"最差族 {keep_info['worst_family']}={keep_info['worst_family_delta']:+.4f} "
                    f"top8 A/B={keep_info['random_topk_kept_mean']}/{keep_info['equal_topk_kept_mean']} "
                    f"R保留={keep_info['r_kept_mean']}",
                    flush=True,
                )
                for family, mean in sorted(keep_info["family_mean"].items()):
                    print(f"  族 {family} B−A={mean:+.4f}", flush=True)
    return result


def summarize_phi_pair(episodes: dict) -> dict:
    """同一 φ 内，强制上游相对「仅 Class」的产品族宏平均。"""
    rows = list(episodes.values())
    if not rows:
        raise ValueError("φ 配对消融没有 Episode")
    summary = {}
    for phi_name, base_name, extras in (
        ("p0", "p0_class", ("p0_bb", "p0_roi")),
        ("e2", "e2_class", ("e2_bb", "e2_roi")),
    ):
        arms = {}
        base_values = [float(row["arms"][base_name]["ap50"]) for row in rows]
        arms[base_name] = {
            "mean_ap50": float(sum(base_values) / len(base_values)),
            "family_macro_delta": 0.0,
        }
        for name in extras:
            by_family: dict[str, list[float]] = {}
            deltas = []
            for row in rows:
                delta = float(row["arms"][name]["ap50"]) - float(row["arms"][base_name]["ap50"])
                deltas.append(delta)
                by_family.setdefault(str(row["family_id"]), []).append(delta)
            family_mean = {family: float(sum(values) / len(values)) for family, values in by_family.items()}
            worst_at = min(range(len(deltas)), key=lambda index: deltas[index])
            arms[name] = {
                "mean_ap50": float(sum(float(row["arms"][name]["ap50"]) for row in rows) / len(rows)),
                "episode_mean_delta": float(sum(deltas) / len(deltas)),
                "family_macro_delta": float(sum(family_mean.values()) / len(family_mean)),
                "family_mean": family_mean,
                "worst": float(deltas[worst_at]),
                "worst_episode": rows[worst_at]["episode_id"],
                "positive": sum(delta > 1e-4 for delta in deltas),
                "negative": sum(delta < -1e-4 for delta in deltas),
            }
        summary[phi_name] = arms
    return summary


def run_phi_pair_ablation(
    supervised,
    checkpoint,
    bank_dir,
    run_name: str,
    *,
    device: str = "cuda",
    rho: float = 0.1,
) -> dict:
    """冻结第 2 轮检查点，在同一求解器里比较 P0 φ 与学到的 φ。

    每行基线是上游全关、固定 Class Top-1。另外两列强制打开相似度最高的 Backbone 或 RoiFeature。
    """
    import json
    import os
    import re
    from pathlib import Path

    from training.bank_plan import GammaController, InnerLRController, excluded_experience_group, retrieve_module_experience, allowed_source_families
    from training.checkpoints import b0_run_directory, load_checkpoint
    from training.coordinate_translate import TranslatePhi, current_class_margin, translate_block, translate_class_head_
    from training.experience_bank import load_experience_bank, retrieval_support_adapt, support_packed_grads, task_signature
    from training.meta_transfer import _completed_theta0, _score_adapted_episode
    from training.retrieval_memory import KEY_FOR_MODULE
    from training.theta0 import _add_named_delta, load_meta_val_episodes
    from common.io import load_config, named_config_path, project_root
    from data_proc.detection import UnifiedDetectionAdapter
    from models.detector import b0_model_config, build_faster_rcnn

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError("run-name 只能使用字母、数字、连字符和下划线")
    if rho <= 0.0:
        raise ValueError("ρ 必须 > 0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device_t = torch.device(device)
    if device_t.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    checkpoint = Path(checkpoint).resolve(strict=True)
    payload = load_checkpoint(checkpoint)
    if "model" not in payload or not (payload.get("gamma_state") or payload.get("policy_state")):
        raise KeyError("φ 配对消融需要含 model 和 gamma_state 的检查点，请传 query_best.pt")
    last = checkpoint.parent / "last.pt"
    if not last.is_file():
        raise FileNotFoundError(f"φ 配对消融需要同目录 last.pt：{last}")
    settings = dict(load_checkpoint(last)["provenance"]["fomaml_settings"])
    settings["ignore_iou"] = float(load_config(named_config_path("baseline.yaml"))["evaluation"]["ignore_iou"])
    provenance = load_checkpoint(last)["provenance"]
    episodes = load_meta_val_episodes(provenance, 0, int(provenance["seed"]))
    family_ids = sorted({str(row["family_id"]) for row in episodes})
    bank = load_experience_bank(Path(bank_dir).resolve(strict=True))
    alpha = InnerLRController()
    alpha.load_state_dict(payload["inner_lr_state"])
    alphas, _hits = alpha.current()
    controller = GammaController()
    controller.load_state_dict(payload.get("policy_state") or payload["gamma_state"])
    learned = controller.policy.translate_phi
    learned.eval()
    for parameter in learned.parameters():
        parameter.requires_grad_(False)
    p0_block = translate_block()
    p0_block.update({
        "ridge_lambda": 1.0,
        "beta": 1.0,
        "positive_weight": 1.0,
        "hard_negative_fraction": 1e-4,
        "negative_keep": "random",
    })
    p0_phi = TranslatePhi(p0_block)
    p0_phi.eval()
    for parameter in p0_phi.parameters():
        parameter.requires_grad_(False)
    warmup, _hash = _completed_theta0(Path(supervised).resolve(strict=True))
    adapter = UnifiedDetectionAdapter(load_config(named_config_path("baseline.yaml")))
    model_config = b0_model_config(warmup["provenance"]["settings"]["model"])
    theta0_state = warmup["model"]
    del warmup
    holdout_cfg = load_config(named_config_path("holdout_eval.yaml"))
    root = project_root()
    run_dir = root / holdout_cfg["output_dir"] / f"fold_{int(provenance['fold_id'])}" / run_name
    evaluation = dict(load_config(named_config_path("baseline.yaml"))["evaluation"])
    evaluation["batch_size"] = 1
    evaluation["prefetch_images"] = False
    seed = int(holdout_cfg.get("seed", 20261120))
    learned_values = {key: float(value.detach()) for key, value in learned.values().items()}
    p0_values = {key: float(value.detach()) for key, value in p0_phi.values().items()}
    result = {
        "complete": False,
        "protocol": "v6_phi_pair_ablation",
        "provenance": {
            "checkpoint": str(checkpoint),
            "checkpoint_epoch": payload.get("epoch"),
            "experience_bank": str(Path(bank_dir).resolve()),
            "eval_split": "meta_val",
            "episodes": len(episodes),
            "family_ids": family_ids,
            "episode_ids": [str(row["episode_id"]) for row in episodes],
            "rho": float(rho),
            "negative_keep": "random",
            "p0_phi": p0_values,
            "learned_phi": learned_values,
        },
        "episodes": {},
        "summary": {},
    }
    path = run_dir / "metrics.json"

    def _write(payload_out: dict) -> None:
        path.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    specs = (
        ("p0_class", p0_phi, None),
        ("p0_bb", p0_phi, "Backbone"),
        ("p0_roi", p0_phi, "RoiFeature"),
        ("e2_class", learned, None),
        ("e2_bb", learned, "Backbone"),
        ("e2_roi", learned, "RoiFeature"),
    )
    with b0_run_directory(run_dir, resume=False):
        _write(result)
        started = perf_counter()
        detector = build_faster_rcnn(model_config, initialize_backbone=False).to(device_t)
        detector.load_state_dict(payload["model"], strict=True)
        print(
            f"φ配对 split=meta_val 族={len(family_ids)} 条={len(episodes)} "
            f"检查点epoch={payload.get('epoch')} "
            f"P0 β={p0_values['beta']:.3f} λ={p0_values['lambda']:.3f} "
            f"第2轮 β={learned_values['beta']:.3f} λ={learned_values['lambda']:.3f}",
            flush=True,
        )
        print(f"φ配对产品族：{', '.join(family_ids)}", flush=True)

        def _seed(index: int) -> None:
            torch.manual_seed(seed + int(index))
            if device_t.type == "cuda":
                torch.cuda.manual_seed_all(seed + int(index))

        def _restore(snapshot) -> None:
            detector.load_state_dict(snapshot, strict=True)
            detector.eval()

        for index, episode in enumerate(episodes, start=1):
            episode_started = perf_counter()
            _seed(index)
            signature = task_signature(
                adapter, episode, bank, detector, device_t, settings, theta0_state,
                writable_cache=run_dir / "feature_cache", read_only=False,
                extra_caches=[run_dir / "feature_cache"],
            )
            support = signature["support_records"]
            reference = adapter.build_episode_records(episode, roles=("reference",))
            local_records = list(support) + list(reference)
            keys = {name: signature["keys"][name] for name in ("Appearance", "Morphology", "Difference")}
            snapshot = {key: value.detach().cpu().clone() for key, value in detector.state_dict().items()}
            grads = support_packed_grads(detector, support, device_t, settings, bank["layouts"])
            _restore(snapshot)
            step_l2 = {
                module: float(alphas[module]) * float(torch.linalg.vector_norm(grads[module].reshape(-1)))
                for module in MODULES
            }
            allowed = allowed_source_families(episode)
            excluded = excluded_experience_group(bank, str(episode["family_id"]))
            picked = {}
            for module in ("Class", "Backbone", "RoiFeature"):
                rows = _top_candidates(retrieve_module_experience(
                    bank, module, keys[KEY_FOR_MODULE[module]], excluded, allowed,
                ), 1)
                if not rows:
                    raise RuntimeError(f"{episode['episode_id']} 没有可用的 {module} 卡")
                picked[module] = rows[0]

            def _named(module: str) -> dict:
                gain = float(rho) * float(step_l2[module])
                return _candidate_named(picked[module], bank["layouts"][module], gain)

            class_named = _named("Class")
            upstream_named = {"Backbone": _named("Backbone"), "RoiFeature": _named("RoiFeature")}
            arms = {}
            for name, phi, upstream in specs:
                _restore(snapshot)
                _seed(index)
                detector.train()
                borrow = {} if upstream is None else dict(upstream_named[upstream])
                retrieval_support_adapt(detector, support, device_t, settings, alphas, borrow)
                detector.eval()
                predictor = detector.roi_heads.box_predictor
                before_w, before_b = current_class_margin(predictor)
                if class_named:
                    _add_named_delta(detector, class_named)
                prior_w, prior_b = current_class_margin(predictor)
                translate_class_head_(
                    detector, local_records, device_t, float(settings["ignore_iou"]), phi,
                    torch.Generator().manual_seed(seed + index),
                )
                score = _score_adapted_episode(detector, episode, adapter, device_t, evaluation)
                arms[name] = {
                    "ap50": float(score["ap50"]),
                    "ap75": score.get("ap75"),
                    "upstream": upstream or "class",
                    "margin_l1_before_prior": float(before_w.abs().sum() + before_b.abs()),
                    "margin_l1_after_prior": float(prior_w.abs().sum() + prior_b.abs()),
                }
                _restore(snapshot)
            result["episodes"][episode["episode_id"]] = {
                "episode_id": episode["episode_id"],
                "family_id": episode["family_id"],
                "class_card": picked["Class"]["card_ids"],
                "class_sim": float(picked["Class"]["sim"]),
                "backbone_card": picked["Backbone"]["card_ids"],
                "roi_card": picked["RoiFeature"]["card_ids"],
                "arms": arms,
            }
            print(
                f"φ配对 {index}/{len(episodes)} {episode['episode_id']} "
                f"p0 {arms['p0_class']['ap50']:.4f}/{arms['p0_bb']['ap50'] - arms['p0_class']['ap50']:+.4f}/"
                f"{arms['p0_roi']['ap50'] - arms['p0_class']['ap50']:+.4f} "
                f"e2 {arms['e2_class']['ap50']:.4f}/{arms['e2_bb']['ap50'] - arms['e2_class']['ap50']:+.4f}/"
                f"{arms['e2_roi']['ap50'] - arms['e2_class']['ap50']:+.4f} "
                f"sec={perf_counter() - episode_started:.0f}",
                flush=True,
            )
            _write(result)
            del grads, snapshot
        result["summary"] = summarize_phi_pair(result["episodes"])
        result["elapsed_seconds"] = perf_counter() - started
        result["complete"] = True
        _write(result)
        for phi_name, arms in result["summary"].items():
            for name, info in arms.items():
                if "family_macro_delta" in info and name.endswith("_class"):
                    print(f"{name} mean={info['mean_ap50']:.4f}", flush=True)
                    continue
                print(
                    f"{name} mean={info['mean_ap50']:.4f} "
                    f"family_macro={info['family_macro_delta']:+.4f} "
                    f"worst={info['worst']:+.4f} {info['worst_episode']}",
                    flush=True,
                )
    return result
