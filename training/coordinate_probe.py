"""P0：冻结底座上比较「直接相加」和「翻译后再打分」的下游 AP 是否变号。

不更新 θ 和 ψ。上游卡按相似度取前两张，Class 卡固定为相似度最高的一张。
翻译只改分类头：在已经注入上游并完成 Support 一步之后，用 Support 与正常参照的 RoI 特征
把当前分类间隔平移到本地样本上。查询 AP 在这组权重上计算。
"""

from __future__ import annotations

from time import perf_counter

import torch

from training.retrieval_memory import MODULES

RIDGE_BIAS_SCALE = 0.01
NEGATIVE_TO_POSITIVE = 4
AP_DEADZONE = 0.01


def solve_class_margin(
    features: torch.Tensor,
    labels: torch.Tensor,
    margin_w: torch.Tensor,
    margin_b: torch.Tensor,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从当前分类间隔出发，用本地正负样本解出修正后的间隔。不写回检测器。"""
    if lam < 0.0:
        raise ValueError("ridge λ 必须 ≥ 0")
    fg = labels.reshape(-1) > 0
    if int(fg.sum()) < 1 or int((~fg).sum()) < 1:
        raise ValueError("翻译分类头需要同时有前景框和背景框")
    design = features.detach().float()
    positive = fg.to(device=design.device)
    target = torch.where(positive, torch.ones(design.shape[0]), -torch.ones(design.shape[0]))
    base_w = margin_w.detach().float().reshape(-1).to(design.device)
    base_b = margin_b.detach().float().reshape(()).to(design.device)
    residual = target - (design @ base_w + base_b)
    matrix = torch.cat([design, torch.ones(design.shape[0], 1, device=design.device)], dim=1)
    gram = matrix.transpose(0, 1) @ matrix
    scale = float(design.pow(2).mean().clamp_min(1e-8)) * int(design.shape[0])
    regularizer = torch.eye(gram.shape[0], device=gram.device)
    regularizer[-1, -1] = RIDGE_BIAS_SCALE
    solved = torch.linalg.solve(gram + float(lam) * scale * regularizer, matrix.transpose(0, 1) @ residual)
    return base_w + solved[:-1], base_b + solved[-1]


def binary_auc(positive: torch.Tensor, negative: torch.Tensor) -> float | None:
    """正样本分数高于负样本的比例。与间隔的绝对尺度无关。"""
    pos = positive.detach().float().reshape(-1)
    neg = negative.detach().float().reshape(-1)
    if int(pos.numel()) < 1 or int(neg.numel()) < 1:
        return None
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).float().mean() + 0.5 * (diff == 0).float().mean())


def margin_gap(features: torch.Tensor, labels: torch.Tensor, margin_w: torch.Tensor, margin_b: torch.Tensor) -> float | None:
    """正样本平均间隔减去负样本平均间隔。缺一类时无法比较。"""
    fg = labels.reshape(-1) > 0
    if int(fg.sum()) < 1 or int((~fg).sum()) < 1:
        return None
    design = features.detach().float()
    scores = design @ margin_w.detach().float().reshape(-1).to(design.device) + margin_b.detach().float().to(design.device)
    return float(scores[fg.to(scores.device)].mean() - scores[~fg.to(scores.device)].mean())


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


def fit_class_margin_(predictor, features: torch.Tensor, labels: torch.Tensor, lam: float) -> float:
    """把分类间隔沿本地正负样本做一次岭回归修正。返回修正后的正负间隔差。"""
    weight = predictor.cls_score.weight
    bias = predictor.cls_score.bias
    updated_w, updated_b = solve_class_margin(
        features, labels, weight[1] - weight[0], bias[1] - bias[0], lam,
    )
    with torch.no_grad():
        weight[1].copy_((updated_w / 2).to(dtype=weight.dtype))
        weight[0].copy_((-updated_w / 2).to(dtype=weight.dtype))
        bias[1].copy_((updated_b / 2).to(dtype=bias.dtype))
        bias[0].copy_((-updated_b / 2).to(dtype=bias.dtype))
    return margin_gap(features, labels, updated_w, updated_b)


def cap_background(features: torch.Tensor, labels: torch.Tensor, ratio: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """背景框多于前景的 ratio 倍时随机留下一部分，避免岭回归被背景淹没。"""
    fg = labels.reshape(-1) > 0
    keep_fg = torch.where(fg)[0]
    keep_bg = torch.where(~fg)[0]
    quota = max(int(keep_fg.numel()) * int(ratio), 1)
    if int(keep_bg.numel()) > quota:
        choice = torch.randperm(int(keep_bg.numel()), generator=generator)[:quota]
        keep_bg = keep_bg[choice]
    chosen = torch.cat([keep_fg, keep_bg])
    return features[chosen], labels.reshape(-1)[chosen]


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
    arm_names = sorted({key for row in rows for key in row["arms"]})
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
    return {
        "episodes": len(rows),
        "k1_mean_ap50": k1_mean,
        "flip": flips,
        "arms": arm_means,
        "support_agrees_with_query": None if not aligned else float(sum(aligned) / len(aligned)),
        "support_compared_episodes": len(aligned),
        "deadzone": AP_DEADZONE,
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
    provenance = last_payload["provenance"]
    episodes = load_meta_val_episodes(provenance, 0, int(provenance["seed"]))
    if int(max_episodes) > 0:
        episodes = list(episodes)[: int(max_episodes)]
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
    result = {
        "complete": False,
        "protocol": "coordinate_probe_p0",
        "provenance": {
            "checkpoint": str(checkpoint),
            "experience_bank": str(Path(bank_dir).resolve()),
            "rho": float(rho),
            "ridge_lambda": float(ridge_lambda),
            "support_loo": bool(support_loo),
            "ablation": bool(ablation),
            "episodes": len(episodes),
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
        extra_caches = [item for item in _cache_directories(bank) if Path(item).is_dir()]
        writable_cache = run_dir / "feature_cache"
        print(
            f"坐标探针：{len(episodes)} 条 Meta-Val，ρ={rho:g}，ridge={ridge_lambda:g}"
            + ("，Support 留一打分" if support_loo else ""),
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

        for index, episode in enumerate(episodes, start=1):
            episode_started = perf_counter()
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
            retrieve_modules = ("RoiFeature", "Backbone", "Class", "Where") if ablation else ("RoiFeature", "Backbone", "Class")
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
            if ablation:
                evaluation["batch_size"] = 1
                evaluation["prefetch_images"] = True
                arms = {}
                catalog = {"Backbone": picked["backbone"], "RoiFeature": picked["roi"], "Where": picked.get("where") or []}
                grouped: dict[tuple, list] = {}
                for spec in ablation_arm_specs():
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
                        arms[spec["name"]] = {"ap50": float(score["ap50"]), "ap75": score.get("ap75"), "delta": delta}
                result["episodes"][episode["episode_id"]] = {
                    "episode_id": episode["episode_id"],
                    "family_id": episode["family_id"],
                    "product": f"{episode['dataset_id']}:{episode['product_id']}",
                    "arms": arms,
                }
                def _delta(name: str) -> str:
                    if name not in arms:
                        return "na"
                    return f"{arms[name]['delta']:+.3f}"
                print(
                    f"消融 {index}/{len(episodes)} {episode['episode_id']} "
                    f"k1={arms['k1']['ap50']:.3f} trans={_delta('trans')} "
                    f"bb={_delta('bb_r05')}/{_delta('bb_r10')}/{_delta('bb_r20')} "
                    f"roi={_delta('roi_r10')} where={_delta('where_r10')} "
                    f"combo={_delta('bb_roi_where')} sec={perf_counter() - episode_started:.0f}",
                    flush=True,
                )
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
                        pooled = support_views + ([reference_view] if reference_view is not None else [])
                        if pooled:
                            feats, labs = cap_background(
                                torch.cat([view[0] for view in pooled]),
                                torch.cat([view[1] for view in pooled]),
                                NEGATIVE_TO_POSITIVE,
                                torch.Generator().manual_seed(seed + index),
                            )
                            try:
                                support_gap = fit_class_margin_(predictor, feats, labs, ridge_lambda)
                            except (ValueError, torch.linalg.LinAlgError):
                                support_gap = None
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
            _write(result)
            del grads, snapshot

        result["summary"] = (
            summarize_translation_ablation(result["episodes"]) if ablation
            else summarize_support_loo(result["episodes"]) if support_loo
            else summarize_coordinate_probe(result["episodes"])
        )
        result["elapsed_seconds"] = perf_counter() - started
        result["complete"] = True
        _write(result)
        summary = result["summary"]
        if ablation:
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
    return result
