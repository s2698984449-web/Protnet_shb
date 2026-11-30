"""固定 θ/ψ 的析因诊断：强制打开候选增量，分开测模块开关、幅度和选卡。

正式注入仍走 z。这里用规划里的 logits / ρ / step 重算 mix，不乘 z，
用来回答「哪一组固定开关、多大 ρ、4 卡还是 Top-1」在 AP 上的因果差。
"""

from __future__ import annotations

from itertools import combinations
from time import perf_counter

import torch

from training.bank_storage import unpack_named
from training.retrieval_memory import MODULES
from training.transfer_policy import mix_cards_from_logits

HEADS = ("RoiFeature", "Box", "Class")
SHORT = {
    "Backbone": "Backbone",
    "Where": "Where",
    "RoiFeature": "Roi",
    "Box": "Box",
    "Class": "Class",
}
# 事先约定的判读阈值（产品宏平均 ΔAP50）。
ORACLE_GAP_MIN = 0.01
EFFECT_MIN = 0.005


def factorial_specs() -> list[dict]:
    """20 个变体：头模块 7 种子集 + 两个浅层单开 + 6 个剂量 + 4 个 Top-1 + 策略原门控。"""
    specs = []
    for width in range(1, len(HEADS) + 1):
        for combo in combinations(HEADS, width):
            specs.append(_switch(combo))
    specs.append(_switch(("Backbone",)))
    specs.append(_switch(("Where",)))
    for module in HEADS:
        for scale in (0.5, 2.0):
            specs.append({
                "name": f"dose:{SHORT[module]}@{scale:g}",
                "modules": HEADS,
                "scales": {module: float(scale)},
                "top_k": {},
                "kind": "dose",
                "dose_module": module,
                "dose_scale": float(scale),
            })
    for module in HEADS:
        specs.append({
            "name": f"card:{SHORT[module]}@top1",
            "modules": HEADS,
            "scales": {},
            "top_k": {module: 1},
            "kind": "card",
            "card_module": module,
        })
    specs.append({
        "name": "card:all@top1",
        "modules": HEADS,
        "scales": {},
        "top_k": {module: 1 for module in HEADS},
        "kind": "card",
        "card_module": "all",
    })
    specs.append({
        "name": "policy",
        "modules": (),
        "scales": {},
        "top_k": {},
        "kind": "policy",
    })
    names = [spec["name"] for spec in specs]
    if len(names) != len(set(names)):
        raise AssertionError(f"析因变体名称重复：{names}")
    return specs


def _switch(modules: tuple[str, ...]) -> dict:
    return {
        "name": "sw:" + "+".join(SHORT[module] for module in modules),
        "modules": tuple(modules),
        "scales": {},
        "top_k": {},
        "kind": "switch",
    }


def module_delta_named(
    plan: dict,
    layout: list[dict],
    *,
    scale: float,
    top_k: int | None,
    temperature: float,
) -> dict[str, torch.Tensor]:
    """用候选 logits 重算该模块增量。scale 乘在已截断的 ρ 上，允许剂量臂越过当前上限。"""
    logits = plan.get("card_logits")
    units = plan.get("units")
    mask = plan.get("candidate_mask")
    if not torch.is_tensor(logits) or not torch.is_tensor(units) or not torch.is_tensor(mask):
        return {}
    mix, _weights = mix_cards_from_logits(
        logits.detach().float().cpu(),
        units.detach().float().cpu(),
        mask.detach().bool().cpu(),
        temperature=float(temperature),
        top_k=top_k,
    )
    rho = plan.get("rho")
    rho_value = float(rho.detach()) if torch.is_tensor(rho) else float(rho or 0.0)
    step = float(plan.get("support_step_l2") or 0.0)
    gain = rho_value * step * float(scale)
    if gain == 0.0 or float(torch.linalg.vector_norm(mix)) <= 1e-8:
        return {}
    flat = (mix * gain).detach()
    if float(torch.linalg.vector_norm(flat)) <= 1e-8:
        return {}
    return unpack_named(flat, layout)


def assemble_factorial_named(
    plans: list[dict],
    layouts: dict,
    spec: dict,
    *,
    temperature: float,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """按变体组装 named。policy 只保留原 inject 为真的模块；其余变体忽略 z。"""
    by_module = {plan["module"]: plan for plan in plans}
    if spec["kind"] == "policy":
        modules = tuple(plan["module"] for plan in plans if plan.get("inject"))
    else:
        modules = tuple(spec["modules"])
    named: dict[str, torch.Tensor] = {}
    applied = []
    for module in modules:
        plan = by_module.get(module)
        if plan is None:
            continue
        part = module_delta_named(
            plan,
            layouts[module],
            scale=float(spec["scales"].get(module, 1.0)),
            top_k=spec["top_k"].get(module),
            temperature=temperature,
        )
        if not part:
            continue
        overlap = set(named) & set(part)
        if overlap:
            raise AssertionError(f"模块参数名重叠：{sorted(overlap)}")
        named.update(part)
        applied.append(module)
    return named, applied


def _product_macro(rows: list[dict], key: str) -> float:
    by_product: dict[str, list[float]] = {}
    for row in rows:
        by_product.setdefault(str(row["product"]), []).append(float(row[key]))
    if not by_product:
        raise ValueError("没有可汇总的析因结果")
    return float(sum(sum(values) / len(values) for values in by_product.values()) / len(by_product))


def summarize_factorial(episodes: dict, specs: list[dict]) -> dict:
    """产品宏平均 ΔAP50，以及事先约定的开关上限、剂量和 Top-1 判读。"""
    if not episodes:
        raise ValueError("析因诊断没有 Episode")
    rows = list(episodes.values())
    k1_macro = _product_macro(
        [{"product": row["product"], "ap50": row["null"]["ap50"]} for row in rows],
        "ap50",
    )
    by_variant = {}
    for spec in specs:
        name = spec["name"]
        packed = []
        for row in rows:
            cell = row["factorial"][name]
            packed.append({
                "product": row["product"],
                "ap50": float(cell["ap50"]),
                "delta": float(cell["ap50_delta"]),
                "applied": list(cell["applied_modules"]),
            })
        requested = list(spec["modules"]) if spec["kind"] != "policy" else []
        full_apply = 0
        if spec["kind"] != "policy":
            wanted = set(requested)
            full_apply = sum(set(item["applied"]) == wanted for item in packed)
        deltas = [item["delta"] for item in packed]
        by_variant[name] = {
            "kind": spec["kind"],
            "product_macro_ap50": _product_macro(packed, "ap50"),
            "product_macro_delta": float(_product_macro(packed, "ap50") - k1_macro),
            "episode_mean_delta": float(sum(deltas) / len(deltas)),
            "positive_episodes": sum(delta > 1e-6 for delta in deltas),
            "negative_episodes": sum(delta < -1e-6 for delta in deltas),
            "worst_episode_delta": float(min(deltas)),
            "full_apply_episodes": full_apply,
            "episodes": len(packed),
        }
    switches = [spec for spec in specs if spec["kind"] == "switch"]
    # 差值相同时优先模块更少的开关，避免把零增益模块算进「最佳」。
    best_switch = max(
        switches,
        key=lambda spec: (
            by_variant[spec["name"]]["product_macro_delta"],
            -len(spec["modules"]),
        ),
    )
    oracle_rows = []
    oracle_choice_counts: dict[str, int] = {}
    for row in rows:
        chosen = max(
            switches,
            key=lambda spec: (
                float(row["factorial"][spec["name"]]["ap50"]),
                -len(spec["modules"]),
            ),
        )
        oracle_choice_counts[chosen["name"]] = oracle_choice_counts.get(chosen["name"], 0) + 1
        oracle_rows.append({
            "product": row["product"],
            "ap50": float(row["factorial"][chosen["name"]]["ap50"]),
        })
    oracle_macro = _product_macro(oracle_rows, "ap50")
    best_delta = float(by_variant[best_switch["name"]]["product_macro_delta"])
    oracle_gap = float(oracle_macro - k1_macro - best_delta)
    full_name = "sw:" + "+".join(SHORT[module] for module in HEADS)
    if full_name not in by_variant:
        raise AssertionError(f"缺少剂量/选卡基线 {full_name}")
    dose = {}
    for module in HEADS:
        dose[module] = {
            "0.5": float(by_variant[f"dose:{SHORT[module]}@0.5"]["product_macro_delta"]),
            "1": float(by_variant[full_name]["product_macro_delta"]),
            "2": float(by_variant[f"dose:{SHORT[module]}@2"]["product_macro_delta"]),
        }
        ranking = sorted(dose[module].items(), key=lambda item: item[1], reverse=True)
        best_scale, best_value = ranking[0]
        base = dose[module]["1"]
        if best_scale == "0.5" and best_value >= base + EFFECT_MIN:
            action = "lower"
        elif best_scale == "2" and best_value >= base + EFFECT_MIN:
            action = "raise"
        else:
            action = "flat"
        dose[module]["best_scale"] = best_scale
        dose[module]["action"] = action
    card = {}
    full_delta = float(by_variant[full_name]["product_macro_delta"])
    for module in HEADS:
        top1 = float(by_variant[f"card:{SHORT[module]}@top1"]["product_macro_delta"])
        card[module] = {
            "full": full_delta,
            "top1": top1,
            "top1_minus_full": float(top1 - full_delta),
            "prefer_top1": bool(top1 >= full_delta + EFFECT_MIN),
        }
    all_top1 = float(by_variant["card:all@top1"]["product_macro_delta"])
    card["all"] = {
        "full": full_delta,
        "top1": all_top1,
        "top1_minus_full": float(all_top1 - full_delta),
        "prefer_top1": bool(all_top1 >= full_delta + EFFECT_MIN),
    }
    return {
        "episodes": len(rows),
        "k1_product_macro_ap50": k1_macro,
        "variants": by_variant,
        "best_switch": best_switch["name"],
        "best_switch_delta": best_delta,
        "oracle_switch_product_macro_ap50": oracle_macro,
        "oracle_gap": oracle_gap,
        "oracle_choice_counts": oracle_choice_counts,
        "dose": dose,
        "card": card,
        "policy_delta": float(by_variant["policy"]["product_macro_delta"]),
        "thresholds": {"oracle_gap_min": ORACLE_GAP_MIN, "effect_min": EFFECT_MIN},
        "conditional_worth_training": bool(oracle_gap >= ORACLE_GAP_MIN),
        "switch_ceiling_low": bool(best_delta <= EFFECT_MIN and oracle_gap < ORACLE_GAP_MIN),
    }


def execute_factorial_eval(
    *,
    result: dict,
    path,
    episodes: list[dict],
    detector,
    adapter,
    bank: dict,
    gamma,
    alpha,
    device,
    settings: dict,
    theta0_state: dict,
    writable_cache,
    extra_caches,
    evaluation: dict,
    holdout_seed: int,
    temperature: float,
    specs: list[dict],
) -> None:
    """每条 Episode：一次检索规划，K1 基线，再对每个变体做同一种子的一步适应并评 AP。"""
    from training.experience_bank import holdout_borrow_plan, retrieval_support_adapt, support_packed_grads, task_signature
    from training.meta_transfer import _score_adapted_episode, _write_report

    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    values, _hits = alpha.current()
    layouts = bank["layouts"]

    def _seed(episode_index: int) -> None:
        torch.manual_seed(int(holdout_seed) + int(episode_index))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(holdout_seed) + int(episode_index))

    def _restore(snapshot) -> None:
        detector.load_state_dict(snapshot, strict=True)
        detector.eval()

    def _adapt_score(episode_index: int, episode_row: dict, support_rows, named: dict, snapshot) -> dict:
        _seed(episode_index)
        detector.train()
        retrieval_support_adapt(detector, support_rows, device, settings, values, named)
        detector.eval()
        score = _score_adapted_episode(detector, episode_row, adapter, device, evaluation)
        _restore(snapshot)
        return score

    for index, episode in enumerate(episodes, start=1):
        episode_started = perf_counter()
        _seed(index)
        signature = task_signature(
            adapter, episode, bank, detector, device, settings, theta0_state,
            writable_cache=writable_cache, read_only=False, extra_caches=extra_caches,
        )
        support = signature["support_records"]
        keys = {name: signature["keys"][name] for name in ("Appearance", "Morphology", "Difference")}
        snapshot = {key: value.detach().cpu().clone() for key, value in detector.state_dict().items()}
        support_grads = support_packed_grads(detector, support, device, settings, layouts)
        _restore(snapshot)
        step_l2 = {
            module: float(values[module]) * float(torch.linalg.vector_norm(support_grads[module].reshape(-1)))
            for module in MODULES
        }
        plans = holdout_borrow_plan(
            bank, episode, keys, gamma, support, step_l2=step_l2, support_grads=support_grads,
        )
        null_score = _adapt_score(index, episode, support, {}, snapshot)
        cells = {}
        for spec in specs:
            named, applied = assemble_factorial_named(plans, layouts, spec, temperature=temperature)
            score = _adapt_score(index, episode, support, named, snapshot)
            ap75_delta = None
            if score.get("ap75") is not None and null_score.get("ap75") is not None:
                ap75_delta = float(score["ap75"]) - float(null_score["ap75"])
            cells[spec["name"]] = {
                "ap50": float(score["ap50"]),
                "ap75": score.get("ap75"),
                "normal_fp_per_image": score.get("normal_fp_per_image"),
                "ap50_delta": float(score["ap50"]) - float(null_score["ap50"]),
                "ap75_delta": ap75_delta,
                "applied_modules": applied,
            }
            print(
                f"  {spec['name']} ap50={score['ap50']:.4f} "
                f"d={cells[spec['name']]['ap50_delta']:+.4f} applied={applied}",
                flush=True,
            )
            del named
        best_name = max(cells, key=lambda name: cells[name]["ap50"] if name.startswith("sw:") else -1.0)
        result["episodes"][episode["episode_id"]] = {
            "episode_id": episode["episode_id"],
            "family_id": episode["family_id"],
            "product": null_score["product"],
            "null": null_score,
            "policy_injected": {plan["module"]: bool(plan.get("inject")) for plan in plans},
            "rho": {
                plan["module"]: float(plan["rho"].detach() if torch.is_tensor(plan.get("rho")) else plan.get("rho") or 0.0)
                for plan in plans
            },
            "factorial": cells,
        }
        print(
            f"析因 {index}/{len(episodes)} {episode['episode_id']} "
            f"k1={null_score['ap50']:.4f} best_switch={best_name} "
            f"d={cells[best_name]['ap50_delta']:+.4f} policy={cells['policy']['ap50_delta']:+.4f} "
            f"sec={perf_counter() - episode_started:.0f}",
            flush=True,
        )
        _write_report(path, result)
        del plans, support_grads, snapshot, cells

    result["summary"] = summarize_factorial(result["episodes"], specs)
    result["elapsed_seconds"] = perf_counter() - started
    if device.type == "cuda":
        result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    result["complete"] = True
    _write_report(path, result)
    summary = result["summary"]
    print(
        f"析因完成 split={result['provenance'].get('eval_split')} "
        f"k1={summary['k1_product_macro_ap50']:.4f} "
        f"best={summary['best_switch']} d={summary['best_switch_delta']:+.4f} "
        f"oracle_gap={summary['oracle_gap']:+.4f} "
        f"policy={summary['policy_delta']:+.4f} "
        f"conditional={summary['conditional_worth_training']} "
        f"ceiling_low={summary['switch_ceiling_low']}",
        flush=True,
    )
    for module, info in summary["dose"].items():
        print(
            f"剂量 {module} x0.5={info['0.5']:+.4f} x1={info['1']:+.4f} "
            f"x2={info['2']:+.4f} -> {info['action']}",
            flush=True,
        )
    for module, info in summary["card"].items():
        print(
            f"选卡 {module} top1-full={info['top1_minus_full']:+.4f} prefer_top1={info['prefer_top1']}",
            flush=True,
        )
