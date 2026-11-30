"""经验库向量打包、卡片存储、卡效用统计与持久化。"""

from __future__ import annotations

import gc
import json
from collections import OrderedDict
from math import ceil, tanh

import torch
import torch.nn.functional as F

from common.io import json_sha256, project_root, write_csv, write_json
from training.checkpoints import load_checkpoint, save_checkpoint
from training.retrieval_memory import MODULES, load_retrieval_config, trim_vector


def module_layout(named: dict[str, torch.Tensor]) -> list[dict]:
    offset = 0
    layout = []
    for name, value in named.items():
        numel = int(value.numel())
        layout.append({"name": name, "shape": list(value.shape), "offset": offset, "numel": numel})
        offset += numel
    return layout


def pack_named(named: dict[str, torch.Tensor], layout: list[dict]) -> torch.Tensor:
    parts = []
    for item in layout:
        value = named[item["name"]].detach().reshape(-1).float().cpu()
        if int(value.numel()) != int(item["numel"]):
            raise AssertionError(f"参数长度和布局不一致：{item['name']}")
        parts.append(value)
    if not parts:
        raise ValueError("模块没有参数")
    return torch.cat(parts)


def unpack_named(flat: torch.Tensor, layout: list[dict]) -> dict[str, torch.Tensor]:
    named = {}
    for item in layout:
        start = int(item["offset"])
        stop = start + int(item["numel"])
        named[item["name"]] = flat[start:stop].reshape(item["shape"])
    return named


def trim_packed(vector: torch.Tensor, layout: list[dict], keep_ratio: float) -> torch.Tensor:
    """按 layout 分段做幅度裁剪，避免 unpack/pack 再分配一整份命名字典。"""
    ratio = float(keep_ratio)
    if ratio >= 1.0 - 1e-12:
        return vector
    parts = []
    for item in layout:
        start = int(item["offset"])
        stop = start + int(item["numel"])
        chunk = vector[start:stop].reshape(item["shape"])
        parts.append(trim_vector(chunk, ratio).reshape(-1))
    return torch.cat(parts)


def flat_sketch_indices(layout: list[dict], indices: list[dict]) -> torch.Tensor:
    """把分层草图坐标折成 packed 向量上的一维下标。"""
    by_name = {item["name"]: item for item in layout}
    pieces = []
    for item in indices:
        entry = by_name[item["name"]]
        pieces.append(int(entry["offset"]) + item["index"].long())
    if not pieces:
        raise ValueError("草图坐标为空")
    return torch.cat(pieces)


def layered_sketch_indices(layout: list[dict], dim: int, seed: int) -> list[dict]:
    """按参数张量的元素数分配草图坐标，固定随机种子。"""
    total = sum(int(item["numel"]) for item in layout)
    if total < 1 or dim < 1:
        raise ValueError("草图维度和参数量必须为正")
    width = min(int(dim), total)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if width == total:
        return [
            {"name": item["name"], "index": torch.arange(int(item["numel"]))}
            for item in layout if int(item["numel"])
        ]
    raw = [width * int(item["numel"]) / total for item in layout]
    counts = [int(value) for value in raw]
    leftover = width - sum(counts)
    order = sorted(range(len(layout)), key=lambda index: (raw[index] - counts[index], int(layout[index]["numel"])), reverse=True)
    for index in order:
        if leftover <= 0:
            break
        room = int(layout[index]["numel"]) - counts[index]
        if room <= 0:
            continue
        take = min(room, leftover)
        counts[index] += take
        leftover -= take
    if sum(counts) != width:
        raise AssertionError("草图坐标没有分配满")
    selected = []
    for item, count in zip(layout, counts):
        if count <= 0:
            continue
        draw = torch.randperm(int(item["numel"]), generator=generator)[:count]
        selected.append({"name": item["name"], "index": draw.sort().values})
    return selected


def sketch_values(named: dict[str, torch.Tensor], indices: list[dict], keep_ratio: float) -> torch.Tensor:
    pieces = []
    for item in indices:
        values = named[item["name"]].detach().reshape(-1).float().cpu()
        local = item["index"]
        if keep_ratio < 1:
            keep = max(1, ceil(keep_ratio * int(values.numel())))
            if keep < int(values.numel()):
                chosen = torch.topk(values.abs(), keep, largest=True, sorted=False).indices
                # 只对草图下标做成员判定，避免为 Feature 级千万维分配整表 bool mask。
                ordered = chosen.sort().values
                positions = torch.searchsorted(ordered, local.long()).clamp(max=max(int(ordered.numel()) - 1, 0))
                matched = ordered[positions] == local.long() if int(ordered.numel()) else torch.zeros_like(local, dtype=torch.bool)
                picked = values[local]
                pieces.append(torch.where(matched, picked, torch.zeros_like(picked)))
                continue
        pieces.append(values[local])
    if not pieces:
        raise ValueError("草图坐标为空")
    return torch.cat(pieces)


def sketch_packed(vector: torch.Tensor, layout: list[dict], indices: list[dict], keep_ratio: float) -> torch.Tensor:
    """在 packed 向量上按与 sketch_values 相同的分段保留规则取草图。"""
    ratio = float(keep_ratio)
    if ratio >= 1.0 - 1e-12:
        return vector.detach().float().cpu().reshape(-1)[flat_sketch_indices(layout, indices)]
    trimmed = trim_packed(vector.detach().float().cpu().reshape(-1), layout, ratio)
    return trimmed[flat_sketch_indices(layout, indices)]


def _storage_bytes(payload: dict) -> int:
    if payload["format"] == "zeros":
        return 0
    if payload["format"] == "dense_fp16":
        return int(payload["values"].numel()) * 2
    if payload["format"] == "sparse_fp16":
        return int(payload["index"].numel()) * 6
    if payload["format"] == "dense_fp32":
        return int(payload["values"].numel()) * 4
    raise ValueError(f"未知卡片格式：{payload['format']}")


def decode_vector(payload: dict) -> torch.Tensor:
    kind = payload["format"]
    if kind == "zeros":
        return torch.zeros(int(payload["numel"]))
    if kind == "dense_fp16":
        return payload["values"].float().reshape(-1)
    if kind == "dense_fp32":
        return payload["values"].float().reshape(-1)
    if kind == "sparse_fp16":
        restored = torch.zeros(int(payload["numel"]))
        index = payload["index"].long()
        if int(index.numel()):
            restored[index] = payload["values"].float()
        return restored
    raise ValueError(f"未知卡片格式：{kind}")


def _restores(original: torch.Tensor, restored: torch.Tensor) -> tuple[bool, float, float]:
    if int(original.numel()) != int(restored.numel()):
        return False, 0.0, float("inf")
    if float(torch.linalg.vector_norm(original)) < 1e-12:
        exact = bool(torch.equal(original, restored))
        return exact, 1.0 if exact else 0.0, 0.0 if exact else float("inf")
    cosine = float(F.cosine_similarity(original, restored, dim=0, eps=1e-12))
    relative = float(torch.linalg.vector_norm(original - restored) / torch.linalg.vector_norm(original))
    return cosine >= 0.999 and relative <= 1e-2, cosine, relative


def choose_vector_storage(vector: torch.Tensor) -> dict:
    """在能恢复方向的格式里选择更小的一个。密文 FP16 恢复失败或截零过多时保留 FP32。"""
    flat = vector.detach().float().cpu().reshape(-1).contiguous()
    if float(torch.linalg.vector_norm(flat)) < 1e-12:
        return {"format": "zeros", "numel": int(flat.numel()), "bytes": 0, "cosine": 1.0, "relative_error": 0.0}
    half = flat.half()
    zero_fraction = float((half == 0).sum().item()) / float(flat.numel())
    limit = float(load_retrieval_config()["fp16_zero_fraction_limit"])
    candidates = []
    if zero_fraction <= limit:
        candidates.append({"format": "dense_fp16", "values": half})
    # Feature 级千万维上构造 sparse index 会再吃掉数百 MB，只对中小向量尝试。
    if int(flat.numel()) <= 1_000_000:
        nonzero_count = int(torch.count_nonzero(flat))
        if nonzero_count * 6 < int(flat.numel()) * 2:
            nonzero = torch.nonzero(flat, as_tuple=False).reshape(-1)
            candidates.append({
                "format": "sparse_fp16", "numel": int(flat.numel()),
                "index": nonzero.to(torch.int32), "values": flat[nonzero].half(),
            })
    accepted = []
    for payload in candidates:
        ok, cosine, relative = _restores(flat, decode_vector(payload))
        if not ok:
            continue
        payload = {**payload, "bytes": _storage_bytes(payload), "cosine": cosine, "relative_error": relative}
        accepted.append(payload)
    if not accepted:
        payload = {"format": "dense_fp32", "values": flat}
        ok, cosine, relative = _restores(flat, decode_vector(payload))
        if not ok:
            raise AssertionError("FP32 卡片不能恢复")
        payload.update({"bytes": _storage_bytes(payload), "cosine": cosine, "relative_error": relative})
        return payload
    accepted.sort(key=lambda item: (item["bytes"], item["format"]))
    return accepted[0]


def clip_packed(vector: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    from training.retrieval_memory import clip_large_delta

    clipped, _scale = clip_large_delta(vector, anchor)
    return clipped


def _persist_card_file(cards_dir, module: str, cluster: int, group: int, card: dict) -> dict:
    """编码并落盘一张卡片，返回索引行。调用方随后可释放 unit。"""
    from pathlib import Path

    cards_dir = Path(cards_dir)
    cards_dir.mkdir(parents=True, exist_ok=True)
    encoded = choose_vector_storage(card["unit"] if card["valid"] else torch.zeros_like(card["unit"]))
    name = f"{module}_c{int(cluster)}_g{int(group)}.pt"
    save_checkpoint(
        cards_dir / name,
        {"encoded": {k: v for k, v in encoded.items() if k not in {"bytes", "cosine", "relative_error"}}},
    )
    return {
        "module": module, "cluster": int(cluster), "group": int(group), "layer": module,
        "file": f"cards/{name}",
        "format": encoded["format"], "bytes": int(encoded["bytes"]), "cosine": float(encoded["cosine"]),
        "relative_error": float(encoded["relative_error"]), "valid": bool(card["valid"]),
        "low_sample": bool(card["low_sample"]), "coherence": float(card["coherence"]),
        "member_count": int(card["member_count"]), "families": list(card["families"]),
        "task_ids": list(card["task_ids"]),
        "utility": dict(card.get("utility") or _empty_utility()),
        "compatibility": dict(card.get("compatibility") or {}),
        "theta_version": str(card.get("theta_version") or card.get("theta_hash") or ""),
        "theta_hash": str(card.get("theta_hash") or card.get("theta_version") or ""),
        "use_count": int((card.get("utility") or {}).get("count") or 0),
        "neg_rate": float((card.get("utility") or {}).get("neg_rate") or 0.0),
    }


def _empty_utility() -> dict:
    return {
        "mean": 0.0, "variance": 0.0, "count": 0, "neg_rate": 0.0, "ema": 0.0,
    }


def _accumulate_utility(stats: dict, signal: float) -> dict:
    """单卡片效用的在线均值/方差/负迁移率；不写入 AP。"""
    count = int(stats.get("count") or 0) + 1
    prev = float(stats.get("ema") or 0.0)
    ema = signal if count == 1 else 0.9 * prev + 0.1 * signal
    mean = float(stats.get("mean") or 0.0)
    delta = signal - mean
    mean = mean + delta / count
    variance = float(stats.get("variance") or 0.0) + delta * (signal - mean)
    neg = float(stats.get("neg_rate") or 0.0)
    neg = ((neg * (count - 1)) + float(signal < 0.0)) / count
    stats.update({"mean": mean, "variance": variance, "count": count, "neg_rate": neg, "ema": ema})
    return stats


def _candidate_utility_stats(bank: dict, module: str, candidate: dict) -> dict:
    """把一个检索候选下各组卡片的历史效用聚成平滑输入；无身份字段。"""
    from training.transfer_policy import smooth_utility_features

    controller_prior = float(load_retrieval_config().get("utility_prior_count", 8.0))
    groups = list(candidate.get("groups") or [])
    cluster_id = int(candidate.get("cluster_id", -1))
    means, counts, negs, variances = [], [], [], []
    for group in groups:
        card = _lookup_card(bank, module, cluster_id, int(group))
        if card is None:
            continue
        stats = card.get("utility") or _empty_utility()
        means.append(float(stats.get("ema") if stats.get("ema") is not None else stats.get("mean") or 0.0))
        counts.append(float(stats.get("count") or 0.0))
        negs.append(float(stats.get("neg_rate") or 0.0))
        variances.append(float(stats.get("variance") or 0.0))
    if not counts:
        return {
            "stats": _empty_utility(),
            "features": smooth_utility_features(None, prior_count=controller_prior),
        }
    total = sum(counts)
    weight = [count / total if total > 0 else 1.0 / len(counts) for count in counts]
    merged = {
        "mean": sum(value * w for value, w in zip(means, weight)),
        "ema": sum(value * w for value, w in zip(means, weight)),
        "variance": sum(value * w for value, w in zip(variances, weight)),
        "count": int(round(sum(counts))),
        "neg_rate": sum(value * w for value, w in zip(negs, weight)),
    }
    return {
        "stats": merged,
        "features": smooth_utility_features(merged, prior_count=controller_prior),
    }


def update_module_contributions(bank: dict, module_utilities: dict[str, float], plans: list[dict]) -> None:
    """记录模块条件贡献与共现；不得把 U_m 广播成单卡独立效用。"""
    contribution_log = bank.setdefault("module_contribution_log", [])
    injected = [plan["module"] for plan in plans if plan.get("inject")]
    contribution_log.append({
        "modules": list(injected),
        "utilities": {module: float(value) for module, value in module_utilities.items()},
        "kind": "module_loo",
    })
    if len(contribution_log) > 256:
        del contribution_log[:-256]
    combo_log = bank.setdefault("combo_utility_log", [])
    if injected:
        combo_log.append({
            "modules": list(injected),
            "utilities": {module: float(module_utilities.get(module, 0.0)) for module in injected},
            "kind": "module_combo_loo",
        })
        if len(combo_log) > 256:
            del combo_log[:-256]
    index = bank.get("card_index") or {}
    for plan in plans:
        if not plan.get("inject"):
            continue
        module = plan["module"]
        if module not in module_utilities:
            continue
        partners = [name for name in injected if name != module]
        metas = list(plan.get("candidate_meta") or [])
        for meta in metas[:1]:
            for card_id in (meta.get("card_ids") or [])[:1]:
                parts = str(card_id).split("/")
                if len(parts) != 3:
                    continue
                key = _card_key(module, int(parts[1][1:]), int(parts[2][1:]))
                row = index.get(key)
                if row is None:
                    continue
                compat = row.setdefault("compatibility", {})
                for partner in partners:
                    bucket = compat.setdefault(partner, {"count": 0, "ema": 0.0})
                    bucket["count"] = int(bucket.get("count") or 0) + 1
                    u_m = float(module_utilities[module])
                    prev = float(bucket.get("ema") or 0.0)
                    bucket["ema"] = u_m if bucket["count"] == 1 else 0.9 * prev + 0.1 * u_m


CARD_CREDIT_MIN_WEIGHT = 0.6


def _card_utility_rows(bank: dict, module: str, meta: dict) -> list[dict]:
    """候选 (cluster, groups) 对应的卡片 utility 字典（就地更新即同步缓存与索引）。"""
    rows = []
    cluster_id = int(meta.get("cluster_id", -1))
    memory = bank.get("cards_memory") or {}
    index = bank.get("card_index") or {}
    for group in meta.get("groups") or []:
        key = (module, cluster_id, int(group))
        holder = memory.get(key)
        if holder is None:
            holder = index.get(_card_key(module, cluster_id, int(group)))
        if holder is None:
            continue
        stats = holder.get("utility")
        if not isinstance(stats, dict):
            stats = _empty_utility()
            holder["utility"] = stats
        rows.append(stats)
        cache = bank.get("_cache")
        cached = None if cache is None else cache.get(_card_key(module, cluster_id, int(group)))
        if cached is not None and cached.get("utility") is not stats:
            cached["utility"] = stats
    return rows


def _scaled_card_signal(bank: dict, module: str, utility: float) -> float:
    """效用量级随模块差两个数量级：按模块 |U| 的 EMA 归一并 tanh 截断到 (−1,1)。"""
    scales = bank.setdefault("_card_utility_scale", {})
    magnitude = abs(float(utility))
    prev = scales.get(module)
    scale = magnitude if prev is None else 0.95 * float(prev) + 0.05 * magnitude
    scales[module] = scale
    return tanh(float(utility) / max(scale, 1e-8))


def credit_card_utilities(
    bank: dict,
    plans: list[dict],
    gate_utilities: dict[str, float] | None,
    card_probe: dict | None,
) -> int:
    """把同任务反事实效用记到被测卡片上，供后续检索的 utility 特征读取。

    卡探针是单卡相对「无该模块」的效用，直接记；模块 LOO/Add-One 只在混合权重集中到
    单个候选（≥ CARD_CREDIT_MIN_WEIGHT）时记给该候选，避免把多卡混合的 U_m 摊给每张卡。
    """
    by_module = {plan["module"]: plan for plan in plans}
    credited = 0

    def _credit(module: str, index: int, utility: float) -> None:
        nonlocal credited
        plan = by_module.get(module)
        metas = list((plan or {}).get("candidate_meta") or [])
        if not 0 <= int(index) < len(metas):
            return
        signal = _scaled_card_signal(bank, module, utility)
        for stats in _card_utility_rows(bank, module, metas[int(index)]):
            _accumulate_utility(stats, signal)
            credited += 1

    if card_probe and card_probe.get("module") in by_module:
        module = card_probe["module"]
        if card_probe.get("pairwise"):
            _credit(module, int(card_probe["index_a"]), float(card_probe["utility_a"]))
            _credit(module, int(card_probe["index_b"]), float(card_probe["utility_b"]))
        elif card_probe.get("index") is not None:
            _credit(module, int(card_probe["index"]), float(card_probe["utility"]))
    for module, value in (gate_utilities or {}).items():
        plan = by_module.get(module)
        if plan is None:
            continue
        weights = list(plan.get("card_weight_list") or [])
        if not weights:
            continue
        top = max(range(len(weights)), key=lambda offset: weights[offset])
        if float(weights[top]) >= CARD_CREDIT_MIN_WEIGHT:
            _credit(module, top, float(value))
    return credited


def card_utility_snapshot(bank: dict) -> dict[str, dict]:
    """按卡键导出 utility，供每轮重建经验库后继承（簇冻结，键稳定）。"""
    out = {}
    for key, row in (bank.get("card_index") or {}).items():
        stats = row.get("utility")
        if isinstance(stats, dict) and int(stats.get("count") or 0) > 0:
            out[key] = dict(stats)
    for (module, cluster, group), card in (bank.get("cards_memory") or {}).items():
        stats = card.get("utility")
        if isinstance(stats, dict) and int(stats.get("count") or 0) > 0:
            out[_card_key(module, cluster, group)] = dict(stats)
    return out


def restore_card_utilities(bank: dict, snapshot: dict[str, dict]) -> int:
    restored = 0
    for key, row in (bank.get("card_index") or {}).items():
        stats = snapshot.get(key)
        if stats is not None:
            row["utility"] = dict(stats)
            restored += 1
    for (module, cluster, group), card in (bank.get("cards_memory") or {}).items():
        stats = snapshot.get(_card_key(module, cluster, group))
        if stats is not None:
            card["utility"] = dict(stats)
            restored += 1
    bank.pop("_cache", None)
    return restored


def persist_card_utilities(bank: dict) -> int:
    """把内存里的卡效用写回该库 module_memory.pt 的 cards 行；留出与下一轮检索读同一份。"""
    from pathlib import Path

    directory = bank.get("directory")
    if not directory:
        return 0
    path = Path(directory) / "module_memory.pt"
    if not path.is_file():
        return 0
    snapshot = card_utility_snapshot(bank)
    index = load_checkpoint(path)
    written = 0
    for row in index.get("cards") or []:
        stats = snapshot.get(_card_key(row["module"], row["cluster"], row["group"]))
        if stats is None:
            continue
        row["utility"] = dict(stats)
        row["use_count"] = int(stats.get("count") or 0)
        row["neg_rate"] = float(stats.get("neg_rate") or 0.0)
        written += 1
    save_checkpoint(path, index)
    return written


def _card_key(module: str, cluster: int, group: int) -> str:
    return f"{module}/{int(cluster)}/{int(group)}"


def _lookup_card(bank: dict, module: str, cluster: int, group: int) -> dict | None:
    memory = bank.get("cards_memory") or {}
    key = (module, int(cluster), int(group))
    if key in memory:
        return memory[key]
    index = bank.get("card_index") or {}
    meta = index.get(_card_key(module, cluster, group))
    if meta is None:
        return None
    cache = bank.setdefault("_cache", OrderedDict())
    cache_key = _card_key(module, cluster, group)
    if cache_key in cache:
        cache.move_to_end(cache_key)
        return cache[cache_key]
    payload = load_checkpoint(Path_of(bank) / meta["file"])
    card = {**meta, "unit": decode_vector(payload["encoded"]), "valid": bool(meta["valid"])}
    cache[cache_key] = card
    while len(cache) > 8:
        cache.popitem(last=False)
    return card


def Path_of(bank: dict):
    from pathlib import Path

    return Path(bank["directory"])


def save_experience_bank(directory, bank: dict, card_rows: list[dict] | None = None) -> dict:
    """写索引、清单和卡片分片。完整卡片不进入 GPU。"""
    from pathlib import Path

    directory = Path(directory)
    cards_dir = directory / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    if card_rows is None:
        card_rows = []
        for key in sorted(bank.get("cards_memory") or {}, key=lambda item: (item[0], item[1], item[2])):
            module, cluster, group = key
            card = bank["cards_memory"][key]
            row = _persist_card_file(cards_dir, module, cluster, group, card)
            card_rows.append(row)
            card["unit"] = torch.empty(0)
            card["card"] = torch.empty(0)
            gc.collect()
    else:
        card_rows = list(card_rows)
    manifest = bank["manifest"]
    manifest_hash = json_sha256(manifest)
    write_json(directory / "experience_manifest.json", manifest)
    write_csv(
        directory / "near_duplicate_candidates.csv",
        ["family_a", "family_b", "cosine", "same_experience_group", "merged"],
        bank.get("near_duplicates") or [],
    )
    index = {
        "kind": "experience_bank",
        "theta0_sha256": bank["theta0_sha256"],
        "theta_sha256": bank["theta_sha256"],
        "preprocess_sha256": bank["preprocess_sha256"],
        "split_sha256": bank["split_sha256"],
        "manifest_sha256": manifest_hash,
        "experience_groups": int(bank["experience_groups"]),
        "clusters_requested": int(bank["clusters_requested"]),
        "top_mass_threshold": float(bank["top_mass_threshold"]),
        "max_top_k": int(bank["max_top_k"]),
        "temperature": float(bank["temperature"]),
        "groups": dict(bank["groups"]),
        "layouts": bank["layouts"],
        "pca": bank["pca"],
        "centers": bank["centers"],
        "center_valid": bank["center_valid"],
        "anchors": {name: float(value) for name, value in bank["anchors"].items()},
        "keep_ratio": {name: float(value) for name, value in bank["keep_ratio"].items()},
        "next_keep_ratio": bank["next_keep_ratio"],
        "trim_calibration": bank["trim_calibration"],
        "cards": card_rows,
        "signatures": bank["signatures"],
        "assignments": bank["assignments"],
    }
    save_checkpoint(directory / "module_memory.pt", index)
    bank["card_index"] = {_card_key(row["module"], row["cluster"], row["group"]): row for row in card_rows}
    bank["directory"] = str(directory)
    bank["manifest_sha256"] = manifest_hash
    return index


def latest_experience_bank(fold_id: int, root=None):
    """当前折里最新一份检索式经验库。不需要在命令里再指定目录。"""
    from pathlib import Path

    if root is None:
        root = project_root() / load_retrieval_config()["output_dir"]
    fold = Path(root) / f"fold_{int(fold_id)}"
    if not fold.is_dir():
        raise FileNotFoundError(f"当前折还没有经验库：{fold}")
    found = []
    for path in fold.iterdir():
        index = path / "module_memory.pt"
        if not path.is_dir() or not index.is_file():
            continue
        payload = load_checkpoint(index)
        if payload.get("kind") == "experience_bank":
            found.append((index.stat().st_mtime, path.name, path))
    if not found:
        raise FileNotFoundError(f"当前折还没有检索式经验库：{fold}")
    found.sort()
    return found[-1][2]


def load_experience_bank(directory, theta_sha256: str | None = None) -> dict:
    """只加载索引、签名和聚类。卡片在检索时按需读取。"""
    from pathlib import Path

    directory = Path(directory)
    index = load_checkpoint(directory / "module_memory.pt")
    if index.get("kind") != "experience_bank":
        raise ValueError(f"不是检索式经验库：{directory}")
    layout_modules = set((index.get("layouts") or {}).keys())
    if layout_modules != set(MODULES):
        raise ValueError(
            f"经验库模块布局是 {sorted(layout_modules)}，当前协议需要 {list(MODULES)}；"
            "请用五功能组协议重建经验库"
        )
    if theta_sha256 is not None and index["theta_sha256"] != theta_sha256:
        raise ValueError("经验库的参数版本和当前 θ 不一致")
    manifest = json.loads((directory / "experience_manifest.json").read_text(encoding="utf-8"))
    if json_sha256(manifest) != index["manifest_sha256"]:
        raise ValueError("经验库清单和索引哈希不一致")
    bank = {
        "directory": str(directory),
        "theta0_sha256": index["theta0_sha256"],
        "theta_sha256": index["theta_sha256"],
        "preprocess_sha256": index["preprocess_sha256"],
        "split_sha256": index["split_sha256"],
        "manifest_sha256": index["manifest_sha256"],
        "experience_groups": int(index["experience_groups"]),
        "clusters_requested": int(index["clusters_requested"]),
        "top_mass_threshold": float(index["top_mass_threshold"]),
        "max_top_k": int(index["max_top_k"]),
        "temperature": float(index["temperature"]),
        "groups": {str(key): int(value) for key, value in index["groups"].items()},
        "layouts": index["layouts"],
        "pca": index["pca"],
        "centers": index["centers"],
        "center_valid": index["center_valid"],
        "anchors": {str(key): float(value) for key, value in index["anchors"].items()},
        "keep_ratio": {str(key): float(value) for key, value in index["keep_ratio"].items()},
        "next_keep_ratio": index["next_keep_ratio"],
        "trim_calibration": index["trim_calibration"],
        "signatures": index["signatures"],
        "assignments": index["assignments"],
        "card_index": {_card_key(row["module"], row["cluster"], row["group"]): row for row in index["cards"]},
        "manifest": manifest,
    }
    return bank


