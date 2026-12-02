"""检索式经验库：建库、落盘、检索，以及 FOMAML 单条任务的借用。

投影、聚类、TIES、Top-K 和 γ 都调用已经测过的 retrieval_memory。
θ₀ 训练循环在传入经验库目录时调用这里的单步和按轮刷新，不另写一套检索。
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
from collections import OrderedDict
from math import ceil, log, tanh
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from common.io import (
    file_sha256, json_sha256, load_config, load_verified_episode_groups, load_verified_group_split,
    load_verified_research_splits, named_config_path, project_root, write_csv, write_json,
)
from training.checkpoints import _atomic_output, load_checkpoint, save_checkpoint
from training.fomaml_roi import MODULE_PREFIXES, validate_detection_loss_settings
from training.retrieval_memory import (
    KEY_FOR_MODULE, MODULES, _coherence, adaptive_topk, appearance_key, box_weighted_mean,
    difference_key, family_task_weights, fit_fixed_pca, load_retrieval_config, merge_cluster_members,
    merge_groups, mix_cards, morphology_key, project_l2, spherical_kmeans, trim_vector,
)


_KEY_NAMES = ("Appearance", "Morphology", "Difference")


def detection_settings() -> dict:
    """建库用的检测损失和内层步长。数值来自现有配置，不在这里另设一套。"""
    baseline = load_config(named_config_path("baseline.yaml"))
    fomaml = load_config(named_config_path("fomaml.yaml"))
    training = fomaml["training"]
    loss = {**training["loss"], "weights": dict(training["loss"]["weights"])}
    loss.setdefault("defect_score", "margin")
    validate_detection_loss_settings(loss)
    inner_lr = float(training["inner_lr"])
    if inner_lr <= 0:
        raise ValueError("内层学习率必须为正")
    return {
        "loss": loss,
        "where_loss_weight": float(training["where_loss_weight"]),
        "ignore_iou": float(baseline["evaluation"]["ignore_iou"]),
        "gradient_checkpointing": bool(training["gradient_checkpointing"]),
        "views_per_group": int(training["views_per_group"]),
        "inner_lr": inner_lr,
    }


def assign_experience_groups(family_ids: list[str], groups: int, same_object: list[list[str]]) -> dict[str, int]:
    """把源族分进 G 个经验组。已知同物体跨数据集的族放在同一组，其余按族编号轮转。"""
    if groups < 1:
        raise ValueError("经验组数必须为正")
    present = set(family_ids)
    if len(present) != len(family_ids):
        raise ValueError("产品族编号重复")
    used = set()
    atoms = []
    for bundle in same_object:
        members = sorted({family for family in bundle if family in present})
        if not members:
            continue
        if set(members) & used:
            raise ValueError(f"同一个产品族出现在多组同物体名单里：{members}")
        atoms.append(members)
        used.update(members)
    atoms.extend([family] for family in sorted(present - used))
    atoms.sort(key=lambda members: members[0])
    loads = [0 for _ in range(groups)]
    assignment = {}
    for members in atoms:
        index = min(range(groups), key=lambda item: (loads[item], item))
        for family in members:
            assignment[family] = index
        loads[index] += len(members)
    if set(assignment) != present:
        raise AssertionError("经验组没有覆盖全部源族")
    return assignment


def select_bank_tasks(episodes: list[dict], family_ids: list[str], tasks_per_family: int) -> tuple[list[dict], list[dict]]:
    """每个源族按 Episode 编号取不同的 Support 组组合。不够 M 条时保留实际条数。"""
    if tasks_per_family < 1:
        raise ValueError("每族任务数必须为正")
    by_family: dict[str, list[dict]] = {}
    for episode in episodes:
        by_family.setdefault(episode["family_id"], []).append(episode)
    selected, report = [], []
    for family in family_ids:
        pool = sorted(by_family.get(family, []), key=lambda item: item["episode_id"])
        chosen, seen = [], set()
        for episode in pool:
            signature = tuple(sorted(unit["physical_group_id"] for unit in episode["support"]))
            if signature in seen:
                continue
            seen.add(signature)
            chosen.append(episode)
            if len(chosen) == tasks_per_family:
                break
        report.append({
            "family_id": family, "available": len(pool), "requested": tasks_per_family, "selected": len(chosen),
        })
        selected.extend(chosen)
    return selected, report


def limit_role_views(records: list[dict], limit: int) -> list[dict]:
    """每个物理组只留 limit 个视角。缺陷组优先留有框的视角，组本身不被拆成多个样本。"""
    if limit < 1:
        raise ValueError("每组视角数必须为正")
    buckets: dict[tuple, list[dict]] = {}
    order = []
    for row in records:
        key = (row["split_role"], row["physical_group_id"])
        if key not in buckets:
            order.append(key)
            buckets[key] = []
        buckets[key].append(row)
    selected = []
    for key in order:
        rows = buckets[key]
        if key[0] == "SUPPORT":
            rows = sorted(rows, key=lambda row: (0 if row.get("annotations") else 1, str(row["image_id"])))
        else:
            rows = sorted(rows, key=lambda row: str(row["image_id"]))
        selected.extend(rows[:limit])
    return selected


def views_geometry(per_image_boxes: list[torch.Tensor], image_sizes: list[tuple[int, int]]) -> torch.Tensor:
    """与 geometry_descriptor 同一套六维统计。每张图用自己的面积，因此可以混合不同分辨率。"""
    if not per_image_boxes or len(per_image_boxes) != len(image_sizes):
        raise ValueError("几何统计需要每张图的框和高宽")
    areas, aspects, relative, counts = [], [], [], []
    for boxes, hw in zip(per_image_boxes, image_sizes):
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("框必须是 [n, 4]")
        if int(hw[0]) < 1 or int(hw[1]) < 1:
            raise ValueError("图像高宽必须为正")
        count = int(boxes.shape[0])
        counts.append(log(count) if count else 0.0)
        if count == 0:
            continue
        widths = (boxes[:, 2] - boxes[:, 0]).clamp_min(1e-12)
        heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-12)
        area = widths * heights
        areas.append(area.log())
        aspects.append((widths / heights).log())
        relative.append((area / float(hw[0] * hw[1])).log())
    if not areas:
        return torch.zeros(6)
    area_values = torch.cat(areas)
    aspect_values = torch.cat(aspects)
    relative_values = torch.cat(relative)
    count_values = torch.tensor(counts, dtype=area_values.dtype)
    return torch.stack([
        area_values.mean(), area_values.std(unbiased=False),
        aspect_values.mean(), aspect_values.std(unbiased=False),
        relative_values.mean(), count_values.mean(),
    ])


def group_prototypes(views: list[dict]) -> list[dict]:
    """先按物理组聚合视角，再交给任务签名。"""
    grouped: dict[str, list[dict]] = {}
    order = []
    for view in views:
        group_id = view["physical_group_id"]
        if group_id not in grouped:
            order.append(group_id)
            grouped[group_id] = []
        grouped[group_id].append(view)
    prototypes = []
    for group_id in order:
        members = grouped[group_id]
        features = [member["f_def"] for member in members if member["f_def"] is not None and member["f_def"].numel()]
        if features:
            stacked = torch.cat(features, dim=0)
            defect = box_weighted_mean(stacked, torch.ones(stacked.shape[0]))
            count = int(stacked.shape[0])
        else:
            defect = None
            count = 0
        prototypes.append({
            "physical_group_id": group_id,
            "f_img": torch.stack([member["f_img"] for member in members]).mean(dim=0),
            "f_def": defect,
            "box_count": count,
            "boxes": [member["boxes"] for member in members],
            "hw": [member["hw"] for member in members],
        })
    return prototypes


def task_keys_from_groups(support_groups: list[dict], reference_groups: list[dict]) -> dict[str, torch.Tensor]:
    """Support 提供缺陷原型和几何，R 提供正常外观。Query 不进入这个函数。"""
    if not reference_groups or not support_groups:
        raise ValueError("任务签名需要 Support 和正常参照")
    proto_norm = appearance_key(torch.stack([group["f_img"] for group in reference_groups]))
    usable = [group for group in support_groups if group["f_def"] is not None and group["box_count"] > 0]
    if not usable:
        raise ValueError("Support 没有缺陷框特征")
    proto_def = box_weighted_mean(
        torch.stack([group["f_def"] for group in usable]),
        torch.tensor([group["box_count"] for group in usable], dtype=torch.float32),
    )
    boxes, sizes = [], []
    for group in support_groups:
        boxes.extend(group["boxes"])
        sizes.extend(group["hw"])
    geometry = views_geometry(boxes, sizes)
    appearance = proto_norm
    morphology = morphology_key(proto_def, geometry)
    difference = difference_key(proto_def, proto_norm)
    if appearance.numel() != proto_def.numel() or difference.numel() != proto_def.numel():
        raise AssertionError("外观、差异和缺陷原型维度不一致")
    if morphology.numel() != proto_def.numel() + 6:
        raise AssertionError("形态签名维度不正确")
    return {
        "Appearance": appearance, "Morphology": morphology, "Difference": difference,
        "proto_def": proto_def, "proto_norm": proto_norm, "geometry": geometry,
    }


def query_exposure(index_rows: list[dict], episodes: list[dict]) -> dict:
    """检查监督 θ₀ 的训练索引有没有覆盖这些源族的 Query 物理组。"""
    indexed = {(row["family_id"], row["physical_group_id"]) for row in index_rows}
    query = set()
    for episode in episodes:
        for role in ("query_defect", "query_normal"):
            for unit in episode[role]:
                query.add((episode["family_id"], unit["physical_group_id"]))
    if not query:
        status = "unknown"
    else:
        status = "true" if query & indexed else "false"
    return {
        "query_seen_by_theta0": status,
        "query_groups": len(query),
        "overlap_groups": len(query & indexed),
    }


def assert_sources_allowed(family_ids: list[str], scope: dict) -> None:
    forbidden = set(scope["oof_target_family_ids"]) | set(scope["meta_val_family_ids"]) | set(scope["outer_test_family_ids"])
    leaked = sorted(set(family_ids) & forbidden)
    if leaked:
        raise AssertionError(f"经验库混入了留出、验证或外层测试族：{leaked}")
    allowed = set(scope["theta0_train_family_ids"])
    if not set(family_ids) <= allowed:
        raise AssertionError("经验库源族超出了当前折允许的 Meta-Train 源族")


from training.bank_storage import (
    CARD_CREDIT_MIN_WEIGHT, Path_of, _accumulate_utility, _candidate_utility_stats, _card_key,
    _card_utility_rows, _empty_utility, _lookup_card, _persist_card_file, _restores,
    _scaled_card_signal, _storage_bytes, card_utility_snapshot, choose_vector_storage, clip_packed,
    credit_card_utilities, decode_vector, flat_sketch_indices, latest_experience_bank,
    layered_sketch_indices, load_experience_bank, module_layout, pack_named, persist_card_utilities,
    restore_card_utilities, save_experience_bank, sketch_packed, sketch_values, trim_packed,
    unpack_named, update_module_contributions,
)

def assemble_group_cards(
    tasks: list[dict],
    load_packed,
    layouts: dict,
    anchors: dict,
    keep_ratio: dict,
    min_members: int,
    on_card=None,
) -> dict:
    """按簇和经验组调用已有 TIES。跨组不在这里合并。每次只把一个 bin、一个模块读进内存。"""
    cards = {}
    for module in MODULES:
        key_name = KEY_FOR_MODULE[module]
        bins: dict[tuple, list[dict]] = {}
        for task in tasks:
            bins.setdefault((int(task["cluster"][key_name]), int(task["group"])), []).append(task)
        print(
            f"经验库拼卡 module={module} bins={len(bins)} keep={float(keep_ratio[module]):.2f}",
            flush=True,
        )
        for (cluster, group), members in sorted(bins.items()):
            clipped_rows = []
            for task in members:
                packed = load_packed(task["task_id"])
                vector = packed[module].detach().float().cpu().contiguous()
                del packed
                clipped_rows.append(clip_packed(vector, anchors[module]))
                del vector
            clipped = torch.stack(clipped_rows)
            del clipped_rows
            weights = family_task_weights([task["family_id"] for task in members])
            ratio = float(keep_ratio[module])
            if ratio >= 1.0 - 1e-12:
                trimmed = clipped
            else:
                trimmed = torch.stack([trim_packed(row, layouts[module], ratio) for row in clipped])
            merged = merge_cluster_members(trimmed, weights, 1.0, min_members)
            coherence = float(_coherence(clipped, weights))
            del clipped, trimmed
            entry = {
                "unit": merged["unit"],
                "card": merged["card"],
                "valid": bool(merged["valid"]),
                "low_sample": bool(merged["low_sample"]),
                "coherence": coherence,
                "member_count": len(members),
                "families": sorted({task["family_id"] for task in members}),
                "task_ids": [task["task_id"] for task in members],
                "utility": _empty_utility(),
                "compatibility": {},
                "theta_version": str(task.get("theta_version") or task.get("theta_sha256") or ""),
                "theta_hash": str(task.get("theta_hash") or task.get("theta_sha256") or ""),
                "layer": module,
            }
            del merged
            if on_card is not None:
                on_card((module, cluster, group), entry)
            cards[(module, cluster, group)] = entry
            gc.collect()
    return cards


from training.bank_plan import (
    GammaController, InnerLRController, _empty_retrieval, allowed_source_families,
    apply_force_close_and_replan, attach_dense_first_order_labels, attach_first_order_ratio,
    bank_card_attenuation, excluded_experience_group, force_close_plan, gamma_runtime_values,
    gate_borrow_by_support, gate_inject_by_parts_fo, holdout_borrow_plan, module_utility_report,
    module_utility_summary, plan_module_borrow, plan_modules_in_graph_order, refuse_inject_plan,
    retrieve_module_experience,
)

def _state_snapshot(module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def _state_difference(module, snapshot: dict[str, torch.Tensor]) -> tuple[float, str]:
    current = module.state_dict()
    if set(current) != set(snapshot):
        raise AssertionError("建库改变了参数或 buffer 的名称")
    worst, owner = 0.0, ""
    for name, tensor in current.items():
        diff = float((tensor.detach().cpu() - snapshot[name]).abs().max())
        if diff > worst:
            worst, owner = diff, name
    return worst, owner


def _state_sha256(snapshot: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(snapshot):
        tensor = snapshot[name].contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _task_seed(bank_seed: int, episode_id: str) -> int:
    digest = hashlib.sha256(f"{bank_seed}:{episode_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _preprocess_sha256(detector, version: str) -> str:
    transform = detector.transform
    payload = {
        "version": version,
        "min_size": [int(value) for value in transform.min_size],
        "max_size": int(transform.max_size),
        "size_divisible": int(transform.size_divisible),
        "mean": [float(value) for value in transform.image_mean],
        "std": [float(value) for value in transform.image_std],
        "b0_v3_sha256": file_sha256(named_config_path("b0_v3.yaml")),
    }
    return json_sha256(payload)


def _cache_name(image_id: str) -> str:
    return hashlib.sha256(image_id.encode("utf-8")).hexdigest() + ".pt"


def _extract_view(detector, record: dict, device) -> dict:
    from training.fomaml_roi import _transformed_view

    detector.eval()
    _original, images, targets = _transformed_view(detector, record, device)
    pyramid = detector.backbone(images.tensors)
    means = []
    for name in sorted(pyramid):
        level = pyramid[name]
        if int(level.shape[1]) != 256:
            raise AssertionError(f"FPN 通道不是 256：{name} {tuple(level.shape)}")
        means.append(level.mean(dim=(2, 3)).reshape(-1))
    f_img = torch.stack(means).mean(dim=0).detach().float().cpu()
    boxes = targets[0]["boxes"]
    if int(boxes.shape[0]):
        pooled = detector.roi_heads.box_roi_pool(pyramid, [boxes], images.image_sizes)
        if tuple(pooled.shape[1:]) != (256, 7, 7):
            raise AssertionError(f"RoIAlign 输出不是 256×7×7：{tuple(pooled.shape)}")
        f_def = pooled.mean(dim=(2, 3)).detach().float().cpu()
    else:
        f_def = torch.zeros(0, 256)
    del pyramid, images, targets
    original_boxes = torch.tensor(
        [annotation["bbox"] for annotation in record.get("annotations") or []], dtype=torch.float32,
    ).reshape(-1, 4)
    return {
        "image_id": record["image_id"],
        "physical_group_id": record["physical_group_id"],
        "view_id": record.get("view_id", ""),
        "split_role": record["split_role"],
        "f_img": f_img,
        "f_def": f_def,
        "boxes": original_boxes,
        "hw": [int(record["height"]), int(record["width"])],
    }


def _support_deltas(detector, records: list[dict], device, settings: dict) -> tuple[float, dict[str, dict[str, torch.Tensor]]]:
    from training.theta0 import _mean_module_grads

    detector.zero_grad(set_to_none=True)
    loss, grads = _mean_module_grads(detector, records, device, settings)
    named = [(name, parameter) for name, parameter in detector.named_parameters() if parameter.requires_grad]
    if len(named) != len(grads):
        raise AssertionError("梯度数量和可训练参数不一致")
    grouped = {label: {} for label in MODULE_PREFIXES}
    for (name, parameter), grad in zip(named, grads):
        owners = [label for label, prefixes in MODULE_PREFIXES.items() if name.startswith(prefixes)]
        if len(owners) != 1:
            raise AssertionError(f"参数没有唯一模块：{name}")
        value = torch.zeros(parameter.shape) if grad is None else grad.detach().float().cpu()
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"模块梯度不是有限值：{name}")
        snapshot = settings.get("inner_lr_snapshot")
        scale = float(snapshot[owners[0]]) if snapshot else float(settings["inner_lr"])
        grouped[owners[0]][name] = value.mul(-scale)
    del grads
    detector.zero_grad(set_to_none=True)
    detector.eval()
    return float(loss), grouped


def _fit_keys(raw: dict[str, torch.Tensor], families: list[str], clusters: int, seed: int) -> dict:
    fitted = {}
    for offset, name in enumerate(_KEY_NAMES):
        pca = fit_fixed_pca(raw[name], 64)
        projected = torch.stack([project_l2(row, pca) for row in raw[name]])
        clustering = spherical_kmeans(projected, families, clusters, seed + offset)
        fitted[name] = {"pca": pca, "clustering": clustering, "projected": projected}
    return fitted


def _directory_bytes(directory) -> int:
    from pathlib import Path

    return sum(path.stat().st_size for path in Path(directory).rglob("*") if path.is_file())


def build_experience_bank(theta0, run_dir, *, max_families: int | None = None, tasks_per_family: int | None = None) -> dict:
    """冻结 θ₀ 做签名和聚类，再在同一份 θ 上计算一步梯度卡片。不更新 θ。"""
    from pathlib import Path

    from data_proc.baseline_data import build_b0_index
    from data_proc.fomaml_episodes import InsufficientEpisodeAnnotations, load_training_episodes
    from models.detector import b0_model_config, build_faster_rcnn
    from training.checkpoints import load_checkpoint as read_weights
    from training.theta0 import _open_modules
    from training.train_b0 import _check_runtime

    started = perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    print("经验库开始：校验冻结划分并读取 θ₀", flush=True)
    load_verified_group_split()
    load_verified_research_splits()
    load_verified_episode_groups()
    config = load_retrieval_config()
    for required in ("cluster_seed", "bank_seed", "signature_version", "same_object_families", "near_duplicate_cosine"):
        if required not in config:
            raise ValueError(f"retrieval_fomaml.yaml 缺少 {required}")
    if config.get("train_projection"):
        raise ValueError("第一版不训练投影")
    settings = detection_settings()
    theta0 = Path(theta0).resolve(strict=True)
    run_dir = Path(run_dir)
    theta0_file_hash = file_sha256(theta0)
    parent = read_weights(theta0)
    if file_sha256(theta0) != theta0_file_hash:
        raise RuntimeError("监督 θ₀ 在读取时发生变化")
    source = parent["provenance"]
    if source.get("mode") != "fold_train_full" or source.get("theta0_training_method"):
        raise ValueError("经验库需要完成的正式折内监督 θ₀")
    adapter, episodes, scope = load_training_episodes(source["fold_id"], source["train_family_ids"])
    print(
        f"经验库数据分组 {scope.get('data_profile')}，源族 {len(scope['train_family_ids'])}，"
        f"候选 Episode {len(episodes)}",
        flush=True,
    )
    b0_model_config(source["settings"]["model"])
    families = list(scope["train_family_ids"])
    if max_families is not None:
        if int(max_families) < 1:
            raise ValueError("max-families 必须为正")
        families = families[: int(max_families)]
    if tasks_per_family is not None:
        requested_tasks = int(tasks_per_family)
    elif scope.get("bank_tasks_per_family") is not None:
        requested_tasks = int(scope["bank_tasks_per_family"])
    else:
        requested_tasks = int(config["tasks_per_family"])
    assert_sources_allowed(families, scope)
    groups = assign_experience_groups(families, int(config["experience_groups"]), config["same_object_families"])
    tasks, task_report = select_bank_tasks(episodes, families, requested_tasks)
    if len(tasks) < 2:
        raise ValueError("PCA 至少需要两条成功的源任务，当前选出的 Bank 任务不足")

    index_rows = build_b0_index(adapter, load_verified_episode_groups(), set(families), load_verified_group_split())
    exposure = query_exposure(index_rows, [episode for episode in episodes if episode["family_id"] in set(families)])
    device = _check_runtime(source["settings"])
    detector = build_faster_rcnn(source["settings"]["model"], initialize_backbone=False)
    detector.load_state_dict(parent["model"], strict=True)
    del parent
    flags = {name: parameter.requires_grad for name, parameter in detector.named_parameters()}
    _open_modules(detector)
    snapshot = _state_snapshot(detector)
    theta_hash = _state_sha256(snapshot)
    detector.to(device).eval()
    preprocess_hash = _preprocess_sha256(detector, config["signature_version"])
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    cache_dir = run_dir / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    feature_started = perf_counter()
    prepared = []
    query_ids_seen = set()
    for episode in tasks:
        query_ids = {
            image_id
            for role in ("query_defect", "query_normal")
            for unit in episode[role]
            for image_id in unit["image_ids"]
        }
        query_ids_seen.update(query_ids)
        records = adapter.build_episode_records(episode, roles=("reference", "support"))
        roles = {record["split_role"] for record in records}
        if roles - {"R", "SUPPORT"}:
            raise AssertionError(f"签名读取了 Support 和 R 以外的角色：{sorted(roles)}")
        if any(record["image_id"] in query_ids for record in records):
            raise AssertionError(f"任务签名混入 Query 图像：{episode['episode_id']}")
        support_ids = {unit["physical_group_id"] for unit in episode["support"]}
        reference_ids = {unit["physical_group_id"] for unit in episode["reference"]}
        query_group_ids = {
            unit["physical_group_id"]
            for role in ("query_defect", "query_normal")
            for unit in episode[role]
        }
        if support_ids & reference_ids or support_ids & query_group_ids or reference_ids & query_group_ids:
            raise AssertionError(f"R、Support、Query 物理组重叠：{episode['episode_id']}")
        limited = limit_role_views(records, settings["views_per_group"])
        views = []
        for record in limited:
            if record["split_role"] == "R" and (int(record["normal_flag"]) != 1 or record["annotations"]):
                raise AssertionError(f"正常参照不是纯正常图：{record['image_id']}")
            cached = cache_dir / _cache_name(record["image_id"])
            view = load_checkpoint(cached) if cached.is_file() else None
            if view is None or view.get("theta0_sha256") != theta0_file_hash or view.get("preprocess_sha256") != preprocess_hash:
                view = _extract_view(detector, record, device)
                view.update({
                    "theta0_sha256": theta0_file_hash,
                    "preprocess_sha256": preprocess_hash,
                    "signature_version": config["signature_version"],
                    "view_id": str(record.get("view_id") or ""),
                })
                save_checkpoint(cached, view)
            views.append(view)
        support_views = [view for view in views if view["split_role"] == "SUPPORT"]
        reference_views = [view for view in views if view["split_role"] == "R"]
        try:
            keys = task_keys_from_groups(group_prototypes(support_views), group_prototypes(reference_views))
        except ValueError as error:
            print(f"经验库跳过签名 {episode['episode_id']}：{error}", flush=True)
            prepared.append({"task_id": episode["episode_id"], "skipped": str(error)})
            continue
        prepared.append({
            "episode": episode,
            "task_id": episode["episode_id"],
            "keys": keys,
            "support_records": [record for record in limited if record["split_role"] == "SUPPORT"],
            "support_image_ids": [view["image_id"] for view in support_views],
            "reference_image_ids": [view["image_id"] for view in reference_views],
            "support_group_ids": sorted({view["physical_group_id"] for view in support_views}),
            "reference_group_ids": sorted({view["physical_group_id"] for view in reference_views}),
        })
        print(f"经验库签名 {episode['episode_id']} support={len(support_views)} reference={len(reference_views)}", flush=True)
    feature_seconds = perf_counter() - feature_started
    signature_skipped = [item for item in prepared if item.get("skipped")]
    prepared = [item for item in prepared if not item.get("skipped")]
    if query_ids_seen & {image_id for item in prepared for image_id in item["support_image_ids"] + item["reference_image_ids"]}:
        raise AssertionError("Query 图像进入了特征缓存")

    gradient_started = perf_counter()
    delta_dir = run_dir / "task_deltas"
    delta_dir.mkdir(parents=True, exist_ok=True)
    succeeded = []
    skipped = []
    layouts = None
    for item in prepared:
        seed = _task_seed(int(config["bank_seed"]), item["task_id"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        try:
            loss, deltas = _support_deltas(detector, item["support_records"], device, settings)
        except InsufficientEpisodeAnnotations as error:
            skipped.append({"task_id": item["task_id"], "reason": str(error)})
            difference, owner = _state_difference(detector, snapshot)
            if difference != 0.0:
                raise AssertionError(f"失败任务改变了参数 {owner}，差值 {difference}") from error
            continue
        difference, owner = _state_difference(detector, snapshot)
        if difference != 0.0 or any(parameter.grad is not None for parameter in detector.parameters()):
            raise AssertionError(f"建库梯度改变了共享参数或留下梯度：{owner} {difference}")
        if layouts is None:
            layouts = {module: module_layout(deltas[module]) for module in MODULES}
        item_packed = {module: pack_named(deltas[module], layouts[module]) for module in MODULES}
        norms = {module: float(torch.linalg.vector_norm(item_packed[module])) for module in MODULES}
        safe_name = item["task_id"].replace(":", "_") + ".pt"
        save_checkpoint(delta_dir / safe_name, {
            "theta_sha256": theta_hash, "task_id": item["task_id"], "loss": loss, "norms": norms, "delta": item_packed,
        })
        item.update({"seed": seed, "loss": loss, "norms": norms, "delta_file": f"task_deltas/{safe_name}"})
        succeeded.append(item)
        print(
            f"经验库梯度 {item['task_id']} loss={loss:.4f} "
            + " ".join(f"{module}={norms[module]:.4g}" for module in MODULES),
            flush=True,
        )
        del deltas, item_packed
    gradient_seconds = perf_counter() - gradient_started
    for name, parameter in detector.named_parameters():
        parameter.requires_grad_(flags[name])
    final_difference, final_owner = _state_difference(detector, snapshot)
    if final_difference != 0.0 or _state_sha256(_state_snapshot(detector)) != theta_hash:
        raise AssertionError(f"建库结束时 θ 已变化：{final_owner} {final_difference}")
    if len(succeeded) < 2:
        raise ValueError("有效梯度任务少于 2 条，不能拟合 PCA")

    raw = {name: torch.stack([item["keys"][name] for item in succeeded]) for name in _KEY_NAMES}
    families_for_cluster = [item["episode"]["family_id"] for item in succeeded]
    fitted = _fit_keys(raw, families_for_cluster, int(config["clusters_per_module"]), int(config["cluster_seed"]))
    for position, item in enumerate(succeeded):
        item["family_id"] = item["episode"]["family_id"]
        item["cluster"] = {}
        for name in _KEY_NAMES:
            cluster_id = int(fitted[name]["clustering"]["assignment"][position])
            if cluster_id < 0 or not bool(fitted[name]["clustering"]["valid"][cluster_id]):
                raise AssertionError(f"{item['task_id']} 的 {name} 簇无效：{cluster_id}")
            item["cluster"][name] = cluster_id
        item["group"] = int(groups[item["episode"]["family_id"]])
    family_norms = {module: [] for module in MODULES}
    by_family: dict[str, list] = {}
    for item in succeeded:
        by_family.setdefault(item["episode"]["family_id"], []).append(item)
    for family, members in by_family.items():
        for module in MODULES:
            family_norms[module].append(torch.tensor([member["norms"][module] for member in members]))
    from training.retrieval_memory import median_anchor

    anchors = {module: median_anchor(family_norms[module]).float() for module in MODULES}
    keep_ratio = {module: 1.0 for module in MODULES}
    sketch_started = perf_counter()
    sketches = {module: {ratio: [] for ratio in config["trim_ratios"]} for module in MODULES}
    sketch_indices = {
        module: layered_sketch_indices(layouts[module], int(config["trim_sketch_dim"]), int(config["cluster_seed"]) + 17 + offset)
        for offset, module in enumerate(MODULES)
    }
    def load_packed(task_id: str) -> dict[str, torch.Tensor]:
        payload = load_checkpoint(delta_dir / f"{task_id.replace(':', '_')}.pt")
        if payload["theta_sha256"] != theta_hash:
            raise AssertionError("任务梯度不是当前 θ 的快照")
        return payload["delta"]

    for item in succeeded:
        loaded_delta = load_packed(item["task_id"])
        for module in MODULES:
            clipped = clip_packed(loaded_delta[module], anchors[module])
            for ratio in config["trim_ratios"]:
                sketches[module][float(ratio)].append((
                    item["cluster"][KEY_FOR_MODULE[module]], item["group"],
                    sketch_packed(clipped, layouts[module], sketch_indices[module], float(ratio)),
                ))
            del clipped
        del loaded_delta
        gc.collect()
    from training.retrieval_memory import select_keep_ratio

    calibration = {}
    next_keep = {}
    for module in MODULES:
        bins_by_ratio = {}
        for ratio, rows in sketches[module].items():
            bins: dict[tuple, list] = {}
            for cluster, group, vector in rows:
                bins.setdefault((cluster, group), []).append(vector)
            bins_by_ratio[float(ratio)] = [torch.stack(members) for members in bins.values()]
        choice = select_keep_ratio(
            bins_by_ratio, int(config["trim_calibration_min_members"]), int(config["trim_splits"]), 1.0,
        )
        calibration[module] = {
            "keep_ratio": float(choice["keep_ratio"]),
            "calibrated": bool(choice["calibrated"]),
            "scores": [
                {
                    "ratio": float(row["ratio"]), "bins": int(row["bins"]),
                    "score": -1.0 if row["score"] is None else float(row["score"]),
                    "score_missing": row["score"] is None,
                }
                for row in choice["scores"]
            ],
        }
        next_keep[module] = float(choice["keep_ratio"])
    sketch_seconds = perf_counter() - sketch_started
    for item in succeeded:
        item["theta_sha256"] = theta_hash
        item["theta_hash"] = theta_hash
        item["theta_version"] = theta_hash
    cards = assemble_group_cards(
        succeeded, load_packed, layouts, anchors, keep_ratio, int(config["min_members_for_ties"]),
    )

    appearance_means = {}
    for item in succeeded:
        appearance_means.setdefault(item["episode"]["family_id"], []).append(item["keys"]["Appearance"])
    family_vectors = {family: torch.stack(rows).mean(dim=0) for family, rows in appearance_means.items()}
    near_rows = []
    ordered = sorted(family_vectors)
    threshold = float(config["near_duplicate_cosine"])
    for left_index, left in enumerate(ordered):
        left_vector = family_vectors[left]
        left_vector = left_vector / left_vector.norm().clamp_min(1e-12)
        for right in ordered[left_index + 1:]:
            right_vector = family_vectors[right]
            right_vector = right_vector / right_vector.norm().clamp_min(1e-12)
            cosine = float(torch.dot(left_vector, right_vector))
            if cosine >= threshold:
                near_rows.append({
                    "family_a": left, "family_b": right, "cosine": f"{cosine:.6f}",
                    "same_experience_group": int(groups[left] == groups[right]), "merged": 0,
                })

    assignments = []
    for item in succeeded:
        assignments.append({
            "task_id": item["task_id"], "family_id": item["episode"]["family_id"], "group": item["group"],
            "cluster": item["cluster"], "seed": item["seed"], "loss": item["loss"], "norms": item["norms"],
            "delta_file": item["delta_file"], "support_group_ids": item["support_group_ids"],
            "reference_group_ids": item["reference_group_ids"], "support_image_ids": item["support_image_ids"],
            "reference_image_ids": item["reference_image_ids"],
        })
    manifest = json.loads(json.dumps({
        "fold_id": int(scope["fold_id"]),
        "theta0_file_sha256": theta0_file_hash,
        "theta_sha256": theta_hash,
        "preprocess_sha256": preprocess_hash,
        "split_sha256": scope["fold_sha256"],
        "signature_version": config["signature_version"],
        "requested_tasks_per_family": requested_tasks,
        "families": task_report,
        "experience_groups": {family: int(groups[family]) for family in families},
        "skipped": signature_skipped + skipped,
        "assignments": assignments,
        "query_exposure": exposure,
        "views_per_group": settings["views_per_group"],
        "inner_lr": settings["inner_lr"],
        **inner_lr_manifest_fields(settings),
        "same_object_families": config["same_object_families"],
        "config_sha256": file_sha256(named_config_path("retrieval_fomaml.yaml")),
        "fomaml_config_sha256": file_sha256(named_config_path("fomaml.yaml")),
        "data_profile": scope.get("data_profile"),
        "episode_source": scope.get("episode_source"),
        "profile_dataset_ids": scope.get("profile_dataset_ids"),
        "replaces_three_dataset_protocol": bool(scope.get("replaces_three_dataset_protocol")),
    }))
    bank = {
        "manifest": manifest,
        "near_duplicates": near_rows,
        "theta0_sha256": theta0_file_hash,
        "theta_sha256": theta_hash,
        "preprocess_sha256": preprocess_hash,
        "split_sha256": scope["fold_sha256"],
        "experience_groups": int(config["experience_groups"]),
        "clusters_requested": int(config["clusters_per_module"]),
        "top_mass_threshold": float(config["top_mass_threshold"]),
        "max_top_k": int(config["max_top_k"]),
        "temperature": float(config["temperature_after_zscore"]),
        "groups": {family: int(groups[family]) for family in families},
        "layouts": layouts,
        "pca": {name: fitted[name]["pca"] for name in _KEY_NAMES},
        "centers": {name: fitted[name]["clustering"]["centers"] for name in _KEY_NAMES},
        "center_valid": {name: fitted[name]["clustering"]["valid"] for name in _KEY_NAMES},
        "anchors": {module: float(anchors[module]) for module in MODULES},
        "keep_ratio": keep_ratio,
        "next_keep_ratio": next_keep,
        "trim_calibration": calibration,
        "signatures": {name: raw[name] for name in _KEY_NAMES},
        "assignments": assignments,
        "cards_memory": cards,
    }
    # save 会清空内存 unit 以省内存；落盘前先记下检索快照，再与重新加载结果对照。
    probe = succeeded[0]
    before_by_module = {
        module: retrieve_module_experience(
            bank, module, probe["keys"][KEY_FOR_MODULE[module]], probe["group"],
        )
        for module in MODULES
    }
    save_experience_bank(run_dir, bank)
    bank["cards_memory"] = {}
    loaded = load_experience_bank(run_dir, theta_hash)
    reload_checks = []
    for module in MODULES:
        before = before_by_module[module]
        after = retrieve_module_experience(loaded, module, probe["keys"][KEY_FOR_MODULE[module]], probe["group"])
        if before["valid"] != after["valid"]:
            raise AssertionError(f"重新加载后 {module} 的检索有效性不一致")
        if probe["group"] in before["source_groups"] or probe["group"] in after["source_groups"]:
            raise AssertionError(f"{module} 检索读到了任务自己的经验组")
        cosine = 1.0
        if before["valid"]:
            cosine = float(F.cosine_similarity(before["vector"], after["vector"], dim=0, eps=1e-12))
            if cosine < 0.999:
                raise AssertionError(f"{module} 重新加载后的检索方向不一致：{cosine}")
        external = retrieve_module_experience(loaded, module, probe["keys"][KEY_FOR_MODULE[module]], None)
        reload_checks.append({
            "module": module, "excluded_valid": bool(after["valid"]), "external_valid": bool(external["valid"]),
            "cosine": cosine, "source_groups": after["source_groups"],
        })
        del before, after, external
    forbidden = set(scope["oof_target_family_ids"]) | set(scope["meta_val_family_ids"]) | set(scope["outer_test_family_ids"])
    if set(loaded["groups"]) & forbidden:
        raise AssertionError("落盘后的经验库含有目标族")
    for row in loaded["card_index"].values():
        if set(row["families"]) & forbidden:
            raise AssertionError(f"卡片含有目标族：{row['families']}")
    member_counts = {}
    format_counts = {}
    valid_cards = 0
    for row in loaded["card_index"].values():
        member_counts[str(row["member_count"])] = member_counts.get(str(row["member_count"]), 0) + 1
        format_counts[row["format"]] = format_counts.get(row["format"], 0) + 1
        valid_cards += int(bool(row["valid"]))
    _discard_task_deltas(run_dir)
    elapsed = perf_counter() - started
    report = {
        "run_dir": str(run_dir),
        "fold_id": int(scope["fold_id"]),
        "families": len(families),
        "requested_tasks_per_family": requested_tasks,
        "task_report": task_report,
        "succeeded": len(succeeded),
        "skipped": signature_skipped + skipped,
        "cards": len(loaded["card_index"]),
        "valid_cards": valid_cards,
        "member_counts": member_counts,
        "formats": format_counts,
        "anchors": {module: float(anchors[module]) for module in MODULES},
        "clusters_used": {name: int(fitted[name]["clustering"]["clusters_used"]) for name in _KEY_NAMES},
        "clusters_requested": int(config["clusters_per_module"]),
        "signature_dims": {name: int(raw[name].shape[1]) for name in _KEY_NAMES},
        "theta_max_abs_diff": final_difference,
        "theta_sha256": theta_hash,
        "theta0_file_sha256": theta0_file_hash,
        "query_exposure": exposure,
        "reload_checks": reload_checks,
        "near_duplicates": len(near_rows),
        "feature_seconds": feature_seconds,
        "gradient_seconds": gradient_seconds,
        "sketch_seconds": sketch_seconds,
        "seconds": elapsed,
        "disk_bytes": _directory_bytes(run_dir),
        "next_keep_ratio": next_keep,
        "code_sha256": file_sha256(project_root() / "training" / "experience_bank.py"),
    }
    write_json(run_dir / "bank_report.json", report)
    print(json.dumps({key: report[key] for key in ("succeeded", "cards", "valid_cards", "formats", "seconds", "disk_bytes", "theta_max_abs_diff", "query_exposure")}, ensure_ascii=False), flush=True)
    return report


def support_packed_grads(detector, records, device, settings: dict, layouts: dict) -> dict[str, torch.Tensor]:
    """在共享 θ 上求 Support 梯度，不更新参数。决定借用之后，适应步仍在注入后的点上重算梯度。"""
    from training.theta0 import _mean_module_grads

    _loss, grads = _mean_module_grads(detector, records, device, settings)
    packed = {module: _pack_module_grad(detector, grads, module, layouts[module]) for module in MODULES}
    detector.zero_grad(set_to_none=True)
    detector.eval()
    return packed


def query_total_packed_grads(
    detector,
    records,
    device,
    settings: dict,
    layouts: dict,
    *,
    parts: tuple[str, ...] | None = None,
):
    """Query 总损失与打包梯度；给 parts 时同一前向再返回分项损失和（第 4 项）。"""
    from training.fomaml_roi import live_detection_loss_parts
    from training.theta0 import InsufficientEpisodeAnnotations

    import gc

    trainable = [parameter for parameter in detector.parameters() if parameter.requires_grad]
    total_accum = [torch.zeros_like(parameter) for parameter in trainable]
    total_loss = None
    parts_loss = 0.0
    used = 0
    detector.train()
    for record in records:
        part_map = live_detection_loss_parts(
            detector, record, device, settings["loss"], settings["where_loss_weight"], settings["ignore_iou"],
        )
        total = part_map["total"]
        if parts:
            parts_loss += float(sum(float(part_map[name].detach()) for name in parts))
        total_grads = torch.autograd.grad(total, trainable, allow_unused=True)
        for slot, grad in zip(total_accum, total_grads):
            if grad is not None:
                slot.add_(grad.detach())
        total_loss = total.detach() if total_loss is None else total_loss + total.detach()
        used += 1
        del total, total_grads, part_map
        gc.collect()
    if used == 0 or total_loss is None:
        raise InsufficientEpisodeAnnotations("Support 或 Query 没有可用的检测监督")
    scale = float(used)
    query_grads = [grad / scale for grad in total_accum]
    packed_query = {
        module: _pack_module_grad(detector, query_grads, module, layouts[module]) for module in MODULES
    }
    detector.zero_grad(set_to_none=True)
    detector.eval()
    del total_accum
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if parts:
        return total_loss / scale, query_grads, packed_query, parts_loss / scale
    return total_loss / scale, query_grads, packed_query


def records_parts_packed_grads(
    detector,
    records,
    device,
    settings: dict,
    layouts: dict,
    parts: tuple[str, ...] | list[str],
) -> dict[str, torch.Tensor]:
    """按损失分项反传并打包模块梯度；供 Backbone 等 AP 代理一阶标签。"""
    from training.fomaml_roi import live_detection_loss_parts
    from training.theta0 import InsufficientEpisodeAnnotations
    from training.transfer_policy import FO_PART_NAMES

    import gc

    cleaned = tuple(str(name) for name in parts)
    if not cleaned:
        raise ValueError("records_parts_packed_grads 需要至少一个分项")
    unknown = set(cleaned) - FO_PART_NAMES
    if unknown:
        raise ValueError(f"未知损失分项：{sorted(unknown)}")
    trainable = [parameter for parameter in detector.parameters() if parameter.requires_grad]
    total_accum = [torch.zeros_like(parameter) for parameter in trainable]
    used = 0
    detector.train()
    for record in records:
        part_map = live_detection_loss_parts(
            detector, record, device, settings["loss"], settings["where_loss_weight"], settings["ignore_iou"],
        )
        selected = None
        for name in cleaned:
            term = part_map[name]
            selected = term if selected is None else selected + term
        grads = torch.autograd.grad(selected, trainable, allow_unused=True)
        for slot, grad in zip(total_accum, grads):
            if grad is not None:
                slot.add_(grad.detach())
        used += 1
        del part_map, selected, grads
        gc.collect()
    if used == 0:
        raise InsufficientEpisodeAnnotations("Support 或 Query 没有可用的检测监督")
    scale = float(used)
    query_grads = [grad / scale for grad in total_accum]
    packed = {
        module: _pack_module_grad(detector, query_grads, module, layouts[module]) for module in MODULES
    }
    detector.zero_grad(set_to_none=True)
    detector.eval()
    del total_accum, query_grads
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return packed


def support_parts_gate(
    detector,
    plans: list[dict],
    support_records,
    controller: GammaController,
    device,
    settings: dict,
    layouts: dict,
) -> list[str]:
    """训练/留出/验证共用：用 Support 分项梯度否决分项一阶效用非正的注入。默认关。"""
    policy = controller.policy
    if not (bool(getattr(policy, "fo_enabled", False)) and bool(getattr(policy, "fo_inject_parts_gate", False))):
        return []
    label_parts = dict(getattr(policy, "fo_label_parts", {}) or {})
    target = [
        plan for plan in plans
        if plan.get("inject") and plan["module"] in label_parts
    ]
    if not target:
        return []
    union = tuple(sorted({name for plan in target for name in label_parts[plan["module"]]}))
    parts_grads = records_parts_packed_grads(detector, support_records, device, settings, layouts, union)
    return gate_inject_by_parts_fo(
        plans, parts_grads, label_parts=label_parts,
        deadzone=float(getattr(policy, "fo_gate_deadzone", 0.0)),
    )


def mean_query_detection_loss(detector, records, device, settings: dict, parts: tuple[str, ...] | None = None):
    """只算 Query 检测损失均值，不反传。给 parts 时返回 (总损失, 分项和)。"""
    from training.fomaml_roi import live_detection_loss_parts
    from training.theta0 import InsufficientEpisodeAnnotations

    total = 0.0
    parts_total = 0.0
    used = 0
    detector.train()
    for record in records:
        part_map = live_detection_loss_parts(
            detector, record, device, settings["loss"], settings["where_loss_weight"], settings["ignore_iou"],
        )
        total += float(part_map["total"].detach())
        if parts:
            parts_total += float(sum(float(part_map[name].detach()) for name in parts))
        used += 1
        del part_map
    detector.zero_grad(set_to_none=True)
    detector.eval()
    if used == 0:
        raise InsufficientEpisodeAnnotations("Support 或 Query 没有可用的检测监督")
    if parts:
        return total / float(used), parts_total / float(used)
    return total / float(used)


def apply_counterfactual_policy(
    controller: GammaController,
    plans: list[dict],
    module_utilities: dict[str, float],
    *,
    ap_targets: dict | None = None,
    rho_probe: dict | None = None,
    card_probe: dict | None = None,
    task_utility: float | None = None,
    fo_gate: dict | None = None,
    gate_utilities: dict[str, float] | None = None,
) -> dict:
    """按模块条件贡献 U_m 更新 ψ；可选 ρ/卡相对排序探针。AP Head 默认不进主损失。

    exact_gate.enabled 时用精确 LOO/Add-One 门控标签（分项或总损失）直接监督 null_logit。
    first_order.supervise=true 时附加稠密一阶 listwise；一阶门控只作用于 gate_loss_modules。
    """
    from training.transfer_policy import (
        ap_utility_nll, card_pair_policy_loss, card_probe_policy_loss, counterfactual_policy_loss,
        exact_gate_loss, first_order_card_listwise_loss, first_order_gate_loss, first_order_gate_report,
        plan_decision_features, rho_pair_policy_loss, rho_probe_policy_loss,
        utility_ap_sign_agreement,
    )

    by_module = {plan["module"]: plan for plan in plans}
    policy = controller.policy
    exact_gate_stats = {
        module: {
            "positive": 0, "negative": 0, "deadzone": 0, "skipped": 0,
            "effective": 0, "pos_weight_sum": 0.0, "neg_weight_sum": 0.0, "capped": 0,
        }
        for module in MODULES
    }
    gate_pairs: list[dict] = []
    if bool(getattr(policy, "translate_ap_labels", False)):
        dead = float(policy.exact_gate_deadzone)
        module_utilities = {
            module: 0.0 if abs(float(value)) <= dead else float(value)
            for module, value in module_utilities.items()
        }
    refuse_w = float(policy.null_sign_refuse_weight)
    accept_w = float(policy.null_sign_accept_weight)
    if bool(getattr(policy, "fo_enabled", False)) and bool(getattr(policy, "fo_supervise", False)):
        scale = float(getattr(policy, "fo_null_sign_scale", 0.0))
        refuse_w *= scale
        accept_w *= scale
    try:
        magnitude_loss = counterfactual_policy_loss(
            plans,
            module_utilities,
            null_sign_refuse_weight=refuse_w,
            null_sign_accept_weight=accept_w,
            null_sign_margin=float(policy.null_sign_margin),
        )
        loss = magnitude_loss
    except ValueError:
        magnitude_loss = None
        loss = None
    exact_loss = None
    if bool(getattr(policy, "exact_gate_enabled", False)) and gate_utilities:
        dead = float(policy.exact_gate_deadzone)
        for module, value in gate_utilities.items():
            plan = by_module.get(module)
            if plan is None or plan.get("locked") or plan.get("prior_fixed"):
                exact_gate_stats[module]["skipped"] += 1
                continue
            p_null_val = float(plan.get("null_probability", plan.get("p_null", 1.0)))
            gate_pairs.append({
                "module": str(module),
                "open_prob": float(1.0 - p_null_val),
                "p_null": p_null_val,
                "utility": float(value),
                "autonomous_open": bool(p_null_val < float(policy.null_eval_threshold)),
            })
            if abs(float(value)) <= dead:
                exact_gate_stats[module]["deadzone"] += 1
                continue
            sample_w, capped = policy.exact_gate_sample_weight(module, float(value))
            try:
                term, target = exact_gate_loss(
                    plan, float(value), deadzone=dead,
                    sample_weight=sample_w,
                )
            except ValueError:
                exact_gate_stats[module]["skipped"] += 1
                continue
            exact_gate_stats[module]["effective"] += 1
            if capped:
                exact_gate_stats[module]["capped"] += 1
            if float(target) > 0.5:
                exact_gate_stats[module]["positive"] += 1
                exact_gate_stats[module]["pos_weight_sum"] += float(sample_w)
            else:
                exact_gate_stats[module]["negative"] += 1
                exact_gate_stats[module]["neg_weight_sum"] += float(sample_w)
            policy.record_exact_gate_label(module, target)
            term = float(policy.exact_gate_loss_weight) * term
            exact_loss = term if exact_loss is None else exact_loss + term
            loss = term if loss is None else loss + term
    fo_card_loss = None
    fo_gate_loss = None
    if bool(getattr(policy, "fo_enabled", False)) and bool(getattr(policy, "fo_supervise", False)):
        gate_items: list[tuple[torch.Tensor, float]] = []
        for plan in plans:
            if plan.get("locked") or not policy.fo_supervises(plan["module"]):
                continue
            utilities = plan.get("fo_card_utilities")
            if not torch.is_tensor(utilities):
                continue
            try:
                card_term = first_order_card_listwise_loss(
                    plan, utilities, tau=float(policy.fo_listwise_tau),
                )
                card_term = float(policy.fo_card_loss_weight) * card_term
                fo_card_loss = card_term if fo_card_loss is None else fo_card_loss + card_term
                loss = card_term if loss is None else loss + card_term
            except ValueError:
                pass
            if plan["module"] not in getattr(policy, "fo_gate_loss_modules", set(MODULES)):
                continue
            try:
                gate_term, gate_target = first_order_gate_loss(
                    plan, utilities, deadzone=float(policy.fo_gate_deadzone),
                )
                gate_items.append((gate_term, float(gate_target)))
            except ValueError:
                pass
        if gate_items:
            n_pos = sum(1 for _, target in gate_items if target > 0.5)
            n_neg = len(gate_items) - n_pos
            for gate_term, gate_target in gate_items:
                if n_pos > 0 and n_neg > 0:
                    # 正负类总权重各 0.5，避免多数类（常为应借）主导
                    weight = (0.5 / float(n_pos)) if gate_target > 0.5 else (0.5 / float(n_neg))
                else:
                    weight = 1.0 / float(len(gate_items))
                weighted = float(policy.fo_gate_loss_weight) * float(weight) * len(gate_items) * gate_term
                fo_gate_loss = weighted if fo_gate_loss is None else fo_gate_loss + weighted
                loss = weighted if loss is None else loss + weighted
    if fo_gate is None and any(plan.get("fo_card_utilities") is not None for plan in plans):
        fo_gate = first_order_gate_report(
            plans, module_utilities,
            corr_min_cards=int(getattr(policy, "fo_corr_min_cards", 3)),
        )
    rho_loss_term = None
    if rho_probe and rho_probe.get("module") in by_module and not by_module[rho_probe["module"]].get("locked"):
        plan = by_module[rho_probe["module"]]
        try:
            if rho_probe.get("pairwise"):
                term = rho_pair_policy_loss(
                    plan,
                    float(rho_probe["rho_a"]),
                    float(rho_probe["utility_a"]),
                    float(rho_probe["rho_b"]),
                    float(rho_probe["utility_b"]),
                    float(rho_probe.get("eps", 0.0)),
                )
            else:
                term = rho_probe_policy_loss(
                    plan, float(rho_probe["utility"]), float(rho_probe["rho"]),
                )
            rho_loss_term = term
            loss = term if loss is None else loss + term
        except ValueError:
            pass
    card_loss_term = None
    if card_probe and card_probe.get("module") in by_module and not by_module[card_probe["module"]].get("locked"):
        plan = by_module[card_probe["module"]]
        try:
            if card_probe.get("pairwise"):
                term = card_pair_policy_loss(
                    plan,
                    int(card_probe["index_a"]),
                    float(card_probe["utility_a"]),
                    int(card_probe["index_b"]),
                    float(card_probe["utility_b"]),
                    float(card_probe.get("eps", 0.0)),
                )
            else:
                term = card_probe_policy_loss(
                    plan, float(card_probe["utility"]), int(card_probe["index"]),
                )
            weight = float(policy.card_pair_loss_weight)
            if weight != 1.0:
                term = weight * term
            card_loss_term = term
            loss = term if loss is None else loss + term
        except ValueError:
            pass
    ap_loss = None
    prediction = None
    sign_agree = None
    # 仅当显式打开且 every_n>0 时才把 AP 写入损失。
    train_ap = (
        ap_targets is not None
        and controller.policy.ap_utility_enabled
        and int(controller.policy.ap_utility_every_n_steps) > 0
    )
    if ap_targets is not None and task_utility is not None:
        sign_agree = {
            "ap50": utility_ap_sign_agreement(
                float(task_utility),
                None if ap_targets.get("ap50") is None else float(ap_targets["ap50"]),
            ),
            "ap75": utility_ap_sign_agreement(
                float(task_utility),
                None if ap_targets.get("ap75") is None else float(ap_targets["ap75"]),
            ),
        }
    if train_ap:
        features = plan_decision_features(plans)
        prediction = controller.policy.ap_head(features)
        ap_loss = ap_utility_nll(
            prediction,
            float(ap_targets["ap50"]),
            None if ap_targets.get("ap75") is None else float(ap_targets["ap75"]),
        )
        loss = ap_loss if loss is None else loss + ap_loss
    if loss is None:
        return {
            "loss": 0.0,
            "module_utilities": {module: float(module_utilities.get(module, 0.0)) for module in MODULES},
            "dots": {module: -float(module_utilities.get(module, 0.0)) for module in MODULES},
            "gain_grads": {module: 0.0 for module in MODULES},
            "ap_loss": None,
            "ap_prediction": None,
            "sign_agreement": sign_agree,
            "rho_probe": rho_probe,
            "card_probe": card_probe,
            "fo_gate": fo_gate,
            "fo_card_loss": None,
            "fo_gate_loss": None,
            "exact_gate_loss": None,
            "exact_gate_stats": exact_gate_stats,
            "gate_pairs": gate_pairs,
            "loss_grad_norms": {},
        }
    policy_params = [p for p in controller.policy.policy.parameters() if p.requires_grad]
    loss_grad_norms = {}
    for term_name, term_tensor in (
        ("exact_gate", exact_loss),
        ("magnitude", magnitude_loss),
        ("rho_probe", rho_loss_term),
        ("card_probe", card_loss_term),
    ):
        if term_tensor is not None and bool(term_tensor.requires_grad) and policy_params:
            grads = torch.autograd.grad(
                term_tensor, policy_params, retain_graph=True, allow_unused=True,
            )
            sq = sum(float(g.detach().pow(2).sum()) for g in grads if g is not None)
            loss_grad_norms[term_name] = float(sq ** 0.5)
        else:
            loss_grad_norms[term_name] = 0.0
    controller.policy.begin_policy_backward()
    controller.policy.finish_policy_backward(loss)
    return {
        "loss": float(loss.detach()),
        "module_utilities": {module: float(module_utilities.get(module, 0.0)) for module in MODULES},
        "dots": {module: -float(module_utilities.get(module, 0.0)) for module in MODULES},
        "gain_grads": {module: 0.0 for module in MODULES},
        "ap_loss": None if ap_loss is None else float(ap_loss.detach()),
        "ap_prediction": None if prediction is None else {
            "mu_ap50": float(prediction["mu_ap50"].detach()),
            "mu_ap75": float(prediction["mu_ap75"].detach()),
            "log_sigma_ap50": float(prediction["log_sigma_ap50"].detach()),
            "log_sigma_ap75": float(prediction["log_sigma_ap75"].detach()),
        },
        "sign_agreement": sign_agree,
        "rho_probe": rho_probe,
        "card_probe": card_probe,
        "fo_gate": fo_gate,
        "fo_card_loss": None if fo_card_loss is None else float(fo_card_loss.detach()),
        "fo_gate_loss": None if fo_gate_loss is None else float(fo_gate_loss.detach()),
        "exact_gate_loss": None if exact_loss is None else float(exact_loss.detach()),
        "exact_gate_stats": exact_gate_stats,
        "gate_pairs": gate_pairs,
        "loss_grad_norms": loss_grad_norms,
    }


def apply_alpha_proxy(
    controller: InnerLRController, support_grads: dict[str, torch.Tensor], query_grads: dict[str, torch.Tensor],
) -> dict:
    """dL_Q/dα = -⟨g_Q, g_S⟩。只更新四个学习率，不再跑检测器。"""
    loss = controller.raw[MODULES[0]].new_zeros(())
    dots = {}
    for module in MODULES:
        dot = torch.dot(
            query_grads[module].detach().float().reshape(-1),
            support_grads[module].detach().float().reshape(-1),
        )
        dots[module] = float(dot)
        loss = loss - controller.effective(module) * dot
    controller.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    controller.optimizer.step()
    values, hits = controller.current()
    return {"dots": dots, "values": values, "bound_hits": hits, "loss": float(loss.detach())}


def own_update_from_borrowed_init(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor], borrow: dict[str, torch.Tensor]) -> dict:
    """内循环差相对借用后的初始化计算，借来的增量留在外面。"""
    from training.theta0 import split_parameter_delta

    borrowed = {}
    for name, old in before.items():
        extra = borrow.get(name)
        borrowed[name] = old if extra is None else old + extra.detach().cpu().reshape(old.shape)
    return split_parameter_delta(borrowed, after)


def _parameter_snapshot(module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}


def _borrow_leak(before: dict, after: dict, borrow: dict, delta: dict) -> float:
    worst = 0.0
    for name, old in before.items():
        owners = [label for label, prefixes in MODULE_PREFIXES.items() if name.startswith(prefixes)]
        learned = delta[owners[0]][name]
        extra = borrow.get(name)
        added = torch.zeros_like(old) if extra is None else extra.detach().cpu().reshape(old.shape)
        leaked = (after[name] - old - added - learned).abs().max()
        worst = max(worst, float(leaked))
    return worst


def _cache_directories(bank: dict) -> list:
    from pathlib import Path

    directories = []
    manifest = bank.get("manifest") or {}
    for item in manifest.get("feature_cache_dirs") or []:
        directories.append(Path(item))
    local = Path(bank["directory"]) / "feature_cache"
    if local not in directories:
        directories.append(local)
    return directories


def _load_cached_view(bank: dict, image_id: str, theta0_file_hash: str, extra_caches=None) -> dict | None:
    from pathlib import Path

    name = _cache_name(image_id)
    directories = [Path(item) for item in (extra_caches or [])]
    directories.extend(_cache_directories(bank))
    for directory in directories:
        path = directory / name
        if not path.is_file():
            continue
        view = load_checkpoint(path)
        if view.get("theta0_sha256") == theta0_file_hash:
            return view
    return None


def task_signature(
    adapter, episode: dict, bank: dict, detector, device, settings: dict,
    theta0_state: dict | None = None, writable_cache=None, read_only: bool = False,
    extra_caches=None,
) -> dict:
    """只用正常参照和 Support 的 θ₀ 特征。Query 图像不能进入描述子。"""
    from pathlib import Path

    query_ids = {
        image_id
        for role in ("query_defect", "query_normal")
        for unit in episode[role]
        for image_id in unit["image_ids"]
    }
    records = adapter.build_episode_records(episode, roles=("reference", "support"))
    roles = {record["split_role"] for record in records}
    if roles - {"R", "SUPPORT"}:
        raise AssertionError(f"经验检索读取了 Support 和 R 以外的角色：{sorted(roles)}")
    if any(record["image_id"] in query_ids for record in records):
        raise AssertionError(f"经验检索混入 Query 图像：{episode['episode_id']}")
    support_ids = {unit["physical_group_id"] for unit in episode["support"]}
    reference_ids = {unit["physical_group_id"] for unit in episode["reference"]}
    query_group_ids = {
        unit["physical_group_id"] for role in ("query_defect", "query_normal") for unit in episode[role]
    }
    if support_ids & reference_ids or support_ids & query_group_ids or reference_ids & query_group_ids:
        raise AssertionError(f"R、Support、Query 物理组重叠：{episode['episode_id']}")
    limited = limit_role_views(records, int(settings["views_per_group"]))
    theta0_file_hash = bank["theta0_sha256"]
    views = []
    missing = []
    for record in limited:
        if record["split_role"] == "R" and (int(record["normal_flag"]) != 1 or record["annotations"]):
            raise AssertionError(f"正常参照不是纯正常图：{record['image_id']}")
        view = _load_cached_view(bank, record["image_id"], theta0_file_hash, extra_caches)
        views.append(view)
        if view is None:
            missing.append(record)
    if missing:
        if read_only or theta0_state is None:
            raise FileNotFoundError("θ₀ 特征缓存缺少检索所需视角，不能临时改用当前共享参数")
        current = _state_snapshot(detector)
        try:
            detector.load_state_dict(theta0_state, strict=True)
            detector.eval()
            writable = None if writable_cache is None else Path(writable_cache)
            if writable is not None:
                writable.mkdir(parents=True, exist_ok=True)
            version = (bank.get("manifest") or {}).get("signature_version", "")
            for record in missing:
                view = _extract_view(detector, record, device)
                view.update({
                    "theta0_sha256": theta0_file_hash,
                    "preprocess_sha256": bank["preprocess_sha256"],
                    "signature_version": version,
                    "view_id": str(record.get("view_id") or ""),
                })
                if writable is not None:
                    save_checkpoint(writable / _cache_name(record["image_id"]), view)
                views[limited.index(record)] = view
        finally:
            detector.load_state_dict(current, strict=True)
    if any(view is None for view in views):
        raise AssertionError("经验检索仍有视角没有 θ₀ 特征")
    support_views = [view for view in views if view["split_role"] == "SUPPORT"]
    reference_views = [view for view in views if view["split_role"] == "R"]
    keys = task_keys_from_groups(group_prototypes(support_views), group_prototypes(reference_views))
    return {
        "keys": keys,
        "support_records": [record for record in limited if record["split_role"] == "SUPPORT"],
        "reference_records": [record for record in limited if record["split_role"] == "R"],
        "support_image_ids": [view["image_id"] for view in support_views],
        "reference_image_ids": [view["image_id"] for view in reference_views],
    }


def module_inner_lrs(settings: dict, controller: InnerLRController | None = None) -> tuple[dict[str, float], dict[str, str]]:
    if controller is not None:
        return controller.current()
    value = float(settings["inner_lr"])
    return {module: value for module in MODULES}, {module: "" for module in MODULES}


def inner_lr_manifest_fields(settings: dict) -> dict:
    """卡片版本要么是固定 inner_lr，要么是同一组 α 快照。两种定义不能混称同一版本。"""
    snapshot = settings.get("inner_lr_snapshot")
    if snapshot:
        return {
            "inner_lr_snapshot": {module: float(snapshot[module]) for module in MODULES},
            "inner_lr_source": "module_snapshot",
            "delta_definition": "delta = -alpha_m_snapshot * mean_support_grad; clip by A_m; PCA and clusters copied",
        }
    return {
        "inner_lr_snapshot": None,
        "inner_lr_source": "fixed_inner_lr",
        "delta_definition": "delta = -inner_lr * mean_support_grad; clip by A_m; PCA and clusters copied",
    }


def assert_compatible_inner_lr(bank: dict, snapshot: dict, *, strict: bool = True) -> None:
    """旧的固定 0.01 卡片不能和新的模块学习率快照宣称是同一版本。

    每轮开始写卡时 α 与卡片一致；轮内 α 仍会更新，最佳断点上的 α 可与该轮卡片有微小差别。
    留出加载传 strict=False，只核对同属可学习 α 体系。
    """
    manifest = bank.get("manifest") or {}
    recorded = manifest.get("inner_lr_snapshot")
    if manifest.get("inner_lr_source") != "module_snapshot" or not recorded:
        raise ValueError("固定学习率卡片不能与可学习 α 快照混用")
    if not snapshot:
        raise ValueError("缺少可学习 α 快照")
    if set(recorded) != set(MODULES) or set(snapshot) != set(MODULES):
        raise ValueError("α 快照模块不完整")
    if not strict:
        return
    for module in MODULES:
        if abs(float(recorded[module]) - float(snapshot[module])) > 1e-8:
            raise ValueError(f"{module} 的学习率快照和当前 α 不一致")


def apply_module_inner_step(detector, grads, alphas: dict[str, float], max_norm: float):
    from training.theta0 import _clip_grads

    grads = _clip_grads(grads, max_norm)
    trainable = [(name, parameter) for name, parameter in detector.named_parameters() if parameter.requires_grad]
    if len(trainable) != len(grads):
        raise AssertionError("内循环梯度数量和可训练参数不一致")
    with torch.no_grad():
        for (name, parameter), grad in zip(trainable, grads):
            owners = [label for label, prefixes in MODULE_PREFIXES.items() if name.startswith(prefixes)]
            if len(owners) != 1:
                raise AssertionError(f"参数没有唯一模块：{name}")
            parameter.add_(-float(alphas[owners[0]]) * grad)
    return grads


def retrieval_support_adapt(
    detector, support_records, device, settings: dict, alphas: dict[str, float], borrow_named: dict,
    layouts: dict | None = None,
    *,
    keep_state: bool = True,
) -> dict:
    """训练和留出共用的借用注入与 Support 一步。这里不读取 Query。

    keep_state=False 时不克隆整网参数。AP 探针只留下适应后的权重，避免 4GB 显卡上克隆触发访问冲突。
    """
    from training.theta0 import _add_named_delta, _mean_module_grads, split_parameter_delta

    if borrow_named:
        _add_named_delta(detector, borrow_named)
    borrowed_init = _parameter_snapshot(detector) if keep_state else None
    losses = []
    packed = None
    grads = None
    for _ in range(int(settings["inner_steps"])):
        loss, grads = _mean_module_grads(detector, support_records, device, settings)
        losses.append(float(loss))
        grads = apply_module_inner_step(detector, grads, alphas, float(settings["grad_clip_norm"]))
    if grads is None:
        raise AssertionError("Support 适应没有执行")
    if keep_state and layouts is not None:
        packed = {module: _pack_module_grad(detector, grads, module, layouts[module]) for module in MODULES}
    del grads
    detector.zero_grad(set_to_none=True)
    if not keep_state:
        return {"support_losses": losses}
    after = _parameter_snapshot(detector)
    return {
        "support_losses": losses,
        "support_grads": packed,
        "module_delta": split_parameter_delta(borrowed_init, after),
        "borrowed_init": borrowed_init,
        "after": after,
    }


def _cached_ap_evaluation() -> dict:
    """AP 评价配置只读一次。batch_size 固定为 1，避免 padding 改变候选。"""
    cached = getattr(_cached_ap_evaluation, "value", None)
    if cached is None:
        from common.io import load_config, named_config_path

        cached = dict(load_config(named_config_path("baseline.yaml"))["evaluation"])
        cached["batch_size"] = 1
        cached["prefetch_images"] = False
        _cached_ap_evaluation.value = cached
    return cached


def apply_local_classifier_(
    detector, prior: dict, local_records, device, settings: dict, phi, seed: int,
    *, query_records=None, update_phi: bool = False, defer_phi_step: bool = False,
    diagnose_margin: bool = False,
) -> dict:
    """先验 Class 卡加上之后，用同一批 Support+R 特征重解分类头。"""
    from training.coordinate_translate import translate_class_head_
    from training.theta0 import _add_named_delta

    if phi is None or not local_records:
        return {"applied": False, "reason": "missing"}
    if prior:
        _add_named_delta(detector, prior)
    return translate_class_head_(
        detector, local_records, device, float(settings["ignore_iou"]), phi,
        torch.Generator().manual_seed(int(seed)),
        query_records=query_records if update_phi else None,
        update_phi=bool(update_phi),
        defer_phi_step=bool(defer_phi_step),
        diagnose_margin=bool(diagnose_margin),
    )


def counterfactual_adapt_query_loss(
    detector,
    snapshot: dict,
    support_records,
    query_records,
    device,
    settings: dict,
    alphas: dict[str, float],
    borrow_named: dict,
    *,
    rng_cpu,
    rng_cuda,
    parts: tuple[str, ...] | None = None,
    local_records=None,
    translate_phi=None,
    translate_seed: int = 0,
):
    """反事实臂：恢复快照 → 注入 → Support 一步 → 可选坐标转换 → Query 损失。"""
    import gc

    from training.coordinate_translate import split_upstream_prior
    from training.theta0 import _add_named_delta, _mean_module_grads

    detector.load_state_dict(snapshot, strict=True)
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:
        torch.cuda.set_rng_state(rng_cuda, device)
    named = borrow_named
    prior = {}
    if local_records is not None:
        named, prior = split_upstream_prior(borrow_named)
    if named:
        _add_named_delta(detector, named)
    ran = False
    for _ in range(int(settings["inner_steps"])):
        loss, grads = _mean_module_grads(detector, support_records, device, settings)
        apply_module_inner_step(detector, grads, alphas, float(settings["grad_clip_norm"]))
        del loss, grads
        ran = True
    if not ran:
        raise AssertionError("Support 适应没有执行")
    if local_records is not None:
        apply_local_classifier_(
            detector, prior, local_records, device, settings, translate_phi, translate_seed,
        )
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:
        torch.cuda.set_rng_state(rng_cuda, device)
    value = mean_query_detection_loss(detector, query_records, device, settings, parts=parts)
    detector.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if parts:
        return float(value[0]), float(value[1])
    return float(value)


def _pack_module_grad(detector, grads: list[torch.Tensor], module: str, layout: list[dict]) -> torch.Tensor:
    trainable = [(name, parameter) for name, parameter in detector.named_parameters() if parameter.requires_grad]
    if len(trainable) != len(grads):
        raise AssertionError("Query 梯度和可训练参数数量不一致")
    prefixes = MODULE_PREFIXES[module]
    named = {}
    for (name, parameter), grad in zip(trainable, grads):
        if name.startswith(prefixes):
            named[name] = torch.zeros(parameter.shape) if grad is None else grad.detach().float().cpu()
    return pack_named(named, layout)


def module_leave_one_out_utilities(
    detector,
    snapshot: dict,
    plans: list[dict],
    support_records,
    query_records,
    device,
    settings: dict,
    alphas: dict[str, float],
    layouts: dict,
    loss_all: float,
    loo_modules: list[str],
    *,
    rng_cpu,
    rng_cuda,
    gate_parts: tuple[str, ...] | None = None,
    parts_modules: set[str] | frozenset[str] = frozenset(),
    loss_all_parts: float | None = None,
) -> tuple[dict[str, float], dict[str, str], dict[str, float], dict[str, float]]:
    """模块条件贡献。已注入：U_m=L_{-m}-L_all；未注入：U_m=L_all-L_{all+m}（add-one，供重开）。

    第三项 `loss_without_by_module`：该模块关闭时的 Query 损失，供 ρ/卡探针复用。
    第四项 `gate_utilities`：门控标签；parts_modules 内的模块用 gate_parts 分项损失算同一反事实差，
    其余模块等于总损失 U_m。
    """
    del layouts  # 反事实轻路径不打包梯度
    use_parts = bool(gate_parts) and loss_all_parts is not None
    utilities: dict[str, float] = {}
    gate_utilities: dict[str, float] = {}
    kinds: dict[str, str] = {}
    loss_without_by_module: dict[str, float] = {}
    by_module = {plan["module"]: plan for plan in plans}

    def _adapt_and_loss(borrow: dict, module: str) -> tuple[float, float | None]:
        if use_parts and module in parts_modules:
            total, part_sum = counterfactual_adapt_query_loss(
                detector, snapshot, support_records, query_records, device, settings, alphas, borrow,
                rng_cpu=rng_cpu, rng_cuda=rng_cuda, parts=gate_parts,
            )
            return float(total), float(part_sum)
        total = counterfactual_adapt_query_loss(
            detector, snapshot, support_records, query_records, device, settings, alphas, borrow,
            rng_cpu=rng_cpu, rng_cuda=rng_cuda,
        )
        return float(total), None

    for module in loo_modules:
        plan = by_module.get(module)
        if plan is None or not plan.get("valid"):
            utilities[module] = 0.0
            kinds[module] = "skip"
            continue
        if plan.get("inject"):
            borrow = {}
            for other in plans:
                if other["module"] == module or not other.get("inject"):
                    continue
                borrow.update(other["named"])
            loss_without, parts_without = _adapt_and_loss(borrow, module)
            loss_without_by_module[module] = float(loss_without)
            utilities[module] = float(loss_without - float(loss_all))
            gate_utilities[module] = (
                utilities[module] if parts_without is None
                else float(parts_without - float(loss_all_parts))
            )
            kinds[module] = "leave_one_out"
            continue
        # 未注入：正式臂已不含该模块，loss_all 即「无该模块」基线。
        loss_without_by_module[module] = float(loss_all)
        candidate = plan.get("candidate_named") or {}
        if not candidate:
            utilities[module] = 0.0
            kinds[module] = "closed_empty"
            continue
        borrow = {}
        for other in plans:
            if other.get("inject"):
                borrow.update(other["named"])
        borrow.update(candidate)
        loss_with, parts_with = _adapt_and_loss(borrow, module)
        utilities[module] = float(float(loss_all) - loss_with)
        gate_utilities[module] = (
            utilities[module] if parts_with is None
            else float(float(loss_all_parts) - parts_with)
        )
        kinds[module] = "add_one"
    detector.load_state_dict(snapshot, strict=True)
    return utilities, kinds, loss_without_by_module, gate_utilities


def module_rho_and_card_probes(
    detector,
    snapshot: dict,
    plans: list[dict],
    support_records,
    query_records,
    device,
    settings: dict,
    alphas: dict[str, float],
    layouts: dict,
    loo_modules: list[str],
    controller: GammaController,
    *,
    rng_cpu,
    rng_cuda,
    loss_without_by_module: dict[str, float] | None = None,
    goodness_fn=None,
) -> dict:
    """对 LOO 目标模块做同任务 ρ 配对 + 单卡/卡配对；相对「无该模块」算 Query 效用。"""
    by_module = {plan["module"]: plan for plan in plans}
    baselines = dict(loss_without_by_module or {})
    rho_probe = None
    card_probe = None
    shared_eps = float(getattr(controller.policy, "_probe_noise_eps", 0.0) or 0.0)
    deadzone_rel = float(getattr(controller.policy, "rho_deadzone_rel", 0.05) or 0.0)
    # 每模块单独交替探 ρ / 卡，避免和 LOO 轮换绑死（Backbone 总探 ρ、Roi 总探卡）。

    def _adapt_and_loss(borrow: dict) -> float:
        if goodness_fn is not None:
            return float(goodness_fn(borrow))
        return counterfactual_adapt_query_loss(
            detector, snapshot, support_records, query_records, device, settings, alphas, borrow,
            rng_cpu=rng_cpu, rng_cuda=rng_cuda,
        )

    def _utility(borrow: dict, baseline: float) -> float:
        measured = _adapt_and_loss(borrow)
        if goodness_fn is not None:
            return float(measured - baseline)
        return float(baseline - measured)

    def _pair_eps(utility_a: float, utility_b: float) -> float:
        nonlocal shared_eps
        scale = max(abs(float(utility_a)), abs(float(utility_b)), 1e-6)
        eps = max(float(shared_eps), float(deadzone_rel) * float(scale))
        shared_eps = 0.9 * float(shared_eps) + 0.1 * float(eps)
        controller.policy._probe_noise_eps = float(shared_eps)
        return float(eps)

    def _others_borrow(module: str) -> dict:
        borrow = {}
        for other in plans:
            if other["module"] == module or not other.get("inject"):
                continue
            borrow.update(other["named"])
        return borrow

    def _rho_named(module: str, rho_value: float, step: float, mix: torch.Tensor) -> dict | None:
        probe_flat = float(rho_value) * step * mix.detach().float().reshape(-1)
        if float(torch.linalg.vector_norm(probe_flat)) <= 1e-8:
            return None
        named = dict(_others_borrow(module))
        named.update(unpack_named(probe_flat, layouts[module]))
        return named

    def _card_named(module: str, rho_card: float, step: float, unit: torch.Tensor) -> dict | None:
        card_flat = float(rho_card) * step * unit.detach().float().reshape(-1)
        if float(torch.linalg.vector_norm(card_flat)) <= 1e-8:
            return None
        named = dict(_others_borrow(module))
        named.update(unpack_named(card_flat, layouts[module]))
        return named

    for module in loo_modules:
        plan = by_module.get(module)
        if plan is None or not plan.get("valid"):
            continue
        step = float(plan.get("support_step_l2") or 0.0)
        mix = plan.get("vector")
        if step <= 0.0 or not torch.is_tensor(mix):
            continue
        do_rho, do_card = controller.policy.next_probe_kinds(module)
        if module in baselines:
            loss_without = float(baselines[module])
        else:
            loss_without = _adapt_and_loss(_others_borrow(module))
            baselines[module] = float(loss_without)
        if do_rho and rho_probe is None:
            pair = controller.policy.next_rho_pair(module)
            if pair is not None:
                rho_a, rho_b = float(pair[0]), float(pair[1])
                if abs(rho_a - rho_b) <= 1e-12:
                    named = _rho_named(module, rho_a, step, mix)
                    if named is not None:
                        utility = _utility(named, loss_without)
                        rho_probe = {
                            "module": module, "pairwise": False,
                            "rho": float(rho_a), "utility": utility,
                        }
                else:
                    named_a = _rho_named(module, rho_a, step, mix)
                    named_b = _rho_named(module, rho_b, step, mix)
                    if named_a is not None and named_b is not None:
                        # 同 RNG 下重复评价 ε 恒为 0，只评两档；死区用相对阈值。
                        utility_a = _utility(named_a, loss_without)
                        utility_b = _utility(named_b, loss_without)
                        eps = _pair_eps(utility_a, utility_b)
                        delta = utility_a - utility_b
                        winner = None
                        if abs(delta) > eps:
                            winner = rho_a if delta > 0.0 else rho_b
                        rho_probe = {
                            "module": module,
                            "pairwise": True,
                            "rho_a": rho_a,
                            "rho_b": rho_b,
                            "utility_a": utility_a,
                            "utility_b": utility_b,
                            "eps": float(eps),
                            "delta_u": float(delta),
                            "winner": None if winner is None else float(winner),
                            "outside_deadzone": winner is not None,
                        }
        mask = plan.get("candidate_mask")
        units = plan.get("units")
        if do_card and card_probe is None and torch.is_tensor(mask) and torch.is_tensor(units):
            rho_card = float(plan["rho"].detach()) if torch.is_tensor(plan.get("rho")) else float(plan.get("rho") or 0.0)
            if rho_card <= 1e-8 and rho_probe is not None:
                if rho_probe.get("pairwise") and rho_probe.get("winner") is not None:
                    rho_card = float(rho_probe["winner"])
                elif rho_probe.get("pairwise"):
                    rho_card = 0.5 * (float(rho_probe["rho_a"]) + float(rho_probe["rho_b"]))
                else:
                    rho_card = float(rho_probe.get("rho") or 0.1)
            if rho_card <= 1e-8:
                mod_probes = controller.policy.rho_probes_for(module)
                rho_card = float(mod_probes[0]) if mod_probes else 0.1
            card_pair = controller.policy.next_card_probe_pair(mask)
            if card_pair is not None:
                index_a, index_b = int(card_pair[0]), int(card_pair[1])
                named_a = _card_named(module, rho_card, step, units[index_a])
                named_b = _card_named(module, rho_card, step, units[index_b])
                if named_a is not None and named_b is not None:
                    utility_a = _utility(named_a, loss_without)
                    utility_b = _utility(named_b, loss_without)
                    eps = _pair_eps(utility_a, utility_b)
                    card_probe = {
                        "module": module,
                        "pairwise": True,
                        "index_a": index_a,
                        "index_b": index_b,
                        "rho": float(rho_card),
                        "utility_a": utility_a,
                        "utility_b": utility_b,
                        "eps": float(eps),
                        "delta_u": float(utility_a - utility_b),
                        "outside_deadzone": abs(float(utility_a - utility_b)) > float(eps),
                    }
            else:
                card_index = controller.policy.next_card_probe_index(mask)
                if card_index is not None:
                    named = _card_named(module, rho_card, step, units[int(card_index)])
                    if named is not None:
                        card_probe = {
                            "module": module,
                            "pairwise": False,
                            "index": int(card_index),
                            "rho": float(rho_card),
                            "utility": _utility(named, loss_without),
                        }
        if (not do_rho or rho_probe is not None) and (not do_card or card_probe is not None):
            break
    detector.load_state_dict(snapshot, strict=True)
    return {"rho_probe": rho_probe, "card_probe": card_probe}


def retrieval_fomaml_step(
    detector, optimizer, support_records, query_records, episode: dict, bank: dict,
    controller: GammaController, device, settings: dict, *, allow_borrow: bool,
    inner_lr_controller: InnerLRController | None = None,
    theta0_state: dict | None = None, adapter=None, read_only_cache: bool = False, writable_cache=None,
    extra_caches=None, freeze_theta: bool = False,
) -> dict:
    """检索、临时注入、Support 一步；Query 反事实效用更新 ψ；未冻结时共享 θ 用借用臂梯度外更新。"""
    from time import perf_counter

    if adapter is None:
        raise ValueError("经验检索需要 Episode 适配器来读取正常参照和 Support")
    started = perf_counter()
    signature = task_signature(
        adapter, episode, bank, detector, device, settings, theta0_state, writable_cache, read_only_cache,
        extra_caches,
    )
    allowed = allowed_source_families(episode)
    excluded = excluded_experience_group(bank, str(episode["family_id"]))
    alphas, bound_before = module_inner_lrs(settings, inner_lr_controller)
    gate_grads = support_packed_grads(detector, support_records, device, settings, bank["layouts"])
    step_l2 = {
        module: float(alphas[module]) * float(torch.linalg.vector_norm(gate_grads[module].reshape(-1)))
        for module in MODULES
    }
    plans = plan_modules_in_graph_order(
        bank, signature["keys"], excluded, allowed, controller, allow_borrow, step_l2,
        support_grads=gate_grads,
    )
    controller.policy.last_policy_step = None
    skip_psi = (
        bool(allow_borrow)
        and (not bool(settings.get("v6_diagnose")))
        and int(settings.get("epoch") or 1) <= int(getattr(controller.policy, "phi_warmup_epochs", 0) or 0)
    )
    package_on = bool(getattr(controller.policy, "package_select_enabled", False)) and allow_borrow and not skip_psi
    package_choice = "none"
    package_logp = None
    package_names = ()
    package_available = {}
    if package_on:
        from training.bank_plan import apply_package_choice
        from training.transfer_policy import hard_package_choice, package_log_probs

        package_logp, package_names, package_available = package_log_probs(
            plans,
            slots=int(getattr(controller.policy, "package_select_slots", 2)),
            temperature=float(getattr(controller.policy, "card_temperature", 0.5)),
        )
        package_choice = hard_package_choice(package_logp, package_names, package_available)
        package_choice = apply_package_choice(
            plans, bank, package_choice,
            rho=float(getattr(controller.policy, "package_select_rho", 0.1)),
        )
    psi_gate = {
        plan["module"]: {
            "p_null": float(plan.get("null_probability") or 1.0),
            "z_hard": float(plan.get("z_hard") or 0.0),
            "inject": bool(plan.get("inject")),
            "valid": bool(plan.get("valid")),
            "prior_fixed": bool(plan.get("prior_fixed")),
            "locked": bool(plan.get("locked")),
            "empty": plan.get("utility_reject") == "empty",
        }
        for plan in plans
    }
    loo_modules: list[str] = []
    force_closed: list[str] = []
    if allow_borrow and not skip_psi and not package_on:
        loo_modules = controller.policy.next_loo_modules()
        prob = float(getattr(controller.policy, "force_close_prob", 0.0) or 0.0)
        to_close = []
        if prob > 0.0 and loo_modules:
            for module in loo_modules:
                if float(torch.rand(()).item()) < prob:
                    to_close.append(module)
        if to_close:
            force_closed = apply_force_close_and_replan(
                plans, to_close,
                bank=bank, keys=signature["keys"], excluded_group=excluded,
                allowed_families=allowed, controller=controller, allow_borrow=allow_borrow,
                step_l2=step_l2, support_grads=gate_grads,
            )
    retrieval_seconds = perf_counter() - started
    gate_borrow_by_support(plans, gate_grads)
    parts_gate_refused: list[str] = []
    if allow_borrow and not package_on:
        parts_gate_refused = support_parts_gate(
            detector, plans, support_records, controller, device, settings, bank["layouts"],
        )
    label_parts = dict(getattr(controller.policy, "fo_label_parts", {}) or {})
    gate_parts = tuple(sorted({name for parts in label_parts.values() for name in parts})) or None
    want_gate_parts = bool(allow_borrow and gate_parts and getattr(controller.policy, "exact_gate_enabled", False))
    snapshot = _state_snapshot(detector)
    before = _parameter_snapshot(detector)
    borrow = {}
    for plan in plans:
        if plan["inject"]:
            borrow.update(plan["named"])
    translate_on = bool(getattr(controller.policy, "translate_enabled", False))
    use_ap_labels = bool(getattr(controller.policy, "translate_ap_labels", False)) and allow_borrow
    local_records = list(signature["support_records"]) + list(signature.get("reference_records") or [])
    phi = getattr(controller.policy, "translate_phi", None)
    translate_seed = sum(ord(char) for char in str(episode.get("episode_id"))) % (2 ** 31)
    from training.coordinate_translate import split_upstream_prior

    upstream_borrow, class_prior = split_upstream_prior(borrow) if translate_on else (borrow, {})
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    inner_started = perf_counter()
    adapted = retrieval_support_adapt(
        detector, support_records, device, settings, alphas, upstream_borrow, bank["layouts"],
    )
    translate_info = None
    if translate_on:
        translate_info = apply_local_classifier_(
            detector, class_prior, local_records, device, settings, phi, translate_seed,
            query_records=query_records,
            update_phi=bool(getattr(controller.policy, "translate_learn_phi", False)),
            defer_phi_step=True,
            diagnose_margin=bool(settings.get("v6_diagnose")),
        )
    inner_seconds = perf_counter() - inner_started
    support_losses = adapted["support_losses"]
    module_delta = adapted["module_delta"]
    leak = _borrow_leak(before, adapted["after"], upstream_borrow, module_delta)
    if leak > 1e-5:
        raise AssertionError(f"本任务增量混入了借用参数，最大绝对差 {leak}")
    inner_change = max(float(value.abs().max()) for block in module_delta.values() for value in block.values())
    if inner_change <= 0:
        raise AssertionError("Support 适配没有更新检测器")
    outer_started = perf_counter()
    outer_parts = {"query_grad": 0.0, "null": 0.0, "loo": 0.0, "probes": 0.0, "sgd": 0.0}
    # 冻结 θ 且门控已改看 AP 时，不再为日志重跑 Query 检测损失。
    skip_detection_loss = bool(freeze_theta and use_ap_labels)
    part_t = perf_counter()
    loss_all_parts = None
    query_grads = None
    packed_query = None
    ap_full = None
    diagnose_replay = None
    phi_report = None
    if skip_detection_loss:
        from training.evaluation import evaluate_detector

        evaluation = _cached_ap_evaluation()
        detector.eval()
        metrics = evaluate_detector(detector, [episode], adapter, device, evaluation)
        product = f"{episode['dataset_id']}:{episode['product_id']}"
        ap_full = float(metrics["per_product"][product]["ap50"])
        loss_borrow = 0.0
        del metrics
    elif freeze_theta:
        if want_gate_parts:
            loss_borrow, loss_all_parts = mean_query_detection_loss(
                detector, query_records, device, settings, parts=gate_parts,
            )
            loss_borrow = float(loss_borrow)
            loss_all_parts = float(loss_all_parts)
        else:
            loss_borrow = float(mean_query_detection_loss(detector, query_records, device, settings))
    else:
        if want_gate_parts:
            query_loss, query_grads, packed_query, loss_all_parts = query_total_packed_grads(
                detector, query_records, device, settings, bank["layouts"], parts=gate_parts,
            )
        else:
            query_loss, query_grads, packed_query = query_total_packed_grads(
                detector, query_records, device, settings, bank["layouts"],
            )
        loss_borrow = float(query_loss.detach()) if torch.is_tensor(query_loss) else float(query_loss)
    outer_parts["query_grad"] = perf_counter() - part_t
    detector.load_state_dict(snapshot, strict=True)
    # 对照臂：相同 Support/Query/RNG，无借用；FO 开启时在 Null θ' 上再取 Query 打包梯度作稠密标签。
    part_t = perf_counter()
    if allow_borrow and not skip_detection_loss:
        loss_null = counterfactual_adapt_query_loss(
            detector, snapshot, support_records, query_records, device, settings, alphas, {},
            rng_cpu=rng_cpu, rng_cuda=rng_cuda,
            local_records=local_records if translate_on else None,
            translate_phi=phi,
            translate_seed=translate_seed,
        )
    else:
        # 不借，或冻结后已用 AP 监督：不再单独跑无借用损失臂。
        loss_null = loss_borrow
    fo_gate = None
    # 冻结 θ 时跳过 detector 级稠密 FO 反传：门控已由 exact_gate 接管，FO listwise 常与 AP 反号。
    run_dense_fo = (
        allow_borrow
        and (not freeze_theta)
        and bool(getattr(controller.policy, "fo_enabled", False))
    )
    if run_dense_fo:
        # counterfactual 结束后检测器仍在 Null 适应权重上，直接反传 Query。
        _fo_loss, _fo_grads, packed_null_query = query_total_packed_grads(
            detector, query_records, device, settings, bank["layouts"],
        )
        del _fo_loss, _fo_grads
        for plan in plans:
            mod_probes = controller.policy.rho_probes_for(plan["module"])
            rho_ref = float(mod_probes[0]) if mod_probes else 0.1
            attach_dense_first_order_labels([plan], packed_null_query, rho_ref=rho_ref)
        # Backbone 等：用分项梯度覆盖稠密标签，使 gate/listwise 对齐 AP 代理而非全损失。
        if label_parts:
            needed = {part for parts in label_parts.values() for part in parts}
            parts_grads = records_parts_packed_grads(
                detector, query_records, device, settings, bank["layouts"], sorted(needed),
            )
            for plan in plans:
                module = plan["module"]
                parts = label_parts.get(module)
                if not parts:
                    continue
                mod_probes = controller.policy.rho_probes_for(module)
                rho_ref = float(mod_probes[0]) if mod_probes else 0.1
                attach_dense_first_order_labels(
                    [plan], {module: parts_grads[module]}, rho_ref=rho_ref,
                )
                plan["fo_label_parts"] = list(parts)
            del parts_grads
        del packed_null_query
    outer_parts["null"] = perf_counter() - part_t
    utility = float(loss_null - loss_borrow)
    rho_probe = None
    card_probe = None
    package_probe = None
    package_aps: dict[str, float] = {}
    if package_on and use_ap_labels:
        from training.bank_plan import package_named_catalog, prior_named_from_plans
        from training.evaluation import evaluate_detector
        from training.transfer_policy import package_select_loss

        evaluation = _cached_ap_evaluation()
        product = f"{episode['dataset_id']}:{episode['product_id']}"
        class_only = prior_named_from_plans(plans) if translate_on else {}
        catalog = package_named_catalog(
            plans, bank,
            rho=float(getattr(controller.policy, "package_select_rho", 0.1)),
            slots=int(getattr(controller.policy, "package_select_slots", 2)),
        )

        def _goodness(named: dict) -> float:
            detector.load_state_dict(snapshot, strict=True)
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state(rng_cuda, device)
            upstream, prior = split_upstream_prior(named) if translate_on else (named, {})
            if translate_on and not prior and class_only:
                prior = class_only
            retrieval_support_adapt(
                detector, support_records, device, settings, alphas, upstream,
                keep_state=False,
            )
            if translate_on:
                apply_local_classifier_(
                    detector, prior, local_records, device, settings, phi, translate_seed,
                )
            detector.eval()
            metrics = evaluate_detector(detector, [episode], adapter, device, evaluation)
            score = float(metrics["per_product"][product]["ap50"])
            del metrics
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return score

        part_t = perf_counter()
        for name, upstream_named in catalog.items():
            payload = dict(upstream_named)
            if class_only:
                payload.update(class_only)
            package_aps[name] = float(_goodness(payload))
        outer_parts["loo"] = perf_counter() - part_t
        outer_parts["probes"] = 0.0
        module_utilities, loo_kinds, gate_utilities = {}, {}, {}
        if package_aps:
            none_ap = float(package_aps.get("none", ap_full if ap_full is not None else 0.0))
            chosen_ap = float(package_aps.get(package_choice, ap_full if ap_full is not None else none_ap))
            utility = float(chosen_ap - none_ap)
            if ap_full is None:
                ap_full = chosen_ap
        package_loss = None
        package_stats = {"skipped": "no_log_probs"}
        if package_logp is not None:
            package_loss, package_stats = package_select_loss(
                package_logp, package_names, package_available, package_aps,
                deadzone=float(getattr(controller.policy, "package_select_deadzone", 0.005)),
                loss_weight=float(getattr(controller.policy, "package_select_loss_weight", 1.0)),
                weight_mode=str(getattr(controller.policy, "package_select_weight_mode", "magnitude")),
                magnitude_cap=float(getattr(controller.policy, "package_select_magnitude_cap", 0.10)),
                magnitude_scale=float(getattr(controller.policy, "package_select_magnitude_scale", 0.02)),
            )
        package_probe = {
            "choice": package_choice,
            "target": package_stats.get("target"),
            "gap": package_stats.get("gap"),
            "weight": package_stats.get("weight"),
            "skipped": package_stats.get("skipped"),
            "aps": {name: float(value) for name, value in package_aps.items()},
            "available": dict(package_available),
        }
        if package_loss is not None:
            controller.policy.begin_policy_backward()
            controller.policy.finish_policy_backward(package_loss)
            package_probe["loss"] = float(package_loss.detach())
        else:
            package_probe["loss"] = None
        diagnose_replay = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elif allow_borrow and loo_modules and use_ap_labels:
        from training.coordinate_translate import goodness_module_utilities
        from training.evaluation import evaluate_detector

        evaluation = _cached_ap_evaluation()
        product = f"{episode['dataset_id']}:{episode['product_id']}"

        def _goodness(named: dict) -> float:
            detector.load_state_dict(snapshot, strict=True)
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state(rng_cuda, device)
            upstream, prior = split_upstream_prior(named)
            retrieval_support_adapt(
                detector, support_records, device, settings, alphas, upstream,
                keep_state=False,
            )
            apply_local_classifier_(
                detector, prior, local_records, device, settings, phi, translate_seed,
            )
            detector.eval()
            metrics = evaluate_detector(detector, [episode], adapter, device, evaluation)
            score = float(metrics["per_product"][product]["ap50"])
            del metrics
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return score

        part_t = perf_counter()
        module_utilities, loo_kinds, loo_baselines = goodness_module_utilities(
            plans, loo_modules, _goodness, full_value=ap_full,
        )
        gate_utilities = dict(module_utilities)
        outer_parts["loo"] = perf_counter() - part_t
        part_t = perf_counter()
        probes = module_rho_and_card_probes(
            detector, snapshot, plans, support_records, query_records, device, settings, alphas,
            bank["layouts"], loo_modules, controller, rng_cpu=rng_cpu, rng_cuda=rng_cuda,
            loss_without_by_module=loo_baselines, goodness_fn=_goodness,
        )
        outer_parts["probes"] = perf_counter() - part_t
        rho_probe = probes.get("rho_probe")
        card_probe = probes.get("card_probe")
        del loo_baselines, probes
        if skip_detection_loss and module_utilities:
            utility = float(sum(module_utilities.values()))
        if settings.get("v6_diagnose") and ap_full is not None:
            replay = _goodness(dict(borrow))
            swapped_a = _goodness({})
            swapped_b = _goodness(dict(borrow))
            seed_aps = []
            for offset in range(3):
                detector.load_state_dict(snapshot, strict=True)
                torch.manual_seed(int(translate_seed) + 7919 * (offset + 1))
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(int(translate_seed) + 7919 * (offset + 1))
                seeded_upstream, seeded_prior = split_upstream_prior(dict(borrow))
                retrieval_support_adapt(
                    detector, support_records, device, settings, alphas, seeded_upstream,
                    keep_state=False,
                )
                apply_local_classifier_(
                    detector, seeded_prior, local_records, device, settings, phi,
                    int(translate_seed) + offset,
                )
                detector.eval()
                seeded_metrics = evaluate_detector(detector, [episode], adapter, device, evaluation)
                seed_aps.append(float(seeded_metrics["per_product"][product]["ap50"]))
                del seeded_metrics
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state(rng_cuda, device)
            seed_mean = float(sum(seed_aps) / len(seed_aps))
            seed_std = 0.0
            if len(seed_aps) > 1:
                seed_std = float(
                    (sum((value - seed_mean) ** 2 for value in seed_aps) / (len(seed_aps) - 1)) ** 0.5
                )
            class_switch = []
            class_plan = next((plan for plan in plans if plan["module"] == "Class"), None)
            if class_plan is not None:
                from training.bank_storage import unpack_named

                prior_rho = float(getattr(controller.policy, "prior_rho", 0.1))
                class_step = float(class_plan.get("support_step_l2") or 1.0)
                for candidate in (class_plan.get("candidates") or [])[:2]:
                    vector = candidate["vector"] * (prior_rho * class_step)
                    named = unpack_named(vector, bank["layouts"]["Class"])
                    class_switch.append({
                        "sim": float(candidate.get("sim") or 0.0),
                        "ap50": float(_goodness(named)),
                    })
            diagnose_replay = {
                "ap_full": float(ap_full),
                "replay_full": float(replay),
                "replay_abs": abs(float(replay) - float(ap_full)),
                "order_a_then_full": float(swapped_b),
                "order_abs": abs(float(swapped_b) - float(replay)),
                "null_arm_ap50": float(swapped_a),
                "seed_aps": seed_aps,
                "seed_ap_std": seed_std,
                "seed_delta_vs_null": [float(value) - float(swapped_a) for value in seed_aps],
                "class_switch": class_switch,
                "class_ap_delta": (
                    None if len(class_switch) < 2 else float(class_switch[0]["ap50"]) - float(class_switch[1]["ap50"])
                ),
            }
        else:
            diagnose_replay = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elif allow_borrow and loo_modules:
        part_t = perf_counter()
        module_utilities, loo_kinds, loo_baselines, gate_utilities = module_leave_one_out_utilities(
            detector, snapshot, plans, support_records, query_records, device, settings, alphas,
            bank["layouts"], loss_borrow, loo_modules, rng_cpu=rng_cpu, rng_cuda=rng_cuda,
            gate_parts=gate_parts if want_gate_parts else None,
            parts_modules=frozenset(label_parts),
            loss_all_parts=loss_all_parts,
        )
        outer_parts["loo"] = perf_counter() - part_t
        part_t = perf_counter()
        probes = module_rho_and_card_probes(
            detector, snapshot, plans, support_records, query_records, device, settings, alphas,
            bank["layouts"], loo_modules, controller, rng_cpu=rng_cpu, rng_cuda=rng_cuda,
            loss_without_by_module=loo_baselines,
        )
        outer_parts["probes"] = perf_counter() - part_t
        rho_probe = probes.get("rho_probe")
        card_probe = probes.get("card_probe")
        del loo_baselines, probes
    else:
        module_utilities, loo_kinds, gate_utilities = {}, {}, {}
    if translate_info and translate_info.get("phi_pending") and phi is not None:
        from training.coordinate_translate import commit_phi_

        phi_report = commit_phi_(phi)
    detector.load_state_dict(snapshot, strict=True)
    restored, owner = _state_difference(detector, snapshot)
    if restored != 0.0:
        raise AssertionError(f"外更新前没有恢复到借用前的共享参数：{owner} {restored}")
    part_t = perf_counter()
    if freeze_theta:
        grad_norm = 0.0
        outer_change = 0.0
        updated = before
    else:
        optimizer.zero_grad(set_to_none=True)
        trainable = [parameter for parameter in detector.parameters() if parameter.requires_grad]
        if len(trainable) != len(query_grads):
            raise AssertionError("Query 梯度和共享可训练参数数量不一致")
        for parameter, grad in zip(trainable, query_grads):
            parameter.grad = grad
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable, float(settings["grad_clip_norm"]), error_if_nonfinite=True,
        ).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updated = _parameter_snapshot(detector)
        outer_change = max(float((updated[name] - before[name]).abs().max()) for name in before)
        if grad_norm <= 0 or outer_change <= 0:
            raise AssertionError("Query 外循环没有更新共享检测器")
    outer_parts["sgd"] = perf_counter() - part_t
    outer_seconds = perf_counter() - outer_started
    ap_targets = None
    step_id = int(getattr(controller.policy, "_loo_cursor", 0))
    every = int(controller.policy.ap_utility_every_n_steps)
    if controller.policy.ap_utility_enabled and every > 0 and adapter is not None and (step_id % every == 0):
        from training.evaluation import evaluate_detector
        eval_cfg = {
            "iou_thresholds": list(settings.get("eval_iou_thresholds") or [0.5, 0.75]),
            "working_iou": float(settings.get("working_iou", 0.5)),
            "ignore_iou": float(settings["ignore_iou"]),
            "score_threshold": float(settings.get("score_threshold", 0.05)),
            "batch_size": 1,
            "prefetch_images": False,
        }
        detector.load_state_dict(snapshot, strict=True)
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state(rng_cuda, device)
        retrieval_support_adapt(
            detector, support_records, device, settings, alphas,
            {k: v for plan in plans if plan.get("inject") for k, v in plan["named"].items()},
            keep_state=False,
        )
        borrow_ap = evaluate_detector(detector, [episode], adapter, device, eval_cfg)
        detector.load_state_dict(snapshot, strict=True)
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state(rng_cuda, device)
        retrieval_support_adapt(
            detector, support_records, device, settings, alphas, {}, keep_state=False,
        )
        null_ap = evaluate_detector(detector, [episode], adapter, device, eval_cfg)
        detector.load_state_dict(snapshot, strict=True)
        ap_targets = {
            "ap50": float(borrow_ap["product_macro"]["ap50"]) - float(null_ap["product_macro"]["ap50"]),
            "ap75": (
                None if borrow_ap["product_macro"].get("ap75") is None or null_ap["product_macro"].get("ap75") is None
                else float(borrow_ap["product_macro"]["ap75"]) - float(null_ap["product_macro"]["ap75"])
            ),
        }
        for name, parameter in detector.named_parameters():
            parameter.data.copy_(updated[name].to(device=parameter.device, dtype=parameter.dtype))
    if allow_borrow and bool(getattr(controller.policy, "fo_enabled", False)):
        from training.transfer_policy import first_order_gate_report

        fo_gate = first_order_gate_report(
            plans, module_utilities,
            corr_min_cards=int(getattr(controller.policy, "fo_corr_min_cards", 3)),
        )
    if package_on:
        proxy = {
            "loss": 0.0 if package_probe is None or package_probe.get("loss") is None else float(package_probe["loss"]),
            "module_utilities": {},
            "dots": {module: 0.0 for module in MODULES},
            "gain_grads": {module: 0.0 for module in MODULES},
            "ap_loss": None,
            "ap_prediction": None,
            "sign_agreement": None,
            "rho_probe": None,
            "card_probe": None,
            "package_probe": package_probe,
            "fo_gate": fo_gate,
            "fo_card_loss": None,
            "fo_gate_loss": None,
            "exact_gate_loss": None,
            "exact_gate_stats": {
                module: {"positive": 0, "negative": 0, "deadzone": 0, "skipped": 0}
                for module in MODULES
            },
            "gate_pairs": [],
            "loss_grad_norms": {},
        }
    elif allow_borrow and (
        module_utilities or rho_probe or card_probe or ap_targets is not None
        or (fo_gate is not None and bool(getattr(controller.policy, "fo_supervise", False)))
    ):
        proxy = apply_counterfactual_policy(
            controller, plans, module_utilities, ap_targets=ap_targets,
            rho_probe=rho_probe, card_probe=card_probe, task_utility=utility,
            fo_gate=fo_gate, gate_utilities=gate_utilities,
        )
        if module_utilities and not bool(getattr(controller.policy, "neutral_bank_features", False)):
            update_module_contributions(bank, module_utilities, plans)
        if bool(getattr(controller.policy, "card_utility_credit", True)):
            credit_card_utilities(bank, plans, gate_utilities, card_probe)
    else:
        proxy = {
            "loss": 0.0,
            "module_utilities": {},
            "dots": {module: 0.0 for module in MODULES},
            "gain_grads": {module: 0.0 for module in MODULES},
            "ap_loss": None,
            "ap_prediction": None,
            "sign_agreement": None,
            "rho_probe": None,
            "card_probe": None,
            "fo_gate": fo_gate,
            "fo_card_loss": None,
            "fo_gate_loss": None,
            "exact_gate_loss": None,
            "exact_gate_stats": {
                module: {"positive": 0, "negative": 0, "deadzone": 0, "skipped": 0}
                for module in MODULES
            },
        }
    alpha_report = None
    if inner_lr_controller is not None and not freeze_theta and packed_query is not None:
        alpha_report = apply_alpha_proxy(inner_lr_controller, adapted["support_grads"], packed_query)
    borrow_applied = any(bool(plan["inject"]) for plan in plans)
    detector.eval()
    choices = {}
    weights = {}
    borrow_l2 = {}
    for plan in plans:
        total = 0.0
        for value in plan["named"].values():
            total += float(torch.sum(value.detach().float() ** 2))
        borrow_l2[plan["module"]] = total ** 0.5
    from training.transfer_policy import autonomous_module_choice

    for plan in plans:
        module = plan["module"]
        choices[module] = autonomous_module_choice(psi_gate.get(module) or {}, allow_borrow=bool(allow_borrow))
        weights[module] = float(plan["rho"].detach()) * float(plan.get("z_hard") or 0.0)
    del before, adapted, query_grads, packed_query
    return {
        "support_losses": support_losses,
        "query_detection_loss": loss_borrow,
        "query_ap50": ap_full,
        "translate": translate_info,
        "phi_update": phi_report,
        "diagnose_replay": diagnose_replay,
        "query_loss_borrow": loss_borrow,
        "query_loss_null": loss_null,
        "counterfactual_utility": utility,
        "module_utilities": module_utilities,
        "gate_utilities": gate_utilities,
        "exact_gate_loss": proxy.get("exact_gate_loss"),
        "exact_gate_stats": proxy.get("exact_gate_stats"),
        "gate_pairs": proxy.get("gate_pairs") or [],
        "loss_grad_norms": proxy.get("loss_grad_norms") or {},
        "phi_warmup": bool(skip_psi),
        "loo_modules": list(loo_modules),
        "loo_kinds": loo_kinds,
        "force_closed": list(force_closed),
        "parts_gate_refused": list(parts_gate_refused),
        "rho_probe": rho_probe,
        "card_probe": card_probe,
        "package_probe": package_probe,
        "package_choice": package_choice if package_on else None,
        "sign_agreement": proxy.get("sign_agreement"),
        "fo_gate": proxy.get("fo_gate") if proxy.get("fo_gate") is not None else fo_gate,
        "fo_card_loss": proxy.get("fo_card_loss"),
        "fo_gate_loss": proxy.get("fo_gate_loss"),
        "ap_targets": ap_targets,
        "inner_max_weight_change": inner_change,
        "outer_max_weight_change": outer_change,
        "query_grad_norm": grad_norm,
        "module_delta": module_delta,
        "inner_seconds": inner_seconds,
        "outer_seconds": outer_seconds,
        "outer_parts": {key: float(value) for key, value in outer_parts.items()},
        "retrieval_seconds": retrieval_seconds,
        "module_choices": choices,
        "psi_gate": psi_gate,
        "null_probability": {module: float(row["p_null"]) for module, row in psi_gate.items()},
        "policy_step": (
            None if getattr(controller.policy, "last_policy_step", None) is None else {
                **controller.policy.last_policy_step,
                "p_null": {module: float(row["p_null"]) for module, row in psi_gate.items()},
            }
        ),
        "reuse_weights": weights,
        "allow_borrow": bool(allow_borrow),
        "injected": {plan["module"]: bool(plan["inject"]) for plan in plans},
        "source_groups": {plan["module"]: list(plan["source_groups"]) for plan in plans},
        "sim_max": {plan["module"]: float(plan["sim_max"]) for plan in plans},
        "proxy_dots": proxy["dots"],
        "gain_grads": proxy["gain_grads"],
        "proxy_loss": proxy["loss"],
        "restore_max_abs": restored,
        "borrow_leak_max_abs": leak,
        "borrow_l2": borrow_l2,
        "gamma": weights,
        "module_utility": module_utility_report(plans, alphas),
        "borrow_applied": borrow_applied,
        "gamma_proxy_meaning": "query_counterfactual_utility",
        "inner_lr_before": alphas,
        "inner_lr_after": None if alpha_report is None else alpha_report["values"],
        "inner_lr_bound_hits": bound_before if alpha_report is None else alpha_report["bound_hits"],
        "alpha_dots": None if alpha_report is None else alpha_report["dots"],
    }


def retrieval_holdout_pair(
    detector, support_records, episode: dict, bank: dict, keys: dict, gamma: GammaController,
    alpha: InnerLRController, device, settings: dict,
) -> dict:
    """同一 Support 上比较无借用 A 和检索借用 B。α 与决策网络冻结，并且这里不读取 Query。"""
    before_alpha = {module: float(alpha.raw[module].detach()) for module in MODULES}
    before_policy = {name: float(param.detach().sum()) for name, param in gamma.policy.policy.named_parameters()}
    values, _hits = alpha.current()
    support_grads = support_packed_grads(detector, support_records, device, settings, bank["layouts"])
    step_l2 = {
        module: float(values[module]) * float(torch.linalg.vector_norm(support_grads[module].reshape(-1)))
        for module in MODULES
    }
    plans = holdout_borrow_plan(
        bank, episode, keys, gamma, support_records, step_l2=step_l2, support_grads=support_grads,
    )
    snapshot = _state_snapshot(detector)
    retrieval_support_adapt(detector, support_records, device, settings, values, {})
    detector.load_state_dict(snapshot, strict=True)
    borrow = {}
    for plan in plans:
        if plan["inject"]:
            borrow.update(plan["named"])
    retrieval_support_adapt(detector, support_records, device, settings, values, borrow)
    detector.load_state_dict(snapshot, strict=True)
    after_alpha = {module: float(alpha.raw[module].detach()) for module in MODULES}
    after_policy = {name: float(param.detach().sum()) for name, param in gamma.policy.policy.named_parameters()}
    if after_alpha != before_alpha or after_policy != before_policy:
        raise AssertionError("留出适应改动了冻结的 α 或 γ")
    return {
        "adapt": "retrieval_support_adapt",
        "query_used_for_selection": False,
        "alpha_frozen": True,
        "gamma_frozen": True,
        "arm_a_injected": False,
        "arm_b_injected": {plan["module"]: bool(plan["inject"]) for plan in plans},
    }


def frozen_retrieval_structure(bank: dict) -> dict:
    """沿用投影、簇中心和簇分配。有效任务数按清单原样记录，不复制任务去补齐 M。"""
    assignments = []
    seen = set()
    for row in bank["assignments"]:
        task_id = str(row["task_id"])
        if task_id in seen:
            raise AssertionError(f"经验任务重复，不能把同一条 Episode 复制成多个任务：{task_id}")
        seen.add(task_id)
        assignments.append({
            "task_id": task_id,
            "family_id": str(row["family_id"]),
            "group": int(row["group"]),
            "cluster": {name: int(row["cluster"][name]) for name in _KEY_NAMES},
            "seed": int(row["seed"]),
            "support_image_ids": list(row.get("support_image_ids") or []),
            "reference_group_ids": list(row.get("reference_group_ids") or []),
            "support_group_ids": list(row.get("support_group_ids") or []),
            "reference_image_ids": list(row.get("reference_image_ids") or []),
        })
    if len(assignments) < 1:
        raise ValueError("经验库没有可刷新的任务")
    requested = int((bank.get("manifest") or {}).get("requested_tasks_per_family") or 0)
    return {
        "pca": bank["pca"],
        "centers": bank["centers"],
        "center_valid": bank["center_valid"],
        "groups": {str(family): int(group) for family, group in bank["groups"].items()},
        "assignments": assignments,
        "layouts": bank["layouts"],
        "effective_tasks": len(assignments),
        "requested_tasks_per_family": requested,
        "experience_groups": int(bank["experience_groups"]),
    }


def _saved_near_duplicates(bank: dict, source_dir) -> list[dict]:
    from pathlib import Path

    from common.io import read_csv

    if bank.get("near_duplicates"):
        return list(bank["near_duplicates"])
    path = Path(source_dir) / "near_duplicate_candidates.csv"
    if not path.is_file():
        return []
    return read_csv(path)


def refresh_deltas_complete(output_dir, assignments: list[dict]) -> bool:
    """经验库刷新目录是否已写齐全部任务增量，可跳过重算直接拼卡。"""
    from pathlib import Path

    delta_dir = Path(output_dir) / "task_deltas"
    if not delta_dir.is_dir():
        return False
    for row in assignments:
        if not (delta_dir / f"{row['task_id'].replace(':', '_')}.pt").is_file():
            return False
    return True


def _discard_task_deltas(directory) -> None:
    """卡片和索引核对通过后删掉全量任务差。检索只读卡片，下一轮会按新的 θ 重算。"""
    import shutil
    from pathlib import Path

    delta_dir = Path(directory) / "task_deltas"
    if not delta_dir.is_dir():
        return
    shutil.rmtree(delta_dir)
    print(f"经验库已删除拼卡后的全量任务差：{delta_dir}", flush=True)


def refresh_experience_cards(
    source_dir, detector, output_dir, adapter, episodes, device, settings: dict, *, resume_deltas: bool = False,
) -> dict:
    """用当前共享参数重算全部卡片。投影、簇中心和簇分配保持原样。"""
    from pathlib import Path

    from training.retrieval_memory import median_anchor, select_keep_ratio

    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    bank = load_experience_bank(source_dir)
    structure = frozen_retrieval_structure(bank)
    by_id = {episode["episode_id"]: episode for episode in episodes}
    snapshot = _state_snapshot(detector)
    theta_hash = _state_sha256(snapshot)
    started = perf_counter()
    delta_dir = output_dir / "task_deltas"
    resume_ready = resume_deltas and refresh_deltas_complete(output_dir, structure["assignments"])
    if output_dir.exists() and any(output_dir.iterdir()) and not resume_ready:
        raise FileExistsError(f"经验库版本目录已存在：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    delta_dir.mkdir(exist_ok=True)
    refreshed = []
    if resume_ready:
        print(
            f"经验库刷新续跑：复用已有 {len(structure['assignments'])} 个任务增量，跳过重算",
            flush=True,
        )
        for row in structure["assignments"]:
            safe_name = row["task_id"].replace(":", "_") + ".pt"
            payload = load_checkpoint(delta_dir / safe_name)
            if payload["theta_sha256"] != theta_hash:
                raise AssertionError(f"续跑增量与当前 θ 不一致：{row['task_id']}")
            if payload.get("task_id") not in (None, row["task_id"]):
                raise AssertionError(f"续跑增量任务编号不匹配：{row['task_id']}")
            refreshed.append({
                **row,
                "loss": float(payload["loss"]),
                "norms": {module: float(payload["norms"][module]) for module in MODULES},
                "delta_file": f"task_deltas/{safe_name}",
                "support_image_ids": list(row.get("support_image_ids") or []),
            })
            del payload
            gc.collect()
    else:
        total = len(structure["assignments"])
        for index, row in enumerate(structure["assignments"], start=1):
            episode = by_id.get(row["task_id"])
            if episode is None:
                raise KeyError(f"刷新卡片时找不到原任务：{row['task_id']}")
            query_ids = {
                image_id
                for role in ("query_defect", "query_normal")
                for unit in episode[role]
                for image_id in unit["image_ids"]
            }
            records = adapter.build_episode_records(episode, roles=("support",))
            roles = {record["split_role"] for record in records}
            if roles - {"SUPPORT"}:
                raise AssertionError(f"刷新卡片读取了 Support 以外的角色：{sorted(roles)}")
            if any(record["image_id"] in query_ids for record in records):
                raise AssertionError(f"刷新卡片混入 Query 图像：{episode['episode_id']}")
            support = limit_role_views(records, int(settings["views_per_group"]))
            chosen = [record["image_id"] for record in support]
            if row["support_image_ids"] and set(chosen) != set(row["support_image_ids"]):
                raise AssertionError(f"刷新卡片的 Support 视角和原任务不一致：{row['task_id']}")
            seed = int(row["seed"])
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            print(f"经验库刷新增量 {index}/{total} task={row['task_id']}", flush=True)
            loss, deltas = _support_deltas(detector, support, device, settings)
            difference, owner = _state_difference(detector, snapshot)
            if difference != 0.0:
                raise AssertionError(f"刷新卡片改变了共享参数：{owner} {difference}")
            packed = {module: pack_named(deltas[module], structure["layouts"][module]) for module in MODULES}
            norms = {module: float(torch.linalg.vector_norm(packed[module])) for module in MODULES}
            safe_name = row["task_id"].replace(":", "_") + ".pt"
            save_checkpoint(delta_dir / safe_name, {
                "theta_sha256": theta_hash, "task_id": row["task_id"], "loss": loss, "norms": norms, "delta": packed,
            })
            refreshed.append({
                **row, "loss": loss, "norms": norms, "delta_file": f"task_deltas/{safe_name}",
                "support_image_ids": chosen,
            })
            del deltas, packed
            gc.collect()
    if [item["cluster"] for item in refreshed] != [item["cluster"] for item in structure["assignments"]]:
        raise AssertionError("刷新卡片改变了簇分配")
    by_family: dict[str, list] = {}
    for item in refreshed:
        by_family.setdefault(item["family_id"], []).append(item)
    family_norms = {module: [] for module in MODULES}
    for members in by_family.values():
        for module in MODULES:
            family_norms[module].append(torch.tensor([member["norms"][module] for member in members]))
    anchors = {module: median_anchor(family_norms[module]).float() for module in MODULES}
    keep_ratio = {module: float(bank["next_keep_ratio"][module]) for module in MODULES}
    config = load_retrieval_config()
    sketches = {module: {float(ratio): [] for ratio in config["trim_ratios"]} for module in MODULES}
    sketch_indices = {
        module: layered_sketch_indices(structure["layouts"][module], int(config["trim_sketch_dim"]), int(config["cluster_seed"]) + 17 + offset)
        for offset, module in enumerate(MODULES)
    }

    def load_packed(task_id: str) -> dict[str, torch.Tensor]:
        payload = load_checkpoint(delta_dir / f"{task_id.replace(':', '_')}.pt")
        if payload["theta_sha256"] != theta_hash:
            raise AssertionError("刷新后的任务梯度不是当前 θ 的快照")
        return payload["delta"]

    print(f"经验库刷新草图校准 tasks={len(refreshed)}", flush=True)
    for index, item in enumerate(refreshed, start=1):
        loaded_delta = load_packed(item["task_id"])
        for module in MODULES:
            clipped = clip_packed(loaded_delta[module], anchors[module])
            for ratio in config["trim_ratios"]:
                sketches[module][float(ratio)].append((
                    item["cluster"][KEY_FOR_MODULE[module]], item["group"],
                    sketch_packed(clipped, structure["layouts"][module], sketch_indices[module], float(ratio)),
                ))
            del clipped
        del loaded_delta
        if index == 1 or index == len(refreshed) or index % 5 == 0:
            print(f"经验库刷新草图 {index}/{len(refreshed)}", flush=True)
        gc.collect()
    calibration = {}
    next_keep = {}
    for module in MODULES:
        bins_by_ratio = {}
        for ratio, rows in sketches[module].items():
            bins: dict[tuple, list] = {}
            for cluster, group, vector in rows:
                bins.setdefault((cluster, group), []).append(vector)
            bins_by_ratio[float(ratio)] = [torch.stack(members) for members in bins.values()]
        choice = select_keep_ratio(
            bins_by_ratio, int(config["trim_calibration_min_members"]), int(config["trim_splits"]), 1.0,
        )
        calibration[module] = {
            "keep_ratio": float(choice["keep_ratio"]),
            "calibrated": bool(choice["calibrated"]),
            "scores": [
                {
                    "ratio": float(score["ratio"]), "bins": int(score["bins"]),
                    "score": -1.0 if score["score"] is None else float(score["score"]),
                    "score_missing": score["score"] is None,
                }
                for score in choice["scores"]
            ],
        }
        next_keep[module] = float(choice["keep_ratio"])
    del sketches
    gc.collect()
    cards_dir = output_dir / "cards"
    if cards_dir.exists():
        for path in cards_dir.glob("*.pt"):
            path.unlink()
    card_rows = []

    def on_card(key, entry):
        module, cluster, group = key
        card_rows.append(_persist_card_file(cards_dir, module, cluster, group, entry))
        entry["unit"] = torch.empty(0)
        entry["card"] = torch.empty(0)
        gc.collect()

    print(f"经验库刷新拼卡 keep={keep_ratio}", flush=True)
    for item in refreshed:
        item["theta_sha256"] = theta_hash
        item["theta_hash"] = theta_hash
        item["theta_version"] = theta_hash
    cards = assemble_group_cards(
        refreshed, load_packed, structure["layouts"], anchors, keep_ratio, int(config["min_members_for_ties"]),
        on_card=on_card,
    )
    caches = _cache_directories(bank)
    manifest = json.loads(json.dumps({
        **bank["manifest"],
        "theta_sha256": theta_hash,
        "requested_tasks_per_family": structure["requested_tasks_per_family"],
        "effective_tasks": structure["effective_tasks"],
        "assignments": refreshed,
        "refresh_parent": str(source_dir),
        "feature_cache_dirs": [str(path) for path in caches if path.is_dir()],
        **inner_lr_manifest_fields(settings),
    }))
    refreshed_bank = {
        "manifest": manifest,
        "near_duplicates": _saved_near_duplicates(bank, source_dir),
        "theta0_sha256": bank["theta0_sha256"],
        "theta_sha256": theta_hash,
        "preprocess_sha256": bank["preprocess_sha256"],
        "split_sha256": bank["split_sha256"],
        "experience_groups": structure["experience_groups"],
        "clusters_requested": int(bank["clusters_requested"]),
        "top_mass_threshold": float(bank["top_mass_threshold"]),
        "max_top_k": int(bank["max_top_k"]),
        "temperature": float(bank["temperature"]),
        "groups": structure["groups"],
        "layouts": structure["layouts"],
        "pca": structure["pca"],
        "centers": structure["centers"],
        "center_valid": structure["center_valid"],
        "anchors": {module: float(anchors[module]) for module in MODULES},
        "keep_ratio": keep_ratio,
        "next_keep_ratio": next_keep,
        "trim_calibration": calibration,
        "signatures": bank["signatures"],
        "assignments": refreshed,
        "cards_memory": cards,
    }
    save_experience_bank(output_dir, refreshed_bank, card_rows=card_rows)
    loaded = load_experience_bank(output_dir, theta_hash)
    if loaded["assignments"] != refreshed_bank["assignments"]:
        raise AssertionError("落盘后的任务清单和刷新结果不一致")
    for name in _KEY_NAMES:
        if not torch.equal(loaded["centers"][name], bank["centers"][name]):
            raise AssertionError(f"刷新后的 {name} 簇中心发生了变化")
        if not torch.equal(loaded["pca"][name]["components"], bank["pca"][name]["components"]):
            raise AssertionError(f"刷新后的 {name} 投影发生了变化")
    final_difference, final_owner = _state_difference(detector, snapshot)
    if final_difference != 0.0 or _state_sha256(_state_snapshot(detector)) != theta_hash:
        raise AssertionError(f"刷新结束时共享参数已变化：{final_owner} {final_difference}")
    _discard_task_deltas(output_dir)
    return {
        "run_dir": str(output_dir),
        "theta_sha256": theta_hash,
        "effective_tasks": structure["effective_tasks"],
        "requested_tasks_per_family": structure["requested_tasks_per_family"],
        "assignments_unchanged": True,
        "pca_unchanged": True,
        "centers_unchanged": True,
        "resumed_deltas": bool(resume_ready),
        "seconds": perf_counter() - started,
        "disk_bytes": _directory_bytes(output_dir),
    }


