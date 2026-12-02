"""条件化迁移 v5.3：Support 对齐特征、一阶稠密标签闸门、硬 z / LOO / force-close。"""

from __future__ import annotations

import unittest

import torch

from training.experience_bank import (
    GammaController, apply_counterfactual_policy, apply_force_close_and_replan, force_close_plan,
    plan_module_borrow, plan_modules_in_graph_order, update_module_contributions,
)
from training.retrieval_memory import MODULES
from training.transfer_policy import (
    ALIGN_FEATURE_DIM, PACKAGE_NAMES, POLICY_KIND, UPSTREAM_OF, ApUtilityHead, card_pair_policy_loss,
    card_probe_policy_loss, card_support_align_features, counterfactual_policy_loss, decide_inject,
    encode_upstream_state, first_order_card_listwise_loss, first_order_gate_loss,
    first_order_gate_report, hard_borrow_gate, hard_package_choice, mix_cards_from_logits,
    null_sign_policy_loss, package_availability, package_log_probs, package_select_loss,
    plan_decision_features, rho_pair_policy_loss, rho_probe_policy_loss, risk_constrained_score,
    smooth_utility_features, utility_ap_sign_agreement,
)


def _bank():
    layout = [{"name": "backbone.weight", "shape": [4], "offset": 0, "numel": 4}]
    unit = torch.tensor([0.0, 3.0, 0.0, 4.0])
    unit = unit / unit.norm()
    card = {
        "unit": unit, "valid": True, "low_sample": True, "coherence": 1.0,
        "member_count": 1, "families": ["mvtec:bottle"], "task_ids": ["a"],
        "utility": {"mean": 0.8, "ema": 0.8, "variance": 0.2, "count": 20, "neg_rate": 0.1},
    }
    return {
        "manifest": {"fold_id": 0, "requested_tasks_per_family": 8, "tasks": ["a"]},
        "near_duplicates": [],
        "theta0_sha256": "theta0",
        "theta_sha256": "theta",
        "preprocess_sha256": "prep",
        "split_sha256": "split",
        "experience_groups": 2,
        "clusters_requested": 2,
        "top_mass_threshold": 0.8,
        "max_top_k": 4,
        "temperature": 1.0,
        "groups": {"mvtec:bottle": 0, "mvtec:cable": 1},
        "layouts": {module: list(layout) for module in MODULES},
        "pca": {
            name: {"mean": torch.zeros(4), "components": torch.eye(4), "singular_values": torch.ones(4)}
            for name in ("Appearance", "Morphology", "Difference")
        },
        "centers": {
            name: torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
            for name in ("Appearance", "Morphology", "Difference")
        },
        "center_valid": {name: torch.tensor([True, True]) for name in ("Appearance", "Morphology", "Difference")},
        "anchors": {module: 1.0 for module in MODULES},
        "keep_ratio": {module: 1.0 for module in MODULES},
        "next_keep_ratio": {module: 1.0 for module in MODULES},
        "trim_calibration": {},
        "signatures": {name: torch.zeros(1, 4) for name in ("Appearance", "Morphology", "Difference")},
        "assignments": [],
        "cards_memory": {(module, 0, 0): dict(card) for module in MODULES},
        "card_index": {
            f"{module}/0/0": {
                "module": module, "cluster": 0, "group": 0, "valid": True,
                "utility": dict(card["utility"]), "compatibility": {},
                "families": ["mvtec:bottle"], "member_count": 1,
            }
            for module in MODULES
        },
        "directory": "synthetic",
    }


def _pad_inputs(controller, *, task_key, module="Backbone", upstream=None):
    k = controller.policy.max_candidates
    sims = torch.tensor([0.9] + [0.0] * (k - 1), dtype=torch.float32)
    norms = torch.tensor([1.0] + [0.0] * (k - 1), dtype=torch.float32)
    diffs = torch.tensor([0.1] + [1.0] * (k - 1), dtype=torch.float32)
    utils = torch.zeros(k, 4)
    utils[0] = torch.tensor([0.5, 0.2, 1.0, 0.1])
    mask = torch.tensor([True] + [False] * (k - 1))
    if upstream is None:
        upstream = torch.zeros(controller.policy.policy.upstream_dim)
    return controller.policy.policy(
        task_key, sims, norms, diffs, utils, module, mask, upstream,
    )


class TransferPolicyTest(unittest.TestCase):
    def test_policy_kind_rejects_old(self):
        from training.transfer_policy import COMPATIBLE_POLICY_KINDS

        self.assertEqual(POLICY_KIND, "conditional_transfer_v6")
        self.assertEqual(COMPATIBLE_POLICY_KINDS, frozenset({"conditional_transfer_v6"}))
        controller = GammaController()
        self.assertEqual(controller.state_dict()["kind"], POLICY_KIND)
        with self.assertRaises(ValueError):
            controller.load_state_dict({"kind": "conditional_transfer_v52", "policy_state": {}})

    def test_hard_gate_zero_inject(self):
        z_ste, z_hard, p_null = hard_borrow_gate(torch.tensor(8.0), threshold=0.5)
        self.assertGreater(float(p_null), 0.9)
        self.assertEqual(float(z_hard), 0.0)
        self.assertEqual(float(z_ste), 0.0)
        self.assertFalse(
            decide_inject(
                allow_borrow=True, retrieved_valid=True, z_hard=float(z_hard),
                applied_l2=0.0, step=1.0,
            )
        )

    def test_hard_gate_ste_has_grad(self):
        logit = torch.tensor(0.0, requires_grad=True)
        z_ste, _, _ = hard_borrow_gate(logit, threshold=0.5)
        (z_ste * 2.0).backward()
        self.assertIsNotNone(logit.grad)

    def test_closed_gate_moves_only_through_exact_gate(self):
        bank = _bank()
        key = torch.tensor([4.0, 0.0, 0.0, 0.0])
        controller = GammaController()
        controller.policy.package_select_enabled = False
        controller.policy.exact_gate_enabled = True
        controller.policy.policy_grad_accum_steps = 1
        with torch.no_grad():
            controller.policy.policy.null_head.bias.fill_(8.0)
        plan = plan_module_borrow(
            bank, "Backbone", key, 1, {"mvtec:bottle"}, controller, True, support_step_l2=1.0,
        )
        self.assertFalse(plan["inject"])
        before = float(controller.policy.policy.null_head.bias.detach()[0])
        apply_counterfactual_policy(controller, [plan], {"Backbone": 0.5})
        self.assertAlmostEqual(float(controller.policy.policy.null_head.bias.detach()[0]), before, places=5)
        plan = plan_module_borrow(
            bank, "Backbone", key, 1, {"mvtec:bottle"}, controller, True, support_step_l2=1.0,
        )
        apply_counterfactual_policy(
            controller, [plan], {"Backbone": 0.5}, gate_utilities={"Backbone": 0.5},
        )
        self.assertLess(float(controller.policy.policy.null_head.bias.detach()[0]), before)

    def test_no_strength_boost_and_rho_can_vanish(self):
        controller = GammaController()
        self.assertFalse(hasattr(controller.policy, "strength_boost"))
        self.assertFalse(hasattr(controller.policy, "rho_floor"))
        raw = torch.tensor(-20.0)
        self.assertLess(float(controller.policy.effective_rho(raw, "Backbone")), 1e-6)

    def test_module_utilities_not_broadcast(self):
        bank = _bank()
        key = torch.tensor([4.0, 0.0, 0.0, 0.0])
        controller = GammaController()
        with torch.no_grad():
            controller.policy.policy.null_head.bias.fill_(-8.0)
        plan = plan_module_borrow(
            bank, "Backbone", key, 1, {"mvtec:bottle"}, controller, True, support_step_l2=1.0,
        )
        before = dict(bank["card_index"]["Backbone/0/0"]["utility"])
        update_module_contributions(bank, {"Backbone": 1.0}, [plan])
        after = bank["card_index"]["Backbone/0/0"]["utility"]
        self.assertEqual(after["count"], before["count"])
        self.assertEqual(bank["module_contribution_log"][-1]["kind"], "module_loo")

    def test_counterfactual_uses_per_module_utility(self):
        bank = _bank()
        key = torch.tensor([4.0, 0.0, 0.0, 0.0])
        controller = GammaController()
        with torch.no_grad():
            controller.policy.policy.null_head.bias.fill_(-8.0)
        plan = plan_module_borrow(
            bank, "Backbone", key, 1, {"mvtec:bottle"}, controller, True, support_step_l2=1.0,
        )
        if not plan["inject"]:
            self.skipTest("合成库未注入")
        pos = counterfactual_policy_loss([plan], {"Backbone": 1.0})
        neg = counterfactual_policy_loss([plan], {"Backbone": -1.0})
        self.assertLess(float(pos.detach()), 0.0)
        self.assertGreater(float(neg.detach()), 0.0)

    def test_card_softmax_independent_of_z(self):
        units = torch.eye(2)
        mask = torch.tensor([True, True])
        _, weights = mix_cards_from_logits(torch.tensor([2.0, 0.0]), units, mask)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=5)
        _, sharp = mix_cards_from_logits(torch.tensor([2.0, 0.0]), units, mask, temperature=0.5)
        self.assertGreater(float(sharp[0]), float(weights[0]))

    def test_card_sparse_top_k_zeros_tail(self):
        units = torch.eye(4)
        mask = torch.tensor([True, True, True, True])
        logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
        _, weights = mix_cards_from_logits(logits, units, mask, temperature=1.0, top_k=2)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=5)
        self.assertGreater(float(weights[0]), 0.0)
        self.assertGreater(float(weights[1]), 0.0)
        self.assertEqual(float(weights[2]), 0.0)
        self.assertEqual(float(weights[3]), 0.0)

    def test_null_sign_pushes_past_margin(self):
        logit = torch.tensor(0.0, requires_grad=True)
        plan = {"null_logit": logit}
        refuse = null_sign_policy_loss(plan, -0.1, refuse_weight=2.0, accept_weight=1.0, margin=0.5)
        refuse.backward()
        # 最小化：负梯度抬高 null_logit → Null
        self.assertLess(float(logit.grad), 0.0)
        logit2 = torch.tensor(0.0, requires_grad=True)
        accept = null_sign_policy_loss(
            {"null_logit": logit2}, 0.1, refuse_weight=2.0, accept_weight=1.0, margin=0.5,
        )
        accept.backward()
        # 正梯度压低 null_logit → Borrow
        self.assertGreater(float(logit2.grad), 0.0)

    def test_ap_head_and_risk_score(self):
        head = ApUtilityHead(module_count=5, hidden=32)
        features = plan_decision_features([
            {"module": module, "rho": 0.1, "z_hard": 1.0, "null_probability": 0.2, "sim_max": 0.5}
            for module in MODULES
        ])
        pred = head(features)
        self.assertIn("mu_ap50", pred)
        self.assertIsInstance(risk_constrained_score(0.02, -1.0, risk_lambda=1.0), float)

    def test_loo_rotation_skips_locked_modules(self):
        controller = GammaController()
        seen = []
        skipped = set(controller.policy.locked_modules) | set(controller.policy.prior_modules)
        unlocked = [module for module in MODULES if module not in skipped]
        for _ in range(len(unlocked)):
            seen.extend(controller.policy.next_loo_modules())
        self.assertEqual(set(seen), set(unlocked))
        self.assertTrue(skipped.isdisjoint(seen))
        self.assertEqual(set(unlocked), {"Backbone", "RoiFeature"})

    def test_class_prior_uses_top1_and_fixed_rho(self):
        bank = _bank()
        controller = GammaController()
        keys = {
            "Appearance": torch.tensor([4.0, 0.0, 0.0, 0.0]),
            "Morphology": torch.tensor([0.0, 4.0, 0.0, 0.0]),
            "Difference": torch.tensor([0.0, 0.0, 4.0, 0.0]),
        }
        plans = plan_modules_in_graph_order(
            bank, keys, 1, {"mvtec:bottle"}, controller, True, {module: 1.0 for module in MODULES},
        )
        by_mod = {plan["module"]: plan for plan in plans}
        self.assertTrue(by_mod["Class"]["prior_fixed"])
        self.assertTrue(by_mod["Class"]["inject"])
        self.assertAlmostEqual(float(by_mod["Class"]["rho"]), 0.1, places=5)
        weights = by_mod["Class"]["card_weight_list"]
        self.assertAlmostEqual(max(weights), 1.0, places=5)
        self.assertAlmostEqual(sum(weights), 1.0, places=5)

    def test_utility_smoothing(self):
        cold = smooth_utility_features({"mean": 1.0, "ema": 1.0, "variance": 0.0, "count": 1, "neg_rate": 0.0})
        warm = smooth_utility_features({"mean": 1.0, "ema": 1.0, "variance": 0.5, "count": 40, "neg_rate": 0.2})
        self.assertLess(float(cold[0]), float(warm[0]))

    def test_null_uses_task_key(self):
        controller = GammaController()
        key_a = torch.zeros(controller.policy.key_dim)
        key_a[0] = 1.0
        key_b = torch.zeros(controller.policy.key_dim)
        key_b[1] = 1.0
        _, null_a, _ = _pad_inputs(controller, task_key=key_a)
        _, null_b, _ = _pad_inputs(controller, task_key=key_b)
        self.assertNotAlmostEqual(float(null_a.detach()), float(null_b.detach()), places=5)

    def test_null_mask_mean_empty_candidates(self):
        controller = GammaController()
        key = torch.zeros(controller.policy.key_dim)
        key[0] = 1.0
        k = controller.policy.max_candidates
        _, null_empty, _ = controller.policy.policy(
            key, torch.zeros(k), torch.zeros(k), torch.ones(k), torch.zeros(k, 4),
            "Backbone", torch.zeros(k, dtype=torch.bool),
            torch.zeros(controller.policy.policy.upstream_dim),
        )
        self.assertTrue(torch.isfinite(null_empty))

    def test_force_close_zeros_gate_and_replans_downstream(self):
        bank = _bank()
        controller = GammaController()
        with torch.no_grad():
            controller.policy.policy.null_head.bias.fill_(-8.0)
        keys = {
            "Appearance": torch.tensor([4.0, 0.0, 0.0, 0.0]),
            "Morphology": torch.tensor([0.0, 4.0, 0.0, 0.0]),
            "Difference": torch.tensor([0.0, 0.0, 4.0, 0.0]),
        }
        step_l2 = {module: 1.0 for module in MODULES}
        controller.policy.locked_modules = ()
        plans = plan_modules_in_graph_order(
            bank, keys, 1, {"mvtec:bottle"}, controller, True, step_l2,
        )
        by_mod = {plan["module"]: plan for plan in plans}
        force_close_plan(by_mod["Backbone"])
        self.assertAlmostEqual(float(by_mod["Backbone"]["borrow_gate"].detach()), 0.0, places=5)
        closed = apply_force_close_and_replan(
            plans, ["Where"],
            bank=bank, keys=keys, excluded_group=1, allowed_families={"mvtec:bottle"},
            controller=controller, allow_borrow=True, step_l2=step_l2,
        )
        self.assertEqual(closed, ["Where"])
        after = {plan["module"]: plan for plan in plans}
        slot = controller.policy.key_dim + 2
        # Where 是 RoiFeature 上游第二槽：Backbone 槽后的 z
        self.assertAlmostEqual(float(after["RoiFeature"]["upstream_state"][2 * slot - 1]), 0.0, places=5)
        for module in MODULES:
            if "Where" in (UPSTREAM_OF.get(module) or ()):
                self.assertIsNot(after[module], by_mod[module])

    def test_force_close_prob_config(self):
        controller = GammaController()
        self.assertAlmostEqual(float(controller.policy.force_close_prob), 0.25, places=5)
        self.assertEqual(controller.policy.rho_probes, [0.1, 0.2, 0.3])
        self.assertTrue(controller.policy.rho_pairwise)
        self.assertTrue(controller.policy.card_probe)
        self.assertTrue(controller.policy.card_pairwise)
        self.assertTrue(controller.policy.probe_alternate)
        self.assertAlmostEqual(float(controller.policy.rho_deadzone_rel), 0.05, places=5)
        self.assertAlmostEqual(float(controller.policy.null_sign_refuse_weight), 0.0, places=5)
        self.assertAlmostEqual(float(controller.policy.null_sign_accept_weight), 0.0, places=5)
        self.assertAlmostEqual(float(controller.policy.null_sign_margin), 0.5, places=5)
        self.assertAlmostEqual(float(controller.policy.card_temperature), 0.5, places=5)
        self.assertEqual(int(controller.policy.card_sparse_top_k), 0)
        self.assertEqual(controller.policy.locked_modules, ("Where", "Box"))
        self.assertEqual(controller.policy.prior_modules, ("Class",))
        self.assertAlmostEqual(float(controller.policy.prior_rho), 0.1, places=5)
        self.assertEqual(int(controller.policy.phi_warmup_epochs), 0)
        self.assertFalse(controller.policy.translate_phi.learn_phi)
        self.assertAlmostEqual(float(controller.policy.translate_phi.values()["beta"]), 1.0, places=6)
        self.assertTrue(controller.policy.translate_enabled)
        self.assertTrue(controller.policy.translate_ap_labels)
        self.assertEqual(int(controller.policy.borrow_rate_warmup_epochs), 1)
        self.assertEqual(int(controller.policy.policy_grad_accum_steps), 5)
        self.assertAlmostEqual(float(controller.policy.null_p_init), 0.50, places=5)
        self.assertEqual(controller.policy.translate_phi.negative_keep, "random")
        self.assertTrue(controller.policy.card_utility_credit)
        self.assertAlmostEqual(float(controller.policy.card_pair_loss_weight), 2.0, places=5)
        self.assertFalse(controller.policy.fo_enabled)
        self.assertTrue(controller.policy.fo_feed_policy)
        self.assertFalse(controller.policy.fo_supervise)
        self.assertEqual(controller.policy.fo_supervise_modules, set())
        self.assertFalse(controller.policy.fo_supervises("Backbone"))
        self.assertFalse(controller.policy.fo_supervises("Where"))
        self.assertEqual(int(controller.policy.fo_corr_min_cards), 3)
        self.assertAlmostEqual(float(controller.policy.fo_gate_deadzone), 0.0005, places=5)
        self.assertAlmostEqual(float(controller.policy.fo_borrow_rate_min), 0.20, places=5)
        self.assertAlmostEqual(float(controller.policy.fo_borrow_rate_max), 1.0, places=5)
        self.assertFalse(controller.policy.fo_borrow_rate_stop)
        self.assertAlmostEqual(float(controller.policy.fo_null_sign_scale), 0.0, places=5)
        self.assertEqual(controller.policy.fo_label_parts, {})
        self.assertFalse(controller.policy.fo_inject_parts_gate)
        self.assertEqual(controller.policy.fo_gate_loss_modules, {"Backbone"})
        self.assertTrue(controller.policy.package_select_enabled)
        self.assertFalse(controller.policy.exact_gate_enabled)
        self.assertAlmostEqual(float(controller.policy.package_select_rho), 0.1, places=5)
        self.assertEqual(int(controller.policy.package_select_slots), 2)
        self.assertAlmostEqual(float(controller.policy.exact_gate_loss_weight), 0.8, places=5)
        self.assertAlmostEqual(float(controller.policy.fo_gate_loss_weight), 0.0, places=5)
        self.assertAlmostEqual(float(controller.policy.rho_max_for("Backbone")), 0.12, places=5)
        self.assertAlmostEqual(float(controller.policy.rho_max_for("Where")), 0.30, places=5)
        self.assertAlmostEqual(float(controller.policy.rho_max_for("RoiFeature")), 0.25, places=5)
        self.assertAlmostEqual(float(controller.policy.exact_gate_deadzone), 0.005, places=6)
        self.assertEqual(controller.policy.exact_gate_weight_mode, "magnitude")
        self.assertAlmostEqual(float(controller.policy.exact_gate_magnitude_cap), 0.10, places=5)
        self.assertAlmostEqual(float(controller.policy.exact_gate_magnitude_scale), 0.02, places=5)
        self.assertAlmostEqual(float(controller.policy.exact_gate_negative_multiplier), 1.0, places=5)
        self.assertIsNone(controller.policy.fo_parts_for("Backbone"))
        self.assertIsNone(controller.policy.fo_parts_for("Class"))
        self.assertIsNone(controller.policy.fo_parts_for("Where"))
        self.assertEqual(int(controller.policy.policy.align_dim), ALIGN_FEATURE_DIM)
        self.assertEqual(tuple(controller.policy.policy.null_head.weight.shape), (5, 128))
        self.assertFalse(controller.policy.ap_utility_enabled)
        self.assertEqual(int(controller.policy.ap_utility_every_n_steps), 0)
        self.assertEqual(
            controller.policy.rho_probe_pairs(),
            [(0.1, 0.2), (0.2, 0.3), (0.1, 0.3)],
        )

    def test_align_features_orthogonal_component(self):
        g = torch.tensor([1.0, 0.0, 0.0, 0.0])
        d = torch.tensor([1.0, 1.0, 0.0, 0.0])
        feats = card_support_align_features(g, d)
        self.assertEqual(int(feats.numel()), ALIGN_FEATURE_DIM)
        self.assertAlmostEqual(float(feats[0]), float(1.0 / (2.0 ** 0.5)), places=5)
        self.assertAlmostEqual(float(feats[2]), float(1.0 / (2.0 ** 0.5)), places=5)

    def test_null_head_starts_at_the_hard_threshold(self):
        controller = GammaController()
        self.assertAlmostEqual(float(controller.policy.policy.null_head.bias.mean()), 0.0, places=3)
        z_ste, z_hard, p_null = hard_borrow_gate(
            controller.policy.policy.null_head.bias.reshape(-1)[0], threshold=0.5,
        )
        self.assertAlmostEqual(float(p_null), 0.5, places=5)
        self.assertEqual(float(z_hard), 0.0)

    def test_v56_scalar_summary_moves_null_and_rho(self):
        """v5.6 双路归一化架构：改变 sim/align/utility 时 null_logit 与 rho_raw 立即产生区分，不再被零列锁死。"""
        torch.manual_seed(7)
        controller = GammaController()
        k = controller.policy.max_candidates
        key = torch.zeros(controller.policy.key_dim)
        upstream = torch.zeros(controller.policy.policy.upstream_dim)
        mask = torch.tensor([True, True, False, False])
        norms = torch.tensor([1.0, 1.0, 0.0, 0.0])
        diffs = torch.tensor([0.1, 0.2, 1.0, 1.0])
        utils_good = torch.tensor([[0.8, 0.1, 2.0, 0.05], [0.6, 0.1, 2.0, 0.1], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)
        utils_bad = torch.tensor([[-0.8, 0.5, 2.0, 0.9], [-0.6, 0.5, 2.0, 0.85], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.float32)
        align_good = torch.tensor([[-0.9, -0.8, 0.2, 0.0, -1.0], [-0.7, -0.6, 0.3, 0.0, -1.0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32)
        align_bad = torch.tensor([[0.9, 0.8, 0.2, 0.0, -1.0], [0.7, 0.6, 0.3, 0.0, -1.0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32)
        _, null_a, rho_a = controller.policy.policy(
            key, torch.tensor([0.95, 0.90, 0.0, 0.0]), norms, diffs, utils_good, "Backbone", mask, upstream, align_good,
        )
        _, null_b, rho_b = controller.policy.policy(
            key, torch.tensor([0.20, 0.15, 0.0, 0.0]), norms, diffs, utils_bad, "Backbone", mask, upstream, align_bad,
        )
        self.assertGreater(abs(float(null_a - null_b)), 1e-3)
        self.assertGreater(abs(float(rho_a - rho_b)), 1e-3)

    def test_rho_max_by_module_and_scaled_probes(self):
        controller = GammaController()
        raw = torch.tensor(20.0)
        self.assertAlmostEqual(float(controller.policy.effective_rho(raw, "Backbone")), 0.12, places=4)
        self.assertAlmostEqual(float(controller.policy.effective_rho(raw, "Where")), 0.30, places=4)
        bb_probes = controller.policy.rho_probes_for("Backbone")
        self.assertGreaterEqual(len(bb_probes), 2)
        self.assertTrue(all(0.0 < v <= 0.12 + 1e-8 for v in bb_probes))
        pair = controller.policy.next_rho_pair("Backbone")
        self.assertIsNotNone(pair)
        self.assertLessEqual(max(pair), 0.12 + 1e-8)
        state = controller.state_dict()
        fresh = GammaController()
        fresh.load_state_dict(state)
        self.assertAlmostEqual(float(fresh.policy.rho_max_for("Backbone")), 0.12, places=5)

    def test_first_order_listwise_and_gate_losses(self):
        from training.transfer_policy import epoch_borrow_rate

        logits = torch.tensor([0.0, 0.0, 0.0, 0.0], requires_grad=True)
        null_logit = torch.tensor(0.0, requires_grad=True)
        mask = torch.tensor([True, True, False, False])
        utilities = torch.tensor([0.2, -0.1, 0.0, 0.0])
        plan = {"card_logits": logits, "null_logit": null_logit, "candidate_mask": mask}
        card_loss = first_order_card_listwise_loss(plan, utilities, tau=0.1)
        card_loss.backward(retain_graph=True)
        self.assertLess(float(logits.grad[0]), float(logits.grad[1]))
        gate_loss, target = first_order_gate_loss(plan, utilities, deadzone=1e-4)
        self.assertAlmostEqual(float(target), 1.0, places=5)
        gate_loss.backward()
        # max_u>0 → 目标 borrow → −null_logit 升高 → null_logit 梯度为正被压低
        self.assertGreater(float(null_logit.grad), 0.0)
        # 死区
        with self.assertRaises(ValueError):
            first_order_gate_loss(plan, torch.tensor([1e-5, 0.0, 0.0, 0.0]), deadzone=1e-4)
        rate = epoch_borrow_rate([
            {"module_choices": {"Backbone": "Borrow", "Where": "Null"}},
            {"module_choices": {"Backbone": "Borrow", "Where": "Empty"}},
        ])
        self.assertAlmostEqual(float(rate), 2.0 / 3.0, places=5)

    def test_first_order_gate_report_sign_and_corr(self):
        # K=2：默认 corr_min_cards=3 → 不记 corr，避免 ±1 假信号
        align2 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 1.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        plan2 = {
            "module": "Backbone",
            "fo_module_utility": 0.3,
            "fo_card_utilities": torch.tensor([0.5, -0.4, 0.0, 0.0]),
            "candidate_align": align2,
            "candidate_mask": torch.tensor([True, True, False, False]),
            "candidate_align_selected": 1.0,
        }
        report2 = first_order_gate_report([plan2], {"Backbone": 0.2})
        self.assertEqual(report2["n_comparable"], 1)
        self.assertIsNone(report2["modules"]["Backbone"]["corr_cos_u"])
        self.assertEqual(int(report2["n_corr_eligible"]), 0)
        # K=3：可记 corr
        align = torch.tensor([
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        fo_u = torch.tensor([0.5, 0.0, -0.4, 0.0])
        plan = {
            "module": "Backbone",
            "fo_module_utility": 0.3,
            "fo_card_utilities": fo_u,
            "candidate_align": align,
            "candidate_mask": torch.tensor([True, True, True, False]),
            "candidate_align_selected": 1.0,
        }
        report = first_order_gate_report([plan], {"Backbone": 0.2}, corr_min_cards=3)
        self.assertEqual(report["n_comparable"], 1)
        self.assertAlmostEqual(float(report["sign_agree_rate"]), 1.0, places=5)
        self.assertAlmostEqual(float(report["sign_agree_majority"]), 1.0, places=5)
        self.assertAlmostEqual(float(report["sign_agree_lift"]), 0.0, places=5)
        self.assertIsNotNone(report["modules"]["Backbone"]["corr_cos_u"])
        self.assertGreater(float(report["modules"]["Backbone"]["corr_cos_u"]), 0.9)

    def test_rho_pair_prefers_better_intensity_both_directions(self):
        bank = _bank()
        key = torch.tensor([4.0, 0.0, 0.0, 0.0])

        def _rho_after(pair_probe):
            torch.manual_seed(0)
            controller = GammaController()
            controller.policy.policy_grad_accum_steps = 1
            with torch.no_grad():
                controller.policy.policy.null_head.bias.fill_(-8.0)
                controller.policy.policy.rho_head.bias.fill_(0.0)
            plan = plan_module_borrow(
                bank, "Backbone", key, 1, {"mvtec:bottle"}, controller, True, support_step_l2=1.0,
            )
            before = float(plan["rho"].detach())
            apply_counterfactual_policy(controller, [plan], {}, rho_probe=pair_probe)
            plan2 = plan_module_borrow(
                bank, "Backbone", key, 1, {"mvtec:bottle"}, controller, True, support_step_l2=1.0,
            )
            return before, float(plan2["rho"].detach())

        before, after = _rho_after({
            "module": "Backbone", "pairwise": True,
            "rho_a": 0.04, "utility_a": 0.03, "rho_b": 0.10, "utility_b": 0.08, "eps": 0.01,
        })
        self.assertGreater(after, before)
        before, after = _rho_after({
            "module": "Backbone", "pairwise": True,
            "rho_a": 0.04, "utility_a": 0.08, "rho_b": 0.10, "utility_b": 0.03, "eps": 0.01,
        })
        self.assertLess(after, before)

    def test_rho_pair_deadzone_skips_update(self):
        rho = torch.tensor(0.15, requires_grad=True)
        with self.assertRaises(ValueError):
            rho_pair_policy_loss({"rho": rho}, 0.1, 0.03, 0.2, 0.035, eps=0.01)

    def test_rho_pair_loss_has_grad_to_rho(self):
        rho = torch.tensor(0.15, requires_grad=True)
        loss = rho_pair_policy_loss({"rho": rho}, 0.1, 0.03, 0.2, 0.08, eps=0.01)
        loss.backward()
        self.assertIsNotNone(rho.grad)
        self.assertGreater(abs(float(rho.grad)), 0.0)

    def test_card_probe_loss_only_touches_target_logit(self):
        logits = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
        loss = card_probe_policy_loss({"card_logits": logits}, 1.0, 2)
        loss.backward()
        self.assertAlmostEqual(float(logits.grad[2]), -1.0, places=5)
        self.assertTrue(torch.all(logits.grad[[0, 1, 3]] == 0).item())

    def test_card_pair_ranks_winner_over_loser(self):
        logits = torch.tensor([0.0, 0.0, 0.0, 0.0], requires_grad=True)
        loss = card_pair_policy_loss({"card_logits": logits}, 0, 0.08, 1, 0.02, eps=0.01)
        loss.backward()
        self.assertLess(float(logits.grad[0]), float(logits.grad[1]))

    def test_utility_ap_sign_agreement_helper(self):
        agree = utility_ap_sign_agreement(0.1, 0.05)
        self.assertTrue(agree["comparable"])
        self.assertTrue(agree["agree"])
        disagree = utility_ap_sign_agreement(0.1, -0.05)
        self.assertFalse(disagree["agree"])
        noisy = utility_ap_sign_agreement(0.001, 0.05, eps_u=0.01)
        self.assertFalse(noisy["comparable"])

    def test_parts_fo_inject_gate_refuses_nonpositive(self):
        from training.experience_bank import gate_inject_by_parts_fo

        mix = torch.ones(4)
        # g 与 mix 同向 → Û=−⟨g,mix⟩·z·ρ·step < 0 → 拒借
        grads = {"Backbone": torch.ones(4)}
        plan = {
            "module": "Backbone",
            "inject": True,
            "named": {"backbone.weight": torch.tensor(1.0)},
            "vector": mix,
            "z_hard": 1.0,
            "rho": torch.tensor(0.2),
            "support_step_l2": 1.0,
            "card_weight_list": [0.5, 0.5],
        }
        refused = gate_inject_by_parts_fo(
            [plan], grads,
            label_parts={"Backbone": ("ranking", "hard_negative", "localization")},
            deadzone=5e-4,
        )
        self.assertEqual(refused, ["Backbone"])
        self.assertFalse(plan["inject"])
        self.assertEqual(plan["utility_reject"], "parts_fo_nonpositive")
        self.assertLess(float(plan["fo_parts_utility"]), 0.0)

        # g 与 mix 反向 → Û>0 → 保留
        keep = {
            "module": "Backbone",
            "inject": True,
            "named": {"backbone.weight": torch.tensor(1.0)},
            "vector": mix,
            "z_hard": 1.0,
            "rho": torch.tensor(0.2),
            "support_step_l2": 1.0,
            "card_weight_list": [1.0],
        }
        refused2 = gate_inject_by_parts_fo(
            [keep], {"Backbone": -torch.ones(4)},
            label_parts={"Backbone": ("ranking", "localization")},
            deadzone=5e-4,
        )
        self.assertEqual(refused2, [])
        self.assertTrue(keep["inject"])
        self.assertGreater(float(keep["fo_parts_utility"]), 0.0)

    def _borrowing_plan(self, bank, controller):
        with torch.no_grad():
            controller.policy.policy.null_head.bias.fill_(-8.0)
        plan = plan_module_borrow(
            bank, "Backbone", torch.tensor([4.0, 0.0, 0.0, 0.0]), 1, {"mvtec:bottle"}, controller, True,
            support_step_l2=1.0,
        )
        self.assertTrue(plan["inject"])
        return plan

    def test_refuse_inject_closes_gate_like_force_close(self):
        from training.experience_bank import refuse_inject_plan

        controller = GammaController()
        plan = self._borrowing_plan(_bank(), controller)
        refuse_inject_plan(plan, "parts_fo_nonpositive")
        self.assertFalse(plan["inject"])
        self.assertEqual(float(plan["borrow_gate"].detach()), 0.0)
        self.assertTrue(plan["borrow_gate"].requires_grad)
        self.assertFalse(plan.get("force_closed"))
        self.assertTrue(plan["parts_gate_refused"])

    def test_exact_gate_negative_utility_pushes_toward_null(self):
        controller = GammaController()
        controller.policy.package_select_enabled = False
        controller.policy.exact_gate_enabled = True
        controller.policy.policy_grad_accum_steps = 1
        plan = self._borrowing_plan(_bank(), controller)
        before = float(controller.policy.policy.null_head.bias.detach()[0])
        out = apply_counterfactual_policy(controller, [plan], {}, gate_utilities={"Backbone": -0.01})
        after = float(controller.policy.policy.null_head.bias.detach()[0])
        self.assertIsNotNone(out["exact_gate_loss"])
        self.assertGreater(after, before)
        self.assertEqual(controller.policy._exact_gate_counts["Backbone"], [0, 1])

    def test_exact_gate_deadzone_and_class_weights(self):
        from training.transfer_policy import exact_gate_loss

        controller = GammaController()
        plan = self._borrowing_plan(_bank(), controller)
        with self.assertRaises(ValueError):
            exact_gate_loss(plan, 1e-6, deadzone=1e-4)
        for _ in range(9):
            controller.policy.record_exact_gate_label("Backbone", 1.0)
        w_pos, w_neg = controller.policy.exact_gate_class_weights("Backbone")
        self.assertLess(w_pos, 1.0)
        self.assertGreater(w_neg, 1.0)
        self.assertLessEqual(w_neg, controller.policy.exact_gate_max_class_weight)
        state = controller.state_dict()
        fresh = GammaController()
        fresh.load_state_dict(state)
        self.assertEqual(fresh.policy._exact_gate_counts["Backbone"], [9, 0])

    def test_v6_rejects_previous_policy(self):
        controller = GammaController()
        payload = controller.state_dict()
        payload["kind"] = "conditional_transfer_v58"
        payload["policy_state"] = dict(payload["policy_state"])
        payload["policy_state"]["kind"] = "conditional_transfer_v58"
        fresh = GammaController()
        with self.assertRaises(ValueError):
            fresh.load_state_dict(payload)

    def test_amplitude_term_does_not_push_card_logits(self):
        controller = GammaController()
        plan = self._borrowing_plan(_bank(), controller)
        loss = counterfactual_policy_loss(
            [plan], {"Backbone": 0.5},
            null_sign_refuse_weight=0.0, null_sign_accept_weight=0.0,
        )
        logits = plan["card_logits"]
        logits.retain_grad()
        loss.backward()
        self.assertTrue(logits.grad is None or float(logits.grad.abs().sum()) == 0.0)

    def test_card_utility_credit_and_carry_over(self):
        from training.experience_bank import (
            card_utility_snapshot, credit_card_utilities, restore_card_utilities,
        )

        bank = _bank()
        controller = GammaController()
        plan = self._borrowing_plan(bank, controller)
        before = int(bank["cards_memory"][("Backbone", 0, 0)]["utility"]["count"])
        credited = credit_card_utilities(
            bank, [plan], {"Backbone": -0.02},
            {"module": "Backbone", "pairwise": False, "index": 0, "utility": 0.03},
        )
        self.assertEqual(credited, 2)
        stats = bank["cards_memory"][("Backbone", 0, 0)]["utility"]
        self.assertEqual(int(stats["count"]), before + 2)
        snap = card_utility_snapshot(bank)
        fresh = _bank()
        restored = restore_card_utilities(fresh, snap)
        self.assertGreater(restored, 0)
        self.assertEqual(int(fresh["cards_memory"][("Backbone", 0, 0)]["utility"]["count"]), before + 2)

    def test_meta_val_subset_covers_families(self):
        from training.theta0 import select_meta_val_episodes

        rows = [
            {"episode_id": f"{family}-{index}", "family_id": family}
            for family in ("a", "b", "c", "d", "e") for index in range(4)
        ]
        chosen = select_meta_val_episodes(rows, 10, 3)
        self.assertEqual(len(chosen), 10)
        counts = {}
        for row in chosen:
            counts[row["family_id"]] = counts.get(row["family_id"], 0) + 1
        self.assertEqual(set(counts.values()), {2})
        self.assertEqual(
            [row["episode_id"] for row in chosen],
            [row["episode_id"] for row in select_meta_val_episodes(rows, 10, 3)],
        )

    def test_locked_modules_stay_closed_and_hide_z(self):
        bank = _bank()
        controller = GammaController()
        with torch.no_grad():
            controller.policy.policy.null_head.bias.fill_(-8.0)
        keys = {
            "Appearance": torch.tensor([4.0, 0.0, 0.0, 0.0]),
            "Morphology": torch.tensor([0.0, 4.0, 0.0, 0.0]),
            "Difference": torch.tensor([0.0, 0.0, 4.0, 0.0]),
        }
        plans = plan_modules_in_graph_order(
            bank, keys, 1, {"mvtec:bottle"}, controller, True,
            {module: 1.0 for module in MODULES},
        )
        by_mod = {plan["module"]: plan for plan in plans}
        for module in ("Where", "Box"):
            self.assertFalse(by_mod[module]["inject"])
            self.assertTrue(by_mod[module]["locked"])
            self.assertEqual(float(by_mod[module]["borrow_gate"].detach()), 0.0)
        self.assertTrue(by_mod["Backbone"]["inject"])
        slot = controller.policy.key_dim + 2
        upstream = by_mod["RoiFeature"]["upstream_state"]
        self.assertEqual(float(upstream[2 * slot - 1]), 0.0)

    def test_amplitude_updates_rho_not_the_gate(self):
        gate = torch.tensor(1.0, requires_grad=True)
        rho = torch.tensor(0.2, requires_grad=True)
        plan = {
            "module": "RoiFeature",
            "valid": True,
            "borrow_gate": gate,
            "rho": rho,
            "vector": torch.tensor([0.0, 1.0]),
            "support_step_l2": 1.0,
            "null_logit": torch.tensor(0.0, requires_grad=True),
        }
        loss = counterfactual_policy_loss(
            [plan], {"RoiFeature": 1.0},
            null_sign_refuse_weight=0.0, null_sign_accept_weight=0.0,
        )
        loss.backward()
        self.assertIsNotNone(rho.grad)
        self.assertLess(float(rho.grad), 0.0)
        self.assertIsNone(gate.grad)

    def test_borrow_rate_skips_locked_modules(self):
        from training.transfer_policy import epoch_borrow_rate

        episodes = [{
            "module_choices": {
                "Backbone": "Null", "Where": "Null",
                "RoiFeature": "Borrow", "Box": "Borrow", "Class": "Borrow",
            },
        }]
        self.assertAlmostEqual(epoch_borrow_rate(episodes), 0.6, places=5)
        self.assertAlmostEqual(
            epoch_borrow_rate(episodes, skip_modules=("Backbone", "Where")), 1.0, places=5,
        )

    def test_force_close_keeps_autonomous_borrow_in_the_rate(self):
        from training.transfer_policy import autonomous_module_choice, epoch_borrow_report

        snap = {"inject": True, "empty": False, "prior_fixed": False, "locked": False}
        self.assertEqual(autonomous_module_choice(snap), "Borrow")
        report = epoch_borrow_report(
            [{
                "module_choices": {"Backbone": "Borrow", "RoiFeature": "Null"},
                "force_closed": ["Backbone"],
            }],
            autonomous_modules=("Backbone", "RoiFeature"),
        )
        self.assertAlmostEqual(report["rate"], 0.5, places=5)
        self.assertEqual(report["borrow"], 1)
        self.assertEqual(report["null"], 1)

    def test_borrow_report_counts_only_autonomous_decisions(self):
        from training.transfer_policy import epoch_borrow_report, summarize_probe_cells

        episodes = [{
            "module_choices": {
                "Backbone": "Empty",
                "RoiFeature": "Null",
                "Class": "Prior",
                "Where": "Locked",
                "Box": "Locked",
            },
            "rho_probe": {
                "module": "Backbone", "pairwise": True, "outside_deadzone": True,
            },
            "card_probe": {
                "module": "RoiFeature", "pairwise": True, "outside_deadzone": False,
            },
        }]
        report = epoch_borrow_report(
            episodes,
            skip_modules=("Where", "Box", "Class"),
            autonomous_modules=("Backbone", "RoiFeature"),
        )
        self.assertIsNone(report["modules"]["Backbone"]["rate"])
        self.assertAlmostEqual(report["modules"]["RoiFeature"]["rate"], 0.0, places=5)
        self.assertNotIn("Class", report["modules"])
        self.assertEqual(report["empty"], 1)
        self.assertEqual(report["null"], 1)
        self.assertEqual(report["borrow"], 0)
        self.assertAlmostEqual(report["rate"], 0.0, places=5)
        cells = summarize_probe_cells(episodes)
        self.assertEqual(cells["Backbone:rho_pair"]["probes"], 1)
        self.assertEqual(cells["Backbone:rho_pair"]["labeled"], 1)
        self.assertEqual(cells["RoiFeature:card_pair"]["probes"], 1)
        self.assertEqual(cells["RoiFeature:card_pair"]["labeled"], 0)
        self.assertEqual(cells["Backbone:card_pair"]["probes"], 0)
        self.assertEqual(cells["RoiFeature:rho_pair"]["probes"], 0)

    def test_probe_kinds_alternate_per_module(self):
        controller = GammaController()
        self.assertTrue(controller.policy.probe_alternate)
        first_bb = controller.policy.next_probe_kinds("Backbone")
        first_roi = controller.policy.next_probe_kinds("RoiFeature")
        second_bb = controller.policy.next_probe_kinds("Backbone")
        second_roi = controller.policy.next_probe_kinds("RoiFeature")
        self.assertEqual(first_bb, (True, False))
        self.assertEqual(first_roi, (True, False))
        self.assertEqual(second_bb, (False, True))
        self.assertEqual(second_roi, (False, True))
        controller.policy.probe_alternate = False
        self.assertEqual(controller.policy.next_probe_kinds("Backbone"), (True, True))

    def test_policy_accumulates_five_before_step(self):
        controller = GammaController()
        self.assertEqual(int(controller.policy.policy_grad_accum_steps), 5)
        before = controller.policy.policy.null_head.bias.detach().clone()
        for _ in range(4):
            controller.policy.begin_policy_backward()
            loss = controller.policy.policy.null_head.bias.sum()
            controller.policy.finish_policy_backward(loss)
            self.assertIsNone(controller.policy.last_policy_step)
        controller.policy.begin_policy_backward()
        loss = controller.policy.policy.null_head.bias.sum()
        controller.policy.finish_policy_backward(loss)
        self.assertIsNotNone(controller.policy.last_policy_step)
        self.assertEqual(int(controller.policy.last_policy_step["step"]), 1)
        self.assertGreater(float((controller.policy.policy.null_head.bias - before).abs().sum()), 0.0)
        self.assertIsNone(controller.policy.flush_policy_grads())

    def test_magnitude_exact_gate_symmetric_deadzone_cap_and_roundtrip(self):
        from training.transfer_policy import exact_gate_loss

        controller = GammaController()
        self.assertEqual(controller.policy.exact_gate_weight_mode, "magnitude")
        w_pos, cap_pos = controller.policy.exact_gate_sample_weight("Backbone", 0.04)
        w_neg, cap_neg = controller.policy.exact_gate_sample_weight("Backbone", -0.04)
        self.assertAlmostEqual(w_pos, 2.0, places=6)
        self.assertAlmostEqual(w_neg, 2.0, places=6)
        self.assertFalse(cap_pos)
        self.assertFalse(cap_neg)
        w_big, cap_big = controller.policy.exact_gate_sample_weight("Backbone", -0.25)
        self.assertAlmostEqual(w_big, 5.0, places=6)
        self.assertTrue(cap_big)

        logit = torch.tensor(0.0, requires_grad=True)
        with self.assertRaises(ValueError):
            exact_gate_loss({"null_logit": logit}, 0.005, deadzone=0.005, sample_weight=0.25)
        loss_p, tgt_p = exact_gate_loss({"null_logit": logit}, 0.04, deadzone=0.005, sample_weight=w_pos)
        loss_n, tgt_n = exact_gate_loss({"null_logit": logit}, -0.04, deadzone=0.005, sample_weight=w_neg)
        self.assertEqual(tgt_p, 1.0)
        self.assertEqual(tgt_n, 0.0)
        self.assertAlmostEqual(float(loss_p), float(loss_n), places=6)

        state = controller.state_dict()
        restored = GammaController()
        restored.load_state_dict(state)
        self.assertFalse(restored.policy.translate_phi.learn_phi)
        self.assertEqual(float(restored.policy.translate_phi.values()["beta"]), 1.0)
        self.assertEqual(float(restored.policy.translate_phi.values()["hard_fraction"]), 0.0)

    def test_package_log_probs_and_select_loss(self):
        controller = GammaController()
        bank = _bank()
        plans = plan_modules_in_graph_order(
            bank,
            {
                "Appearance": torch.tensor([4.0, 0.0, 0.0, 0.0]),
                "Morphology": torch.tensor([4.0, 0.0, 0.0, 0.0]),
                "Difference": torch.tensor([4.0, 0.0, 0.0, 0.0]),
            },
            excluded_group=1,
            allowed_families={"mvtec:bottle"},
            controller=controller,
            allow_borrow=True,
            step_l2={module: 1.0 for module in MODULES},
        )
        available = package_availability(plans, slots=2)
        self.assertTrue(available["none"])
        self.assertTrue(available["bb0"])
        self.assertTrue(available["roi0"])
        log_probs, names, available = package_log_probs(plans, slots=2, temperature=0.5)
        self.assertEqual(names, PACKAGE_NAMES)
        self.assertEqual(tuple(log_probs.shape), (5,))
        self.assertAlmostEqual(float(log_probs.exp().sum()), 1.0, places=5)
        choice = hard_package_choice(log_probs, names, available)
        self.assertIn(choice, names)
        aps = {name: 0.20 for name in names}
        aps["bb0"] = 0.30
        loss, stats = package_select_loss(
            log_probs, names, available, aps,
            deadzone=0.005, loss_weight=1.0, weight_mode="magnitude",
            magnitude_cap=0.10, magnitude_scale=0.02,
        )
        self.assertIsNotNone(loss)
        self.assertEqual(stats["target"], "bb0")
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        from training.bank_plan import apply_package_choice

        applied = apply_package_choice(plans, bank, "bb0", rho=0.1)
        self.assertEqual(applied, "bb0")
        by_module = {plan["module"]: plan for plan in plans}
        self.assertTrue(by_module["Backbone"]["inject"])
        self.assertFalse(by_module["RoiFeature"]["inject"])
        self.assertEqual(int(by_module["Backbone"].get("package_slot")), 0)


if __name__ == "__main__":
    unittest.main()
