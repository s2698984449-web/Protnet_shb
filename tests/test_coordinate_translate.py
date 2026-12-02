"""V6 坐标转换：先验融合、Query 隔离、可微超参和 AP 效用符号。"""

from __future__ import annotations

import unittest

import torch

from training.coordinate_translate import (
    TranslatePhi, assert_local_records, background_keep_indices, blend_sample_weight, commit_phi_,
    equal_replace_reference_negatives, foreground_margin_stats, goodness_module_utilities,
    margin_ranking_loss, partner_compatibility, solve_class_margin, split_upstream_prior,
    symmetrize_class_head_,
)


class CoordinateTranslateTest(unittest.TestCase):
    def test_class_card_stays_out_of_the_support_step(self):
        upstream, prior = split_upstream_prior({
            "backbone.weight": torch.ones(2),
            "roi_heads.box_predictor.cls_score.weight": torch.ones(2),
            "roi_heads.box_predictor.cls_score.bias": torch.ones(2),
        })
        self.assertEqual(set(upstream), {"backbone.weight"})
        self.assertEqual(len(prior), 2)

    def test_zero_beta_keeps_the_prior_margin(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.2, 0.8], [0.9, 0.1]])
        labels = torch.tensor([1, 0, 0, 1])
        prior_w = torch.tensor([0.4, -0.2])
        prior_b = torch.tensor(0.3)
        solved_w, solved_b = solve_class_margin(
            features, labels, prior_w, prior_b, lam=1.0, beta=0.0,
        )
        self.assertTrue(torch.allclose(solved_w, prior_w))
        self.assertTrue(torch.allclose(solved_b, prior_b))

    def test_query_records_cannot_fit_the_head(self):
        with self.assertRaises(ValueError):
            assert_local_records([{"split_role": "QUERY_DEFECT"}])
        assert_local_records([{"split_role": "SUPPORT"}, {"split_role": "R"}])

    def test_lambda_gradient_matches_a_finite_difference(self):
        phi = TranslatePhi({
            "learn_phi": True,
            "ridge_lambda": 1.0, "beta": 0.5, "positive_weight": 1.0,
            "hard_negative_fraction": 0.4, "bias_scale": 0.01,
            "negative_to_positive": 4, "phi_lr": 0.05,
        })
        features = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.1, 0.7]])
        labels = torch.tensor([1, 1, 0, 0])
        prior_w = torch.zeros(2)
        prior_b = torch.tensor(0.0)

        def loss() -> torch.Tensor:
            values = phi.values()
            scores = features @ prior_w + prior_b
            weight = blend_sample_weight(labels, scores, values["hard_fraction"], values["positive_weight"])
            solved_w, solved_b = solve_class_margin(
                features, labels, prior_w, prior_b, values["lambda"],
                beta=values["beta"], sample_weight=weight, bias_scale=phi.bias_scale,
            )
            return margin_ranking_loss(features, labels, solved_w, solved_b)

        value = loss()
        value.backward()
        analytic = float(phi.raw_lambda.grad)
        step = 1e-3
        with torch.no_grad():
            phi.raw_lambda.add_(step)
        right = float(loss())
        with torch.no_grad():
            phi.raw_lambda.sub_(2 * step)
        left = float(loss())
        numeric = (right - left) / (2 * step)
        self.assertAlmostEqual(analytic, numeric, places=3)

    def test_ap_utility_is_positive_when_the_module_raises_ap(self):
        plans = [{
            "module": "Backbone", "valid": True, "inject": True, "named": {"backbone.weight": 1.0},
        }]

        def goodness(named: dict) -> float:
            return 0.4 if named else 0.1

        calls = []

        def counting(named: dict) -> float:
            calls.append(bool(named))
            return goodness(named)

        utilities, kinds, _baselines = goodness_module_utilities(
            plans, ["Backbone"], counting, full_value=0.4,
        )
        self.assertEqual(calls, [False])
        self.assertEqual(kinds["Backbone"], "leave_one_out")
        self.assertAlmostEqual(utilities["Backbone"], 0.3)

    def test_symmetrized_rows_keep_the_defect_probability(self):
        weight = torch.tensor([[0.3, -0.2], [0.7, 0.1]])
        bias = torch.tensor([0.2, -0.4])
        features = torch.tensor([0.5, -0.3])
        old = features @ weight.T + bias
        margin_w = weight[1] - weight[0]
        margin_b = bias[1] - bias[0]
        solved_w, solved_b = solve_class_margin(
            torch.stack([features, -features]), torch.tensor([1, 0]), margin_w, margin_b, lam=1.0, beta=0.0,
        )
        new = features @ torch.stack([-solved_w / 2, solved_w / 2]).T + torch.stack([-solved_b / 2, solved_b / 2])
        self.assertAlmostEqual(float(torch.softmax(old, dim=0)[1]), float(torch.softmax(new, dim=0)[1]), places=5)

    def test_phi_config_starts_at_frozen_p0(self):
        phi = TranslatePhi()
        self.assertFalse(phi.learn_phi)
        self.assertAlmostEqual(float(phi.values()["beta"]), 1.0, places=6)
        self.assertAlmostEqual(float(phi.values()["lambda"]), 1.0, places=6)
        self.assertAlmostEqual(float(phi.values()["hard_fraction"]), 0.0, places=6)

    def test_symmetrize_keeps_foreground_probability(self):
        linear = torch.nn.Linear(2, 2)
        with torch.no_grad():
            linear.weight.copy_(torch.tensor([[0.3, -0.2], [0.7, 0.1]]))
            linear.bias.copy_(torch.tensor([0.2, -0.4]))
        features = torch.tensor([[0.5, -0.3], [1.0, 0.2]])
        before = foreground_margin_stats(linear.weight[1] - linear.weight[0], linear.bias[1] - linear.bias[0], features)
        class Dummy:
            cls_score = linear
        symmetrize_class_head_(Dummy())
        after = foreground_margin_stats(linear.weight[1] - linear.weight[0], linear.bias[1] - linear.bias[0], features)
        self.assertAlmostEqual(before["mean_margin"], after["mean_margin"], places=5)
        self.assertAlmostEqual(before["mean_fg_prob"], after["mean_fg_prob"], places=5)
        self.assertTrue(torch.allclose(linear.weight[0], -linear.weight[1]))
        self.assertTrue(torch.allclose(linear.bias[0], -linear.bias[1]))

    def test_phi_step_waits_until_commit(self):
        phi = TranslatePhi({
            "learn_phi": True,
            "ridge_lambda": 1.0, "beta": 0.5, "positive_weight": 1.0,
            "hard_negative_fraction": 0.4, "bias_scale": 0.01,
            "negative_to_positive": 4, "phi_lr": 0.05,
        })
        before = float(phi.raw_lambda.detach())
        loss = phi.raw_lambda.pow(2)
        phi.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.assertAlmostEqual(float(phi.raw_lambda.detach()), before, places=6)
        report = commit_phi_(phi)
        self.assertNotAlmostEqual(float(phi.raw_lambda.detach()), before, places=6)
        self.assertGreater(report["grad_l1"]["raw_lambda"], 0.0)

    def test_hard_first_requires_scores(self):
        with self.assertRaises(ValueError):
            background_keep_indices(torch.tensor([1, 0, 0]), 1, torch.Generator(), keep="hard_first")

    def test_hard_first_keeps_high_score_reference_negatives(self):
        labels = torch.tensor([1, 0, 0, 0, 0, 0])
        roles = torch.tensor([0, 1, 1, 1, 0, 0])
        scores = torch.tensor([0.0, 9.0, 8.0, 1.0, 7.0, 6.0])
        chosen = background_keep_indices(
            labels, 2, torch.Generator().manual_seed(0),
            scores=scores, roles=roles, keep="hard_first", hard_top_k=8,
        )
        kept = set(int(index) for index in chosen.tolist())
        self.assertEqual(kept, {0, 1, 2})

    def test_random_keep_can_drop_high_score_reference(self):
        labels = torch.tensor([1] + [0] * 20)
        roles = torch.tensor([0] + [1] * 20)
        scores = torch.arange(21, dtype=torch.float32)
        dropped = 0
        for seed in range(16):
            chosen = background_keep_indices(
                labels, 2, torch.Generator().manual_seed(seed),
                scores=scores, roles=roles, keep="random",
            )
            kept = set(int(index) for index in chosen.tolist())
            if not {19, 20}.issubset(kept):
                dropped += 1
        self.assertGreater(dropped, 0)
        hard = background_keep_indices(
            labels, 2, torch.Generator().manual_seed(0),
            scores=scores, roles=roles, keep="hard_first", hard_top_k=2,
        )
        self.assertTrue({0, 19, 20}.issubset(set(int(index) for index in hard.tolist())))

    def test_equal_replace_keeps_support_negatives_and_r_count(self):
        labels = torch.tensor([1, 0, 0, 0, 0, 0])
        roles = torch.tensor([0, 1, 1, 1, 0, 0])
        scores = torch.tensor([0.0, 1.0, 9.0, 8.0, 7.0, 6.0])
        chosen_a = torch.tensor([0, 1, 4, 5])
        chosen_b = equal_replace_reference_negatives(chosen_a, labels, roles, scores)
        self.assertEqual(set(int(index) for index in chosen_b.tolist()), {0, 2, 4, 5})
        chosen_two = torch.tensor([0, 1, 3, 4])
        replaced = equal_replace_reference_negatives(chosen_two, labels, roles, scores)
        self.assertEqual(set(int(index) for index in replaced.tolist()), {0, 2, 3, 4})
        empty_r = equal_replace_reference_negatives(torch.tensor([0, 4, 5]), labels, roles, scores)
        self.assertEqual(set(int(index) for index in empty_r.tolist()), {0, 4, 5})

    def test_compatibility_is_read_from_the_card(self):
        bank = {"card_index": {
            "RoiFeature/1/2": {"compatibility": {"Backbone": {"count": 3, "ema": 0.5}}},
        }}
        value = partner_compatibility(
            bank, "RoiFeature", {"cluster_id": 1, "groups": [2]}, ["Backbone"],
        )
        self.assertAlmostEqual(value, 0.5)
        self.assertEqual(partner_compatibility(bank, "RoiFeature", {"cluster_id": 1, "groups": [2]}, []), 0.0)

    def test_frozen_p0_phi_exact_endpoints_and_episode_specific_heads(self):
        from training.coordinate_translate import TranslatePhi, fit_class_margin_, fit_class_margin_with_phi_, translate_block

        block = translate_block()
        block.update({
            "learn_phi": False,
            "ridge_lambda": 1.0,
            "beta": 1.0,
            "positive_weight": 1.0,
            "hard_negative_fraction": 0.0,
            "negative_keep": "random",
        })
        phi = TranslatePhi(block)
        vals = phi.values()
        self.assertEqual(float(vals["lambda"]), 1.0)
        self.assertEqual(float(vals["beta"]), 1.0)
        self.assertEqual(float(vals["positive_weight"]), 1.0)
        self.assertEqual(float(vals["hard_fraction"]), 0.0)
        for p in phi.parameters():
            self.assertFalse(p.requires_grad)

        class _Head:
            def __init__(self):
                self.cls_score = torch.nn.Linear(4, 2)
                torch.nn.init.zeros_(self.cls_score.weight)
                torch.nn.init.zeros_(self.cls_score.bias)

        ep1_x = torch.tensor([[2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
        ep2_x = torch.tensor([[0.0, 2.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]])
        y = torch.tensor([1, 0])
        h_p0, h_phi1, h_phi2 = _Head(), _Head(), _Head()
        fit_class_margin_(h_p0, ep1_x, y, lam=1.0, beta=1.0)
        fit_class_margin_with_phi_(h_phi1, ep1_x, y, phi)
        fit_class_margin_with_phi_(h_phi2, ep2_x, y, phi)
        self.assertTrue(torch.allclose(h_p0.cls_score.weight, h_phi1.cls_score.weight, atol=1e-6))
        self.assertTrue(torch.allclose(h_p0.cls_score.bias, h_phi1.cls_score.bias, atol=1e-6))
        self.assertFalse(torch.allclose(h_phi1.cls_score.weight, h_phi2.cls_score.weight, atol=1e-3))

        cfg = phi.fixed_config()
        phi_reloaded = TranslatePhi({**block, "beta": 0.5, "learn_phi": True})
        phi_reloaded.load_fixed_config(cfg)
        self.assertFalse(phi_reloaded.learn_phi)
        self.assertEqual(float(phi_reloaded.values()["beta"]), 1.0)
        self.assertEqual(float(phi_reloaded.values()["hard_fraction"]), 0.0)


if __name__ == "__main__":
    unittest.main()
