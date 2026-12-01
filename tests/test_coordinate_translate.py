"""V6 坐标转换：先验融合、Query 隔离、可微超参和 AP 效用符号。"""

from __future__ import annotations

import unittest

import torch

from training.coordinate_translate import (
    TranslatePhi, assert_local_records, blend_sample_weight, goodness_module_utilities,
    margin_ranking_loss, partner_compatibility, solve_class_margin, split_upstream_prior,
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

        utilities, kinds, _baselines = goodness_module_utilities(plans, ["Backbone"], goodness)
        self.assertEqual(kinds["Backbone"], "leave_one_out")
        self.assertAlmostEqual(utilities["Backbone"], 0.3)

    def test_compatibility_is_read_from_the_card(self):
        bank = {"card_index": {
            "RoiFeature/1/2": {"compatibility": {"Backbone": {"count": 3, "ema": 0.5}}},
        }}
        value = partner_compatibility(
            bank, "RoiFeature", {"cluster_id": 1, "groups": [2]}, ["Backbone"],
        )
        self.assertAlmostEqual(value, 0.5)
        self.assertEqual(partner_compatibility(bank, "RoiFeature", {"cluster_id": 1, "groups": [2]}, []), 0.0)


if __name__ == "__main__":
    unittest.main()
