"""P0 坐标探针：分类间隔修正与上游变号汇总。"""

from __future__ import annotations

import unittest

import torch
from torch import nn

from training.coordinate_probe import (
    ablation_arm_specs, cap_background, fit_class_margin_, pair_flipped,
    summarize_coordinate_probe, summarize_support_loo, summarize_translation_ablation,
    support_loo_gap,
)


class _Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_score = nn.Linear(2, 2, bias=True)
        with torch.no_grad():
            self.cls_score.weight.zero_()
            self.cls_score.bias.zero_()


class CoordinateProbeTest(unittest.TestCase):
    def test_margin_fit_separates_two_clusters(self):
        predictor = _Predictor()
        features = torch.tensor([
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ])
        labels = torch.tensor([1, 1, 0, 0])
        gap = fit_class_margin_(predictor, features, labels, lam=1e-3)
        self.assertGreater(gap, 0.5)
        moved = predictor.cls_score.weight.detach()
        self.assertGreater(float(moved[1, 0] - moved[0, 0]), float(moved[1, 1] - moved[0, 1]))

    def test_background_cap_keeps_all_foreground(self):
        features = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        labels = torch.tensor([1, 0, 0, 0, 0, 0])
        capped, capped_labels = cap_background(features, labels, ratio=2, generator=torch.Generator().manual_seed(1))
        self.assertEqual(int((capped_labels > 0).sum()), 1)
        self.assertLessEqual(int((capped_labels == 0).sum()), 2)

    def test_flip_rate_ignores_the_deadzone(self):
        episodes = {
            "a": {"arms": {
                "k1": {"ap50": 0.2},
                "raw_cls": {"ap50": 0.20},
                "raw_roi0_cls": {"ap50": 0.25},
                "raw_roi1_cls": {"ap50": 0.10},
                "trans": {"ap50": 0.20, "support_gap": 0.1},
                "trans_roi0": {"ap50": 0.24, "support_gap": 0.4},
                "trans_roi1": {"ap50": 0.23, "support_gap": 0.2},
            }},
            "b": {"arms": {
                "k1": {"ap50": 0.2},
                "raw_cls": {"ap50": 0.20},
                "raw_roi0_cls": {"ap50": 0.205},
                "raw_roi1_cls": {"ap50": 0.10},
                "trans": {"ap50": 0.20, "support_gap": 0.2},
                "trans_roi0": {"ap50": 0.30, "support_gap": 0.1},
                "trans_roi1": {"ap50": 0.22, "support_gap": 0.5},
            }},
        }
        summary = summarize_coordinate_probe(episodes)
        self.assertEqual(summary["flip"]["roi_raw"]["comparable_episodes"], 1)
        self.assertEqual(summary["flip"]["roi_raw"]["flip_rate"], 1.0)
        self.assertEqual(summary["support_compared_episodes"], 2)
        self.assertEqual(summary["support_agrees_with_query"], 0.5)
        self.assertIsNone(pair_flipped(0.001, -0.2))

    def test_support_loo_gap_stays_positive_on_a_matching_holdout(self):
        support = [
            (torch.tensor([[1.0, 0.0], [1.1, 0.0]]), torch.tensor([1, 1])),
            (torch.tensor([[0.9, 0.1]]), torch.tensor([1])),
        ]
        reference = (torch.tensor([[0.0, 1.0], [0.1, 0.9]]), torch.tensor([0, 0]))
        gap = support_loo_gap(
            support, reference, torch.zeros(2), torch.tensor(0.0), 1e-3,
            torch.Generator().manual_seed(0),
        )
        self.assertIsNotNone(gap)
        self.assertGreater(gap, 0.5)

    def test_loo_summary_counts_agreement_and_a_caught_crash(self):
        episodes = {
            "good": {"arms": {
                "k1": {"ap50": 0.20, "loo_gap": 0.1},
                "trans": {"ap50": 0.25, "loo_gap": 0.4},
                "trans_bb0": {"ap50": 0.10, "loo_gap": 0.0},
            }},
            "miss": {"arms": {
                "k1": {"ap50": 0.20, "loo_gap": 0.5},
                "trans": {"ap50": 0.28, "loo_gap": 0.1},
                "trans_bb0": {"ap50": 0.27, "loo_gap": 0.2},
            }},
        }
        summary = summarize_support_loo(episodes)
        self.assertEqual(summary["trans_vs_k1_compared"], 2)
        self.assertEqual(summary["trans_vs_k1_agree"], 0.5)
        self.assertEqual(summary["backbone_crash_episodes"], 1)
        self.assertEqual(summary["backbone_crash_caught"], 1.0)

    def test_ablation_specs_cover_amount_and_combination(self):
        names = [spec["name"] for spec in ablation_arm_specs()]
        self.assertIn("k1", names)
        self.assertIn("trans", names)
        self.assertIn("bb_r05", names)
        self.assertIn("bb_r20", names)
        self.assertIn("bb_roi_where", names)
        self.assertIn("bb_r10_freeze_head", names)
        self.assertEqual(len(names), len(set(names)))

    def test_ablation_summary_reports_the_worst_episode(self):
        episodes = {
            "a": {"episode_id": "a", "arms": {"k1": {"ap50": 0.20}, "trans": {"ap50": 0.25}, "bb_r10": {"ap50": 0.10}}},
            "b": {"episode_id": "b", "arms": {"k1": {"ap50": 0.20}, "trans": {"ap50": 0.22}, "bb_r10": {"ap50": 0.24}}},
        }
        summary = summarize_translation_ablation(episodes)
        self.assertAlmostEqual(summary["arms"]["trans"]["mean_delta"], 0.035)
        self.assertEqual(summary["arms"]["bb_r10"]["worst_episode"], "a")
        self.assertAlmostEqual(summary["arms"]["bb_r10"]["worst"], -0.10)


if __name__ == "__main__":
    unittest.main()
