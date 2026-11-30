"""固定 θ 析因：变体清单、强制打开的增量组装、产品宏平均判读。"""

from __future__ import annotations

import unittest

import torch

from training.factorial_diag import (
    HEADS, assemble_factorial_named, factorial_specs, module_delta_named, summarize_factorial,
)


def _layout():
    return [{"name": "block.weight", "shape": [4], "offset": 0, "numel": 4}]


def _plan(module, *, logits, inject=True, rho=0.5, step=2.0):
    units = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])
    return {
        "module": module,
        "inject": inject,
        "rho": torch.tensor(rho),
        "support_step_l2": step,
        "card_logits": torch.tensor(logits, dtype=torch.float32),
        "units": units,
        "candidate_mask": torch.tensor([True, True]),
    }


class FactorialDiagTest(unittest.TestCase):
    def test_specs_cover_the_precommitted_factors(self):
        specs = factorial_specs()
        names = [spec["name"] for spec in specs]
        self.assertEqual(len(names), 20)
        self.assertEqual(len(names), len(set(names)))
        switches = [spec for spec in specs if spec["kind"] == "switch"]
        self.assertEqual(len(switches), 9)
        self.assertIn("sw:Roi+Box+Class", names)
        self.assertIn("sw:Backbone", names)
        self.assertIn("sw:Where", names)
        self.assertIn("dose:Roi@0.5", names)
        self.assertIn("dose:Class@2", names)
        self.assertIn("card:all@top1", names)
        self.assertIn("policy", names)

    def test_scale_and_top1_change_the_delta(self):
        plan = _plan("RoiFeature", logits=[0.0, 3.0])
        layout = _layout()
        base = module_delta_named(plan, layout, scale=1.0, top_k=None, temperature=1.0)
        doubled = module_delta_named(plan, layout, scale=2.0, top_k=None, temperature=1.0)
        top1 = module_delta_named(plan, layout, scale=1.0, top_k=1, temperature=1.0)
        self.assertEqual(set(base), {"block.weight"})
        torch.testing.assert_close(doubled["block.weight"], base["block.weight"] * 2)
        torch.testing.assert_close(top1["block.weight"], torch.tensor([0.0, 1.0, 0.0, 0.0]))
        self.assertGreater(float(base["block.weight"][0]), 0.0)

    def test_policy_respects_the_gate_and_modules_do_not_overlap(self):
        plans = [
            _plan("RoiFeature", logits=[0.0, 3.0], inject=True),
            _plan("Box", logits=[0.0, 3.0], inject=False),
        ]
        layouts = {"RoiFeature": _layout(), "Box": _layout()}
        specs = {spec["name"]: spec for spec in factorial_specs()}
        named, applied = assemble_factorial_named(
            plans, layouts, specs["policy"], temperature=1.0,
        )
        self.assertEqual(applied, ["RoiFeature"])
        self.assertEqual(set(named), {"block.weight"})
        with self.assertRaises(AssertionError):
            assemble_factorial_named(plans, layouts, specs["sw:Roi+Box"], temperature=1.0)

    def test_summary_oracle_gap_and_dose_card_actions(self):
        specs = factorial_specs()
        names = [spec["name"] for spec in specs]

        def cell(ap50, applied):
            return {
                "ap50": ap50,
                "ap75": None,
                "ap50_delta": ap50 - 0.1,
                "applied_modules": applied,
            }

        def episode(episode_id, product, scores):
            factorial = {}
            for name in names:
                ap50 = scores.get(name, 0.1)
                factorial[name] = cell(ap50, list(HEADS) if name != "policy" else ["Class"])
            return {
                "episode_id": episode_id,
                "product": product,
                "null": {"ap50": 0.1, "ap75": None},
                "factorial": factorial,
            }

        # 产品 A 上 Roi 最好，产品 B 上 Box 最好；三模块一起居中。
        episodes = {
            "a": episode("a", "A", {
                "sw:Roi": 0.40,
                "sw:Box": 0.10,
                "sw:Roi+Box+Class": 0.20,
                "dose:Roi@0.5": 0.30,
                "dose:Roi@2": 0.12,
                "card:Roi@top1": 0.35,
                "card:all@top1": 0.33,
            }),
            "b": episode("b", "B", {
                "sw:Roi": 0.10,
                "sw:Box": 0.50,
                "sw:Roi+Box+Class": 0.20,
                "dose:Roi@0.5": 0.20,
                "dose:Roi@2": 0.20,
                "card:Roi@top1": 0.20,
                "card:all@top1": 0.20,
            }),
        }
        summary = summarize_factorial(episodes, specs)
        self.assertEqual(summary["best_switch"], "sw:Box")
        self.assertAlmostEqual(summary["best_switch_delta"], 0.20)
        self.assertAlmostEqual(summary["oracle_gap"], 0.15)
        self.assertTrue(summary["conditional_worth_training"])
        self.assertFalse(summary["switch_ceiling_low"])
        self.assertEqual(summary["dose"]["RoiFeature"]["action"], "lower")
        self.assertTrue(summary["card"]["RoiFeature"]["prefer_top1"])
        self.assertTrue(summary["card"]["all"]["prefer_top1"])
        self.assertEqual(summary["dose"]["Box"]["action"], "flat")


if __name__ == "__main__":
    unittest.main()
