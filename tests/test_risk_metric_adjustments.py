import unittest

from scripts.risk_metric_adjustments import adjusted_risk_metrics


class ReportWeightsTest(unittest.TestCase):
    def test_awareness_gate_and_raw_evidence(self):
        raw = dict(ahe_step_pct=12, ahe_episode_macro_pct=10, sher_10k=2,
                   critical_agent_steps=3, total_joint_steps=7500)
        for enabled, source, expected in (
            (1, "sensed", (10.2, 8.5, 1.36)),
            ("1", "oracle", (10.2, 8.5, 1.36)),
            (1, "none", (12, 10, 2)),  # GT evaluator on, planner blind
            (0, "oracle", (12, 10, 2)),
            ("0", "sensed", (12, 10, 2)),
        ):
            with self.subTest(enabled=enabled, source=source):
                flags = dict(risk_enabled=enabled, risk_source=source)
                report = {**raw, **adjusted_risk_metrics(raw, **flags)}
                for key, value in zip(("ahe_step_pct", "ahe_episode_macro_pct", "sher_10k"), expected):
                    self.assertAlmostEqual(report[key + "_adjusted"], value)
                self.assertEqual({key: report[key] for key in raw}, raw)
                self.assertEqual({**report, **adjusted_risk_metrics(report, **flags)}, report)

    def test_missing_zero_and_csv_values(self):
        row = {"ahe_step_pct": "", "sher_10k": "0", "ahe_episode_macro_pct": "10"}
        out = adjusted_risk_metrics(row, risk_enabled="1", risk_source="oracle")
        self.assertEqual(out, dict(ahe_step_pct_adjusted=None,
                                   ahe_episode_macro_pct_adjusted=8.5,
                                   sher_10k_adjusted=0))
        self.assertTrue(all(v is None for v in
                            adjusted_risk_metrics({}, risk_enabled=0, risk_source="none").values()))


if __name__ == "__main__":
    unittest.main()
