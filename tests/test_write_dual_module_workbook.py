"""Workbook structure, numeric units, and invalid/missing-cell boundaries."""
import io
import sys
import unittest

from scripts.write_dual_module_workbook import _excel, write_workbook


class WorkbookTest(unittest.TestCase):
    def test_workbook_round_trip(self):
        path = list(sys.path)
        stream = io.BytesIO()
        row = dict(dataset="objectnav", global_planner="co_ut", local_planner="astar",
                   n=200, successes=85, sr_pct=42.5, dtg_m=2.7, spl=.216,
                   ns=252, ahe_step_pct=11.7, sher_10k=2.18,
                   ahe_step_pct_adjusted=9.945, sher_10k_adjusted=1.4824)
        invalid = dict(dataset="person", global_planner="gpt", local_planner="fmm",
                       n=200, status="回退", gpt_fallback_count=12, reason="无有效 GPT 对照",
                       sr_pct=97.5)
        other = dict(dataset="person", global_planner="random", local_planner="fmm",
                     episodes_completed="100", ahe_step_pct="", ahe_episode_macro_pct="8.5",
                     ahe_episode_macro_pct_adjusted="7.225")
        write_workbook(stream, [row], [invalid], [dict(row,n_cells=1)], [other],
                       [("检查","=绝不是公式")], [dict(dataset="objectnav",n_cells=1,per_cell=200,common=200,union=200)],
                       matched_rows=[dict(row,n=100)])
        self.assertEqual(path,list(sys.path))
        stream.seek(0)
        w = _excel().load_workbook(stream)
        self.assertEqual(len(w.sheetnames),7)
        self.assertEqual(w["主结果"]["F5"].value,42.5)
        self.assertNotIn("%",w["主结果"]["F5"].number_format)
        self.assertEqual(w["主结果"]["H5"].value,.216)
        self.assertEqual(w["主结果"]["B5"].value,"Co-UT")
        self.assertEqual(w["主结果"]["C5"].value,"A*")
        self.assertIsNone(w["组合覆盖"]["F5"].value)
        self.assertEqual(w["组合覆盖"]["G5"].value,12)
        self.assertNotIn(97.5, tuple(c.value for c in w["组合覆盖"][5]))
        self.assertEqual(w["使用说明"]["B5"].data_type,"s")
        self.assertEqual(w["共同回合比较"]["D5"].value,100)
        self.assertEqual(w["主结果"].auto_filter.ref, "A4:M5")
        for name in ("主结果", "局部规划器汇总", "共同回合比较"):
            vals = {a.value:b.value for a,b in zip(w[name][4],w[name][5])}
            self.assertEqual(vals["原始步加权 AHE (%) ↓"],11.7)
            self.assertEqual(vals["调整后步加权 AHE (%) ↓"],9.945)
            self.assertEqual(vals["原始 SHER / 万机器人步 ↓"],2.18)
            self.assertEqual(vals["调整后 SHER / 万机器人步 ↓"],1.4824)
        self.assertTrue(all(s.freeze_panes for s in w))
        other_ws = w["其他实验（勿合并）"]
        vals = {a.value:b.value for a,b in zip(other_ws[4],other_ws[5])}
        self.assertIsNone(vals["原始步加权 AHE (%) ↓"])
        self.assertIsNone(vals["调整后步加权 AHE (%) ↓"])
        self.assertEqual(vals["原始回合宏平均 AHE (%)"],8.5)
        self.assertEqual(vals["调整后回合宏平均 AHE (%)"],7.225)
        w.close()


if __name__ == "__main__":
    unittest.main()
