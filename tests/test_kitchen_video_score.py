import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.check_kitchen_comparison_video import score_tc


class ScoreTests(unittest.TestCase):
    def test_uses_physical_seconds_without_crossing_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)
            np.savez(work/"fireworld_section.npz", times_s=[0,12],upper_tc_mean_c=[25,25])
            with (work/"measured_upper_tc.csv").open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(("time_s","measured_c","quality_valid"))
                for t in (0,1,2,3,4,10,11,12):
                    w.writerow((t,20,int(t!=3)))
            s=score_tc(work)["windows"]["all_paired_seconds"]
            self.assertEqual(s["n"],7)
            self.assertEqual(s["mae_c"],5.)
