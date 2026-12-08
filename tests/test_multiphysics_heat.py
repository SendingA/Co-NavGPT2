import csv
import json
import unittest

import numpy as np

from scripts.score_multiphysics_heat import CASES, OUT, cc, event, missing_channel, score


class HeatMetrics(unittest.TestCase):
    def test_sustained_threshold_and_censor(self):
        t=np.arange(0,50,10)
        obs=np.array([0,20,0,20,22])
        self.assertEqual(event(t,obs),30)
        self.assertEqual(event(t,np.array([0,0,20,0,21])),None)
        m=score(t,obs,np.zeros(5))
        self.assertEqual(m["event_class"],"miss")
        self.assertIsNone(m["absolute_timing_error_s"])
        self.assertEqual(score(t,np.zeros(5),obs)["event_class"],"false_alarm")
        self.assertEqual(score(t,np.zeros(5),np.zeros(5))["event_class"],"neither")
        self.assertEqual(score(t,obs,obs)["absolute_peak_error_c"],0)
        self.assertRaises(ValueError,event,np.array([0,10,30]),np.ones(3))

    def test_missing_official_channel(self):
        self.assertTrue(missing_channel(np.array([999,0,0])))
        self.assertFalse(missing_channel(np.array([999,400,390])))
        self.assertFalse(missing_channel(np.array([18,0,0])))

    @unittest.skipUnless((OUT/"case_scores.csv").is_file(),"run native validation first")
    def test_observable_parity_and_coverage(self):
        with (OUT/"case_scores.csv").open() as f: rows=list(csv.DictReader(f))
        with (OUT/"coverage.csv").open() as f: coverage=list(csv.DictReader(f))
        for c in CASES:
            valid=sum(r["case"]==c and r["status"]=="coordinate_match" for r in coverage)
            self.assertEqual(valid,58 if c=="14" else 59)
            seal=json.loads((OUT/f"prediction_{c}.json").read_text())
            self.assertEqual(cc.old.sha(OUT/f"prediction_{c}.csv"),seal["prediction_sha256"])
            self.assertTrue(seal["native_legacy_beam_bitwise_identical"])
            cohort=[r for r in rows if r["case"]==c and r["scope"]=="coordinate_matched" and r["window"]=="full"]
            self.assertEqual(len(cohort),2)
            for r in cohort:
                self.assertEqual(sum(int(r[x]) for x in ("hit","miss","false_alarm","neither")),valid)

if __name__=="__main__": unittest.main()
