import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import extract_kitchen_upper_tc as tc


class KitchenUpperTCTest(unittest.TestCase):
    def test_wrong_workbook_cannot_masquerade_as_case(self):
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError,"ZIP hash mismatch"):
                tc.extract(b"different experiment",Path(temp))

    @unittest.skipUnless((tc.OUT/"measured_upper_tc.csv").exists(),"NIST kitchen extraction unavailable")
    def test_real_channels_timing_and_recorded_derived_quantity(self):
        path=tc.OUT/"measured_upper_tc.csv"
        metadata=json.loads((tc.OUT/"measured_upper_tc_source.json").read_text())
        self.assertEqual(tc.sha(path.read_bytes()),metadata["sha256"])
        with path.open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual([int(r["time_s"]) for r in rows],list(range(-217,5170)))
        self.assertTrue(all(int(r["quality_valid"])==1 for r in rows))
        self.assertTrue(all(int(r["time_s"])==int(r["workbook_elapsed_s"])-217 for r in rows))
        self.assertLess(max(abs(sum(float(r[x]) for x in tc.TC)/4-float(r["measured_c"])) for r in rows),.1)
        self.assertEqual(len(metadata["events"]),11)
        self.assertLessEqual(max(abs(e["difference_s"]) for e in metadata["events"]),.2)
        self.assertEqual(metadata["events"][3]["workbook_label"],"Pan oil fire Ignition")
        self.assertEqual(metadata["events"][3]["daq_aligned_s"],1051)


if __name__=="__main__":
    unittest.main()
