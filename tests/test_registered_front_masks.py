import unittest
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scripts.compare_registered_front_masks import compare


def sample():
    m=np.zeros((3,2,3),bool)
    m[0,0,:2]=True; m[1,0,1:]=True
    return dict(mask=m,times_s=[0.,1.,2.],axes=["z","x"],origin_m=[0.,0.],spacing_m=[.2,.5],
                frame_id="room_plane_clock_A",definition_id="test",temporal_kind="instantaneous",
                observable="surface_material")


class TestRegisteredMasks(unittest.TestCase):
    def test_npz_cli(self):
        script=Path(__file__).resolve().parents[1]/"scripts/compare_registered_front_masks.py"
        with tempfile.TemporaryDirectory() as td:
            directory=Path(td); a=directory/"a.npz"; b=directory/"b.npz"
            np.savez_compressed(a,**sample());np.savez_compressed(b,**sample())
            res=subprocess.run([sys.executable,str(script),str(a),str(b)],
                               cwd=directory,capture_output=True,check=True,text=True)
            self.assertEqual(json.loads(res.stdout)["mean_frame_iou_nonempty"],1.)
            self.assertEqual(set(directory.iterdir()),{a,b})

    def test_exact_and_empty(self):
        a=sample(); r=compare(a,a)
        self.assertEqual(r["mean_frame_iou_nonempty"],1.)
        self.assertEqual(r["n_nonempty_iou_frames"],2)
        self.assertAlmostEqual(r["frames"][0]["reference_measure"],.2)
        self.assertIsNone(r["frames"][2]["iou"])
        self.assertEqual(r["mean_frame_abs_measure_error"],0.)

    def test_shift_and_visibility(self):
        a,b=sample(),sample(); b["mask"][0,0]=[0,1,1]
        self.assertAlmostEqual(compare(a,b)["frames"][0]["iou"],1/3.)
        # Hide the disagreement on one side. Outside the jointly visible region does not count.
        b["valid_mask"]=np.ones_like(b["mask"])
        b["valid_mask"][0,0,0]=False; b["valid_mask"][1]=False
        r=compare(a,b)
        self.assertEqual(r["frames"][0]["iou"],.5)
        self.assertAlmostEqual(r["frames"][0]["abs_measure_error"],.1)
        self.assertEqual(r["frames"][1]["status"],"no_common_visibility")
        self.assertEqual(r["n_common_visible_frames"],2)

    def test_registration_timestamps_and_semantics(self):
        a=sample()
        for k,v in (("origin_m",[.01,0]),("spacing_m",[.2,1]),("axes",["x","z"]),
                    ("frame_id","another_clock"),("definition_id","another_target"),
                    ("observable","camera_rectified_surface")):
            with self.assertRaises(ValueError): compare(a,dict(a,**{k:v}))
        b=dict(a,times_s=[0.,1.01,2.],frame_known=[0,1,1])
        r=compare(a,b)
        self.assertEqual(r["n_common_visible_frames"],1)
        self.assertEqual(r["n_exact_time_matches"],2)
        self.assertEqual(r["frames"][0]["status"],"frame_unknown")
        self.assertEqual(r["common_visible_frame_fraction_of_union"],.25)

    def test_volume_pixels_and_cumulative(self):
        a=sample(); b=dict(a,mask=a["mask"][:,:,:,None],observable="gas_occupancy",axes=["z","x","y"],
                           origin_m=[0,0,0],spacing_m=[.2,.5,.3])
        r=compare(b,b); self.assertEqual(r["measure_unit"],"m3")
        self.assertAlmostEqual(r["frames"][0]["reference_measure"],.06)
        image=dict(a,observable="camera_pixels",origin_px=[0,0],spacing_px=[1,1])
        self.assertEqual(compare(image,image)["measure_unit"],"px2")
        c=dict(a,temporal_kind="cumulative")
        with self.assertRaises(ValueError): compare(c,c)  # known occupied becomes known empty
        c["mask"]=np.maximum.accumulate(c["mask"],axis=0)
        self.assertEqual(compare(c,c)["mean_frame_iou_nonempty"],1.)


if __name__=="__main__":
    unittest.main()
