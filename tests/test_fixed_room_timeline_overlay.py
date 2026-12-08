import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.export_fixed_room_timeline import ROOT, export
from utils.fire_world.runtime import FireWorld


class TimelineExportTest(unittest.TestCase):
    def test_opt_in_masked_export_and_loader(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); source=d/"native"; source.mkdir()
            meta={"shape":[5,4,4],"voxel_m":1.,"origin":[0,0,0],"ambient_c":25.}
            shp=(3,5,4,4); rng=np.random.default_rng(3)
            fields={k:rng.random(shp).astype("float16") for k in ("smoke","flame","temp")}
            times=np.array([0.,30.,75.],dtype=np.float32)
            np.savez_compressed(source/"timeline.npz",times=times,**fields,meta_json=np.array(json.dumps(meta)))
            spec={"bounds_xyz_m":[1.,0.,0.,4.,3.,3.],"source_xyz_m":[2.,1.,1.],
                  "mechanical_ventilation":"off","source_schedule":[[0.,0.],[5.,.1]],"door_area_m2":1.8}
            room=d/"room.json"; room.write_text(json.dumps(spec))
            air=np.zeros(shp[1:],dtype=bool); air[1:4,:3,:3]=True; air[1,0,0]=False
            mf=d/"mask.npy";np.save(mf,air)
            profile=ROOT/"configs/fire_world/fixed_smoke_v1.json"
            dest=d/"corrected"/"scene"/"plan"
            rec=export(source/"timeline.npz",room,profile,dest,mf)
            w=FireWorld.load("scene","plan",dest.parent.parent)
            for k in ("temp","flame"):np.testing.assert_array_equal(getattr(w,k),fields[k])
            np.testing.assert_array_equal(w.times,times)
            np.testing.assert_array_equal(w.smoke[:,~air],fields["smoke"][:,~air])
            self.assertTrue((w.smoke[0][air]==0).all())
            self.assertTrue((w.smoke[-1][air]>0).any())
            self.assertEqual(int(air.sum()),rec["modified_cells_per_frame"])
            with self.assertRaises(ValueError):export(source/"timeline.npz",room,profile,dest,mf)
            spec["mechanical_ventilation"]="on";room.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):export(source/"timeline.npz",room,profile,d/"bad",mf)
            self.assertFalse((d/"bad").exists())
            with np.load(source/"timeline.npz") as src:
                np.testing.assert_array_equal(src["smoke"],fields["smoke"])


if __name__=="__main__":
    unittest.main()
