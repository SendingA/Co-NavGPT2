import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.export_physics_v4_timeline import export, ROOT
from scripts.measure_fireworld_flame_extent import measure
from utils.fire_world.runtime import FireWorld
from utils.fire_world.surface_runtime import SurfaceTimeline


class RuntimeExport(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);self.d=Path(d.name)
        self.sh=(8,6,5);v=.1;self.t=np.array([0,10,20,60],np.float32)
        self.native=self.d/"native/timeline.npz";self.native.parent.mkdir()
        self.fuel=ROOT/"configs/fire_world/material_nrc_heptane_v1.json"
        meta={"shape":self.sh,"voxel_m":v,"origin":[0,0,0],"ambient_c":20.}
        shape=(4,*self.sh);self.flame=np.zeros(shape,np.float16)
        self.flame[:,3,1:3,2]=.5  # two vertical gas cells occupy only one XZ projection cell
        np.savez_compressed(self.native,times=self.t,flame=self.flame,smoke=np.full(shape,.2,np.float16),
            temp=np.full(shape,25,np.float16),meta_json=np.array(json.dumps(meta)))
        self.spec={"mechanical_ventilation":"off","ambient_c":20.,"bounds_xyz_m":[0,0,0,.8,.6,.5],
            "source_xyz_m":[.3,.1,.2],"door_area_m2":0.,"source_schedule":[[0.,0.],[60.,0.]]}
        self.room=self.d/"room.json";self.room.write_text(json.dumps(self.spec))
        a=np.ones(self.sh,bool);a[:,0,:]=False;self.air=self.d/"air.npy";np.save(self.air,a)
        f=np.zeros(self.sh,np.int8);f[1:7,0,2]=2;self.faces=self.d/"face.npy";np.save(self.faces,f)
        self.force=self.d/"forced.npy";forced=np.zeros(shape,bool);forced[:2,1,0,2]=True;np.save(self.force,forced)

    def test_end_to_end_explicit_source_not_reported(self):
        dest=self.d/"new/s/p"
        export(self.native,self.room,self.fuel,self.air,dest,smoke="v3",faces=self.faces,forced=self.force)
        w=FireWorld.load("s","p",self.d/"new");np.testing.assert_array_equal(w.flame,self.flame)
        self.assertTrue((w.temp[:,:,0,:]==25).all());self.assertTrue((w.temp[:,:,1:,:]==20).all())
        self.assertTrue((w.smoke[:,:,1:,:]==0).all());self.assertTrue((w.smoke[:,:,0,:]==np.float16(.2)).all())
        s=SurfaceTimeline(dest);a,b=s.masks(10);self.assertFalse(a[0]);self.assertTrue(a[1])
        self.assertEqual(s.areas_m2(2),(0.,0.));self.assertTrue((a<=b).all())
        self.assertGreater(s.areas_m2(60)[1],.01);self.assertTrue(np.isnan(s.first_arrival_s[0]))
        with self.assertRaises(ValueError): s.masks(61)
        with self.assertRaises(ValueError): export(self.native,self.room,self.fuel,self.air,dest)

    def test_reject_unregistered_or_missing_inputs(self):
        dest=self.d/"no";base=(self.native,self.room,self.fuel,self.air,dest)
        with self.assertRaises(ValueError):export(*base,faces=self.faces)
        self.assertFalse(dest.exists())
        self.spec["door_area_m2"]=.1;self.room.write_text(json.dumps(self.spec))
        with self.assertRaises(ValueError):export(*base)
        self.spec["door_span_y_m"]=[0,.3];self.room.write_text(json.dumps(self.spec))
        bad=np.load(self.faces);bad[0,-1,0]=2;np.save(self.d/"bad.npy",bad)
        with self.assertRaises(ValueError):export(*base,faces=self.d/"bad.npy",unforced=True)
        export(*base,faces=self.faces,unforced=True,smoke="door-v4")
        self.assertEqual(SurfaceTimeline(dest).areas_m2(60),(0.,0.))

    def test_projection_has_area_not_volume(self):
        sample=measure(self.native,thresholds=(.1,.8))
        self.assertEqual(len(sample),8)
        for row in sample:
            n=row["threshold"]==.1
            self.assertAlmostEqual(row["gas_proxy_xz_projected_area_m2"],.01*n)
            self.assertAlmostEqual(row["gas_proxy_volume_m3"],.002*n)


if __name__=="__main__":unittest.main()
