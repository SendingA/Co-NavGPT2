import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np

from utils.fire_world.backend import backend_catalog, backend_root, uses_backend_catalog
from utils.fire_world.plan_selection import resolve_project_path
from utils.fire_world.scene import FireScene


def load_compare():
    path = Path(__file__).resolve().parents[1] / "scripts/compare_hm3d_fire_backends.py"
    spec = importlib.util.spec_from_file_location("compare_hm3d_backend",path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timeline(root,s,p,b):
    out=root/s/p
    out.mkdir(parents=True)
    a=np.ones((2,3,4,5),np.float16)
    meta=dict(backend=b,scene_id=s,plan_id=p,voxel_m=.2,origin=[1,2,3],shape=[3,4,5],
              ambient_c=20,smoke_k_ext_per_m=4.,fds=dict(smoke_k_ext_per_m=4.))
    (out/"timeline_meta.json").write_text(json.dumps(meta))
    np.savez(out/"timeline.npz",temp=a*23,smoke=a*.1,flame=a*.05,times=np.array([0.,1.]))


class BackendTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_runtime_strict_selection_and_shape(self):
        timeline(self.root,"A","same","nist_fds")
        timeline(self.root,"B","same","nist_fds")
        args = NS(fire_backend_root=self.root,fire_sim_backend="fds",fire_clock_mode="step")
        self.assertEqual(sorted(backend_catalog(args)), ["A","B"])
        scene = FireScene.from_args(args,NS(habitat=NS(simulator=NS(scene="val/A/A.basis.glb"))))
        self.assertEqual((scene.backend,scene.plan_id,scene.shape),("fds","same",(3,4,5)))
        self.assertTrue(np.all(scene.query(1)[2]==23))
        args.fire_backend_scene="B"
        with self.assertRaisesRegex(ValueError,"active Habitat"):
            backend_catalog(args,"A")
        args.fire_sim_backend="fireworld"
        with self.assertRaisesRegex(ValueError,"wrong backend"):
            backend_catalog(args)
        args.fire_sim_backend="fds"
        args.fire_world_smoke_k_ext=2.
        with self.assertRaisesRegex(ValueError,"optical scale"):
            backend_catalog(args)

    def test_explicit_plan_no_fallback(self):
        timeline(self.root,"A","one","nist_fds")
        timeline(self.root,"A","two","nist_fds")
        args=NS(fire_backend_root=self.root,fire_sim_backend="fds")
        with self.assertRaisesRegex(ValueError,"multiple"):
            backend_catalog(args)
        args.fire_world_plan_id="missing"
        with self.assertRaises(FileNotFoundError):
            backend_catalog(args)
        args.fire_world_plan_id="one"
        self.assertEqual(backend_catalog(args)["A"].name,"one")

    def test_nist_calibrated_version_uses_separate_catalog(self):
        self.assertFalse(uses_backend_catalog(NS()))
        self.assertEqual(backend_root(NS(fire_sim_backend="fds")), resolve_project_path("outputs/fds"))
        args = NS(fire_sim_backend="fireworld_nist", fire_backend_scene="A")
        self.assertTrue(uses_backend_catalog(args))
        self.assertEqual(backend_root(args), resolve_project_path(
            "outputs/validation/hm3d_fireworld_nist_v1/timelines/fireworld_nist"))
        args.fire_backend_root = self.root
        with self.assertRaisesRegex(FileNotFoundError, "no matching"):
            backend_catalog(args)
        timeline(self.root, "A", "plan", "fireworld_nist")
        cfg = NS(habitat=NS(simulator=NS(scene="val/A/A.basis.glb")))
        self.assertEqual(FireScene.from_args(args, cfg).backend, "fireworld_nist")
        args.fire_world_smoke_k_ext = 2.
        with self.assertRaisesRegex(ValueError, "optical scale"):
            backend_catalog(args)
        args.fire_world_smoke_k_ext = 4.
        for other in ("fireworld", "fds"):
            args.fire_sim_backend = other
            with self.assertRaisesRegex(ValueError, "wrong backend"):
                backend_catalog(args)

    def test_exact_beer_lambert_and_time_alignment(self):
        cmp=load_compare()
        solid=np.zeros((4,3,2),bool)
        k=np.full((2,*solid.shape),.32)
        beam=dict(start_index_xyz=[3,2,1],end_index_xyz=[0,2,1])
        np.testing.assert_allclose(cmp.beam_transmittance(k,beam,solid,.5),np.exp(-.32*1.5))
        solid[1,2,1]=True
        with self.assertRaisesRegex(ValueError,"obstructed"):
            cmp.beam_transmittance(k,beam,solid,.5)
        np.testing.assert_allclose(cmp.align(np.array([0.,2.]),k*np.array([0,1])[:,None,None,None],
                                            np.array([0.,1.,2.]))[1],.16)
        with self.assertRaisesRegex(ValueError,"coverage"):
            cmp.align(np.array([0.,2.]),k,np.array([0.,3.]))
