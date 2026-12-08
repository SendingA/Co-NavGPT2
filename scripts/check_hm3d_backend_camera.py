"""Fixed-pose Habitat RGB-D -> FireScene -> production smoke sensor smoke test; no images saved."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.fire_sensors.config import FireSensorConfig, VoxelSmokeConfig
from utils.fire_sensors.sensors.voxel_smoke import VoxelSmokeSensor
from utils.fire_world.scene import FireScene


def look_rotation(camera, target):
    f = np.subtract(target, camera)
    f /= np.linalg.norm(f)
    r = np.cross(f,[0.,1.,0.])
    r /= np.linalg.norm(r)
    return np.column_stack((r, np.cross(r,f), -f))


def capture(glb, camera, rotation, height, width, hfov, gpu):
    """Metric depth from a pinhole sensor at exactly the compound world's registered pose."""
    import habitat_sim
    import magnum as mn
    import quaternion
    opts = habitat_sim.SimulatorConfiguration()
    opts.scene_id = str(glb)
    opts.scene_dataset_config_file = str(ROOT/"data/scene_datasets/hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json")
    opts.enable_physics = False
    opts.gpu_device_id = gpu
    agent = habitat_sim.agent.AgentConfiguration()
    specs = []
    for name, kind in [("rgb",habitat_sim.SensorType.COLOR),("depth",habitat_sim.SensorType.DEPTH)]:
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type = name, kind
        s.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        s.resolution = mn.Vector2i(height,width)
        s.position = mn.Vector3(0.,0.,0.)
        s.hfov = mn.Deg(hfov)
        s.near, s.far = .025, 30.
        specs.append(s)
    agent.sensor_specifications = specs
    sim = habitat_sim.Simulator(habitat_sim.Configuration(opts,[agent]))
    try:
        state = habitat_sim.AgentState()
        state.position = camera
        state.rotation = quaternion.from_rotation_matrix(rotation)
        a = sim.initialize_agent(0,state)
        obs = sim.get_sensor_observations()
        rgb = np.ascontiguousarray(obs["rgb"][:,:,:3])
        depth = np.ascontiguousarray(obs["depth"])
        return rgb, depth, a.get_state()
    finally:
        sim.close()


def depth_registration(case, path, depth, K, pos, rotation):
    """Backproject optical-axis depth to the native shell, excluding the virtual pedestal."""
    mask = np.load(path/"solid.npy", allow_pickle=False)
    a,b = case["source"]["pedestal_box_xyz"]
    mask[tuple(slice(l,r) for l,r in zip(a,b))] = False
    yy,xx = np.indices(depth.shape)
    rays = np.stack(((xx-K.cx)/K.fx, (K.cy-yy)/K.fy, -np.ones_like(xx)),axis=-1)
    pts = pos + (rays @ rotation.T) * depth[...,None]
    idx = np.floor((pts-case["grid"]["origin_world_m"])/case["grid"]["voxel_m"]).astype(int)
    inside = (idx >= 0).all(axis=-1) & (idx < mask.shape).all(axis=-1) & np.isfinite(depth) & (depth>0)
    hits = mask[tuple(idx[inside].T)]
    return {"depth_hit_points_in_crop":int(len(hits)),
            "fraction_inside_scanned_solid_voxel": float(hits.mean()) if len(hits) else None}


def check(casepath, root, cfg):
    case = json.loads(casepath.read_text())
    h,w,hfov = 96,128,90.
    pos = np.array(case["beam"]["end_world_m"])
    target = np.array(case["beam"]["start_world_m"])
    R = look_rotation(pos,target)
    inv = json.loads((ROOT/"scenes"/case["scene_id"]/"inventory.json").read_text())
    glb = ROOT/inv["scene_glb"]
    rgb, depth, state = capture(glb,pos,R,h,w,hfov,cfg.gpu)
    valid = (depth>0) & np.isfinite(depth)
    if not valid.any() or np.std(rgb) < 1:
        raise ValueError("Empty Habitat reference view")
    K = SimpleNamespace(fx=w/(2*math.tan(math.radians(hfov)/2)), cx=(w-1)/2,cy=(h-1)/2)
    K.fy = K.fx
    out = {"scene_id":case["scene_id"], "plan_id":case["plan_id"],"clean_camera":"Habitat-Sim HM3D basis.glb, GPU",
           "gpu_id":cfg.gpu, "resolution_hw":[h,w], "hfov_deg":hfov,"camera_world_m":pos.tolist(),
           "target_world_m":target.tolist(),"clean_rgb_sha256":hashlib.sha256(rgb.tobytes()).hexdigest(),
           "clean_depth_sha256":hashlib.sha256(depth.tobytes()).hexdigest(), "valid_depth_fraction":float(valid.mean()),
           "median_valid_depth_m":float(np.median(depth[valid])),
           "registration":depth_registration(case,casepath.parent,depth,K,pos,R),"records":[]}
    if not out["registration"]["depth_hit_points_in_crop"] or out["registration"]["fraction_inside_scanned_solid_voxel"] < .9:
        raise ValueError(f"Depth-to-scan coordinate check failed: {out['registration']}")
    sensor_cfg = FireSensorConfig(voxel=VoxelSmokeConfig(n_steps=64,render_scale=1.0,
                                render_backend="torch",render_device=f"cuda:{cfg.gpu}",smoke_k_ext=4.))
    catalogs = {name: root/"timelines"/name for name in ("fds", "fireworld")}
    if getattr(cfg, "nist_root", None) is not None:
        catalogs["fireworld_nist"] = cfg.nist_root
    for backend, catalog in catalogs.items():
        args = SimpleNamespace(fire_sim_backend=backend,fire_backend_root=catalog,
                               fire_world_plan_id=case["plan_id"], fire_clock_mode="step")
        config = SimpleNamespace(SIMULATOR=SimpleNamespace(SCENE=str(glb)))
        scene = FireScene.from_args(args,config)
        sensor = VoxelSmokeSensor(sensor_cfg, camera_K=K, scene=scene)
        camera,R_cam = scene.camera_pose(state)
        np.testing.assert_allclose(camera,pos,atol=1e-5)
        np.testing.assert_allclose(R_cam,R,atol=1e-5)
        for t in [0., case["duration_s"]/2]:
            result = sensor.process(rgb,depth,agent_state=state,t_sim_s=t)
            image = result["image"]
            assert image.shape == rgb.shape
            for k in ["image","thermal_temperature","transmittance","flame_mask"]:
                if not np.isfinite(result[k]).all():
                    raise ValueError(f"Non-finite {k} in {backend}")
            delta = np.abs(image.astype(float)-rgb)
            quant = {"backend":backend,"time_s":t,"frame_index":result["render_frame_index"],
                     "fire_renderer":result["render_backend"],"device":result["render_device"],
                     "rgb_mean_abs_change_0_255":float(delta.mean()), "rgb_pixels_delta_gt2_fraction":float((delta.max(axis=-1)>2).mean()),
                     "transmittance_mean": float(result["transmittance"].mean()),
                     "transmittance_min": float(result["transmittance"].min()),
                     "thermal_peak_c":float(result["thermal_temperature"].max()),
                     "flame_mask_peak":float(result["flame_mask"].max())}
            if t == 0 and (quant["rgb_pixels_delta_gt2_fraction"] or
                           abs(quant["transmittance_mean"]-1.) > 1e-4 or
                           abs(quant["thermal_peak_c"]-scene.ambient_c) > .1):
                raise ValueError(f"Unlit reference did not match ambient: {quant}")
            # A nonzero continuous optical field can quantize to <=2 RGB levels.
            # Keep the RGB contrast metric in the report; it is not a wiring test.
            if t > 0 and (quant["transmittance_min"] >= 1.-1e-6 or
                          quant["thermal_peak_c"] <= scene.ambient_c):
                raise ValueError(f"No optical attenuation or thermal response: {quant}")
            out["records"].append(quant)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path, default=ROOT/"outputs/validation/hm3d_fds_backend_v2")
    p.add_argument("--gpu",type=int, default=0)
    p.add_argument("--nist-root", type=Path, help="Include a third tagged fireworld_nist timeline catalog")
    p.add_argument("--output", type=Path, help="Write to a fresh JSON (required with --nist-root)")
    cfg = p.parse_args()
    if cfg.nist_root is not None and cfg.output is None:
        p.error("use --output with --nist-root to preserve the original paired result")
    if cfg.output is not None and cfg.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing evidence at {cfg.output}")
    cases = sorted((cfg.root/"cases").glob("*/case.json"))
    if not cases:
        raise ValueError("No HM3D cases found")
    report = {"scope":"Single real Habitat clean RGB-D view through the registered optical beam, two times per backend; sensor-path/registration QA only, not camera validation or navigation evaluation.",
              "cases":[check(cp,cfg.root,cfg) for cp in cases]}
    out = cfg.output or cfg.root/"sensor_qa.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(out)
