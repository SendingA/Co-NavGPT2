"""Check the NIST-transfer timeline in the same four-step person episode as the original two backends."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "outputs/validation/hm3d_fireworld_nist_v1"
PAIRED = ROOT / "outputs/validation/hm3d_fds_backend_v2/nav_check"


def run(args):
    scene, plan = "4ok3usBNeis", "reference_burner_v1"
    timeline = args.catalog / scene / plan / "timeline.npz"
    if not timeline.is_file():
        raise FileNotFoundError(timeline)
    gpu = str(args.gpu)
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable, "main.py", "--config", str(PAIRED / "short_person.yaml"),
        "--max_episodes", "1", "--num_agents", "1", "--seed", "1", "--nav_mode", "nearest",
        "--local_planner", "fmm", "--gpu_id", gpu, "--fire_world", "1",
        "--fire_sim_backend", "fireworld_nist", "--fire_backend_root", str(args.catalog.resolve()),
        "--fire_backend_scene", scene, "--fire_world_plan_id", plan,
        "--fire_apply_to_obs", "1", "--use_thermal_perception", "1", "--fire_clock_mode", "step",
        "--fire_steps_per_unit", "1", "--fire_seconds_per_unit", "5", "--fire_render_backend", "torch",
        "--fire_render_device", f"cuda:{gpu}", "--risk_enabled", "1", "--risk_source", "oracle",
        "--risk_save_every", "0", "--risk_save_traces", "0", "--fire_save_every", "0",
        "--fire_save_npz", "0", "--print_images", "0", "--visualize", "0",
        "--save_intermediate_results", "0", "--save_episode_metrics", "1",
        "--save_resume_checkpoints", "1", "--dump_location", str(work/"navigation"),
        "--fire_dump_dir", str(work/"sensors"), "--risk_dump_dir", str(work/"risk"),
    ]
    env = dict(CONAV_NAV_CONFIG_DIR=str(ROOT/"configs"), MAGNUM_LOG="quiet",
               HABITAT_SIM_LOG="quiet", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (work/"navigation.log").open("w") as sink:
        subprocess.run(command, cwd=ROOT, env={**os.environ, **env},
                       stdout=sink, stderr=subprocess.STDOUT, check=True)
    log = (work/"navigation.log").read_text()
    resume = json.loads((work/"navigation/metrics/resume_state.json").read_text())
    rows = (work/"navigation/metrics/episode_metrics.jsonl").read_text().splitlines()
    samples = re.findall(r"^\[risk\] source=oracle\s+.*?samples=(\d+)", log, flags=re.M)
    if (len(rows) != 1 or samples != ["4"] or resume["episodes_completed"] != 1
            or resume["metric_contract"] != "fireworld-risk-v4:fireworld_nist-baked"
            or f"FireScene(backend=fireworld_nist scene={scene} plan={plan} " not in log
            or f"[fire_render] backend=torch device=cuda:{gpu}" not in log):
        raise ValueError("navigation/checkpoint evidence does not attest the requested run")
    row = json.loads(rows[0])
    for baseline in ("fds", "fireworld"):
        ref_path = PAIRED / baseline / "navigation/metrics/episode_metrics.jsonl"
        ref = json.loads(ref_path.read_text())
        for k in ("episode_id", "scene_id", "fire_plan_id", "risk_source"):
            if row[k] != ref[k]:
                raise ValueError(f"comparison episode mismatch vs {baseline}: {k}")
    if row["metrics"]["num_steps"] != 4 or row["risk_source"] != "oracle":
        raise ValueError("unexpected actions or risk source")
    if any(p.suffix.lower() in {".ppm",".png",".jpeg",".jpg",".webp",".gif",".mp4"} for p in work.rglob("*")):
        raise ValueError("unexpected saved image/video in result directory")
    result = {"scope":"One four-action integration check; not a navigation-performance evaluation.",
              "backend":"fireworld_nist","scene_id":scene, "plan_id":plan,"episode_id":row["episode_id"],
              "paired_baselines":["fireworld","fds"],"actions":4,"risk_samples":4,"exit_code":0,
              "metric_contract":resume["metric_contract"], "renderer":f"torch cuda:{gpu}",
              "images_saved":0,"checkpoint":"navigation/metrics/resume_state.json",
              "command":command,"env":env}
    evidence = work/"completion.json"
    evidence.write_text(json.dumps(result, indent=2)+"\n")
    print(evidence)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=EXPERIMENT/"timelines/fireworld_nist")
    parser.add_argument("--output", type=Path, default=EXPERIMENT/"nav_check",
                        help="New directory; existing results are never overwritten.")
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args())
