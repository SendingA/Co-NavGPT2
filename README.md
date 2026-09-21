# Semantic Navigation

The `semantic` branch provides normal indoor ObjectNav with RGB-D perception,
semantic mapping and cooperative multi-agent frontier exploration. The default
is `co_ut` global planning with FMM local navigation; it needs no language-model
API key. Fire simulation, hazard sensors, fire plans and risk evaluation are
removed from this branch.

## Setup

Clone this repository, select the `semantic` branch and run commands from the
repository root. Use Linux, an NVIDIA GPU with CUDA support, and an OpenGL/EGL
runtime for Habitat rendering.

```bash
git switch semantic
PROJECT_ROOT="$PWD"
conda create -n semantic python=3.9 cmake=3.14.0 -y
conda activate semantic
conda install -y pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    pytorch-cuda=11.8 -c pytorch -c nvidia
conda install -y habitat-sim=0.3.3 withbullet -c conda-forge -c aihabitat
python -m pip install -r requirements.txt
python -m pip install numpy==1.26.4 opencv-python==4.10.0.84 \
    open3d==0.19.0 scikit-image==0.24.0 omegaconf==2.3.1 \
    ultralytics==8.4.88 numpy-quaternion==2023.0.4
```

The multi-agent action/observation contract requires the supplied Habitat-Lab
0.3.3 patch. It implements simulator agent starts, actions and navigation
measurements, and is still needed for normal navigation.

```bash
HABITAT_LAB_ROOT="/path/to/habitat-lab-0.3.3"
git clone https://github.com/facebookresearch/habitat-lab.git "$HABITAT_LAB_ROOT"
git -C "$HABITAT_LAB_ROOT" checkout 094d6be2f9d057e4781a68ae792132895fd4d3d0
git -C "$HABITAT_LAB_ROOT" apply "$PROJECT_ROOT/ref/habitat_lab_0.3.3_firenav.patch"
python -m pip install -e "$HABITAT_LAB_ROOT/habitat-lab"
```

Place the YOLO-World and MobileSAM weights at `yolov8l-world.pt` and
`mobile_sam.pt` in the repository root. Obtain the HM3D scenes and ObjectNav
episodes under their original data licenses. The default config expects:

```text
data/
  datasets/objectnav_hm3d_v2/val/val.json.gz
  datasets/objectnav_hm3d_v2/val/content/<scene>.json.gz
  scene_datasets/hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json
  scene_datasets/hm3d_v0.2/val/<scene-directory>/...
```

Use `--dataset_path`, `--scenes_dir` and `--scene_dataset` to override these
locations. Humanoid and robot URDF assets are optional: both are disabled by
default. Dataset files, weights and generated outputs are excluded from Git.

## Run navigation

Two robots, one episode, normal RGB-D observations:

```bash
python main.py --num_agents 2 --max_episodes 1 \
    --nav_mode co_ut --local_planner fmm \
    --dump_location outputs/semantic_navigation
```

Single robot:

```bash
python main.py --num_agents 1 --max_episodes 1 \
    --nav_mode nearest --dump_location outputs/semantic_single
```

For a short installation check, add `--max_episode_steps 10`. This deliberately
truncates episodes and must not be used as a full benchmark result. The normal
config allows 500 steps per episode. Add `--print_images 1` to save observation
and map frames; `--visualize 1` requires a desktop display.

- Global planners: `co_ut` (default), `nearest`, `fill`, `random`, or optional
  `gpt`. VLM model/backend settings come from `configs/vlm.json`; the current
  `codex_api` backend uses your local `VLM_API_KEY` through the official Codex
  runtime. See [VLM API setup and checks](docs/codex_api_vlm.md).
- Local planners: FMM (default), A*, or optional checkpoint-based RL/PointNav.
  See [local planner settings](docs/local_planner_baselines.md).
- `--fmm_backend auto` uses the navigation mesh first and FMM as a fallback;
  `--fmm_backend grid` explicitly uses occupancy-grid FMM.
- `co_ut` scores a frontier by its size minus `--cost_utility_lambda` times
  robot distance in map cells. The default coefficient is `0.5`.
- Classical planners use robot-local frontier candidates and reserve selected
  physical frontier regions to reduce duplicate assignments. The optional GPT
  planner uses the shared map.

Run `python main.py --help` for the available arguments. Removed fire and hazard
arguments are rejected, so old commands cannot silently enable those features.

## Outputs and evaluation

Under `--dump_location`, navigation writes:

```text
logs/<nav_mode>/output.log
metrics/resume_state.json
dump/<nav_mode>/episodes/<rank>/eps_rgbd_<episode>/
dump/<nav_mode>/episodes_multi/<rank>/eps_<episode>/
```

Image directories are populated when `--print_images 1` is enabled. Metrics use
the installed patched Habitat task contract, including STOP, Success, SPL,
SoftSPL and navigation steps. Record the config, agent count, seed and episode
set when comparing results. A multi-agent run is not directly interchangeable
with a single-agent Habitat benchmark.

The alternate `main_vec.py` entry point splits episodes across worker processes.
It supports `--num_processes`; metric resume is supported by `main.py` only.
Optional fixed-person ObjectNav is documented in
[static_person_objectnav.md](docs/static_person_objectnav.md).

## Development

```bash
python -m unittest discover -s tests -v
```

See [Docker setup](docs/docker_reproduction.md) for container execution and
[main usage](docs/main_usage.md) for common arguments.
