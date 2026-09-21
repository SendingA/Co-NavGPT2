# Docker navigation setup

The Docker image installs CUDA 11.8, Habitat-Sim 0.3.3, the supplied Habitat-Lab
patch and the pinned dependencies in `docker/requirements.lock.txt`.
It requires an NVIDIA driver and Docker GPU support on the host.

Run from the repository root with the dataset and perception weights installed
as described in the [README](../README.md):

```bash
mkdir -p outputs/docker
export FIRENAV_HOST_UID="$(id -u)"
export FIRENAV_HOST_GID="$(id -g)"
docker compose build firenav
docker compose run --rm firenav preflight --mode navigation --strict
docker compose run --rm firenav python main.py \
    --nav_mode co_ut --local_planner fmm --num_agents 2 --max_episodes 1 \
    --dump_location /workspace/outputs/navigation
```

The `FIRENAV_*` environment names and service name are retained for compatibility.
`FIRENAV_DATA_DIR` selects the host dataset directory; `FIRENAV_OUTPUT_DIR` selects
its output directory. `FIRENAV_MOBILE_SAM_PATH` and `FIRENAV_YOLO_WORLD_PATH`
select the model files. Input mounts are read-only. The default `co_ut` run
requires no API key; `OPENAI_API_KEY` is used only by the optional GPT planner.

```bash
docker compose --profile test run --rm firenav-test
```

The image build and a real GPU run must be checked on the deployment host.
