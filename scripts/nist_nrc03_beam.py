"""FireNav's navigation-profile scene transmittance, read as a fixed optical probe.

The inputs are native fields and two physical endpoints, not experimental/FDS
transmission. No wavelength, soot-to-mass calibration or camera RGB response is
inferred. A second diagnostic changes *only* the endpoint quadrature weights.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from utils.fire_sensors.config import VoxelSmokeConfig
from utils.fire_sensors.voxel_render import sample_voxels_trilinear_multi


class BeamProbe:
    """Fixed beam in FireWorld XYZ (metres, Y up); no simulated camera needed."""

    def __init__(self, world, start_world_xyz, end_world_xyz):
        self._shape = tuple(world.shape)
        self._origin = np.asarray(world.origin, dtype=np.float64)
        self._voxel = float(world.voxel)
        start = np.asarray(start_world_xyz, dtype=np.float64)
        end = np.asarray(end_world_xyz, dtype=np.float64)
        for p in (start, end):
            if (p.shape != (3,) or not np.isfinite(p).all() or (p < self._origin).any()
                    or (p >= self._origin + self._voxel * np.asarray(self._shape)).any()):
                raise ValueError(f"Beam endpoint outside FireWorld grid or invalid: {p}")
        self.length_m = float(np.linalg.norm(end - start))
        if self.length_m <= 0:
            raise ValueError("Zero-length beam")
        # scripts/run_baseline_benchmarks.py requests 24 samples and fire_fast=1.
        # arguments.voxel_smoke_kwargs() caps fast sampling at 10 and disables
        # all procedural smoke/flame textures; the camera-only defaults differ.
        self.n = 10
        self.config = VoxelSmokeConfig(n_steps=self.n, smoke_noise_strength=0,
                                       flame_noise_strength=0, flame_edge_break=0,
                                       flame_color_jitter=0)
        a = np.linspace(0, 1, self.n, dtype=np.float32)[:, None]
        self._points = (1 - a) * start.astype(np.float32) + a * end.astype(np.float32)
        self._dx = self.length_m / (self.n - 1)
        code_root = Path(__file__).resolve().parents[1]
        components = ("scripts/nist_nrc03_beam.py", "scripts/run_baseline_benchmarks.py",
                      "arguments.py", "utils/fire_sensors/config.py",
                      "utils/fire_sensors/voxel_render.py", "utils/fire_sensors/voxel_render_torch.py")
        self.manifest = {
            "endpoints_world_xyz_m": [start.tolist(), end.tolist()],
            "length_m": self.length_m,
            "profile": "FireNav baseline launcher, fire_fast=1; NumPy scene-channel equivalent",
            "samples": self.n,
            "sample_positions": "uniform, inclusive endpoints, native cell-centred trilinear sampler",
            "step_m": self._dx, "sum_native_step_weights_m": self._dx * self.n,
            "sum_physical_trapezoid_weights_m": self.length_m,
            "smoke_k_ext_per_m": self.config.smoke_k_ext,
            "flame_k_ext_per_m": self.config.flame_k_ext,
            "flame_threshold": self.config.flame_threshold,
            "flame_smoke_displacement": self.config.flame_smoke_displacement,
            "texture": "off (navigation fast mode)",
            "unit_conversion": "100 * exp(-integrated_optical_depth / geometric_length_m)",
            "native": "One full L/(N-1) step for each of N samples, exactly the project's endpoint convention",
            "physical_diagnostic": "Same local extinction, half weight on the two endpoints only",
            "scope": "Scene-channel optical proxy, no RGB scattering/emission and no 632.8-nm instrument calibration",
            "local_code_sha256": {s: hashlib.sha256((code_root / s).read_bytes()).hexdigest()
                                   for s in components},
        }

    def transmissions(self, smoke, flame, temp, time_s):
        """Return (native percent per metre, physical-trapezoid percent per metre)."""
        # time and temperature affect thermal/radiance/noisy visual modes, not
        # fast scene transmittance, and are accepted for a uniform observer API.
        if tuple(smoke.shape) != self._shape or tuple(flame.shape) != self._shape:
            raise ValueError("Unexpected native grid shape")
        sm, fl = sample_voxels_trilinear_multi([smoke, flame], self._points,
                                               self._origin, self._voxel)
        if not np.isfinite(sm).all() or not np.isfinite(fl).all():
            raise ValueError("Non-finite native field on beam")
        cfg = self.config
        # The fast scene extinction terms below are those of volumetric_composite;
        # neither its flame-emission passthrough nor its RGB scatter is direct
        # transmission from the source to the receiver.
        ramp = np.float32(1.0 / max(0.05, cfg.flame_threshold))
        flame_used = fl * np.clip((fl - np.float32(cfg.flame_threshold)) * ramp, 0.0, 1.0)
        visible_smoke = sm * (1.0 - cfg.flame_smoke_displacement
                              * np.clip(flame_used / 0.35, 0.0, 1.0))
        sigma = (cfg.smoke_k_ext * visible_smoke + cfg.flame_k_ext * flame_used).astype(np.float64)
        summed = float(sigma.sum())
        physical = summed - 0.5 * (sigma[0] + sigma[-1])
        return (float(100 * np.exp(-summed * self._dx / self.length_m)),
                float(100 * np.exp(-physical * self._dx / self.length_m)))

    def transmission_pct_per_m(self, smoke, flame, temp, time_s):
        return self.transmissions(smoke, flame, temp, time_s)[0]
