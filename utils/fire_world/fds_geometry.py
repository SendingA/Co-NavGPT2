"""Register static HM3D scan geometry on a single, uniform, right-handed FDS mesh.

The voxel mask is a scan *surface shell*, not a material or watertight CAD model.
All arrays here use Habitat [x,y,z] with y up. Only deck coordinates use z up.
"""
from pathlib import Path

import numpy as np

from .hm3d_semantic import parse_glb, read_accessor


def world_to_fds(points, origin, shape, dx):
    rel = np.asarray(points, dtype=float) - origin
    return np.stack((rel[..., 0], shape[2] * dx - rel[..., 2], rel[..., 1]), axis=-1)


def box_xb(lo, hi, shape, dx):
    """Half-open world cell box -> FDS local physical min/max pairs."""
    a, b = world_to_fds(np.asarray([lo, hi]) * dx, np.zeros(3), shape, dx)
    return np.column_stack((np.minimum(a, b), np.maximum(a, b))).ravel()


def _raster_batch(tri, mask):
    """Exact triangle vs axis-aligned unit voxel SAT, tested only in each face AABB."""
    lo = np.maximum(np.floor(tri.min(axis=1)).astype(int), 0)
    hi = np.minimum(np.floor(tri.max(axis=1)).astype(int), np.asarray(mask.shape) - 1)
    spans = hi - lo + 1
    keep = np.all(spans > 0, axis=1)
    tri, spans, lo = tri[keep], spans[keep], lo[keep]
    if not len(tri):
        return
    counts = spans.prod(axis=1)
    if counts.sum() > 120000 and len(tri) > 1:
        m = len(tri) // 2
        _raster_batch(tri[:m], mask)
        _raster_batch(tri[m:], mask)
        return
    ids = np.repeat(np.arange(len(tri)), counts)
    k = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
    sy, sz = spans[ids, 1], spans[ids, 2]
    cells = lo[ids] + np.column_stack((k // (sy * sz), (k // sz) % sy, k % sz))
    centers = cells + 0.5
    edges = np.roll(tri, -1, axis=1) - tri
    axes = [np.cross(edges[:, 0], edges[:, 1])]
    axes.extend(np.cross(e, ax) for e in edges.transpose(1, 0, 2) for ax in np.eye(3))
    overlap = np.ones(len(ids), bool)
    for a in axes:
        projected = np.einsum("mji,mi->mj", tri, a)
        radius = 0.5 * np.abs(a).sum(axis=1) + 1e-10
        c = np.einsum("mi,mi->m", centers, a[ids])
        overlap &= (c >= (projected.min(axis=1) - radius)[ids]) & (
            c <= (projected.max(axis=1) + radius)[ids])
    mask[tuple(cells[overlap].T)] = True


def voxelize_scan(glb_path: Path, origin, shape, dx):
    g = parse_glb(glb_path)
    # Inventory uses the flat, baked HM3D semantic glb, not arbitrary glTF transforms.
    if any(set(n) & {"matrix", "translation", "rotation", "scale", "children"} for n in g.json["nodes"]):
        raise ValueError("Transformed/non-flat semantic GLB is not supported")
    roots = g.json["scenes"][g.json.get("scene", 0)]["nodes"]
    meshes = [g.json["nodes"][n]["mesh"] for n in roots if "mesh" in g.json["nodes"][n]]
    origin, shape = np.asarray(origin), np.asarray(shape)
    mask = np.zeros(shape, dtype=bool)
    total, selected = 0, 0
    for mi in meshes:
        for p in g.json["meshes"][mi]["primitives"]:
            if p.get("mode", 4) != 4 or "indices" not in p:
                raise ValueError("Expected indexed triangle list")
            pa, ia = p["attributes"]["POSITION"], p["indices"]
            for a in (pa, ia):
                acc = g.json["accessors"][a]
                if "sparse" in acc or "byteStride" in g.json["bufferViews"][acc["bufferView"]]:
                    raise ValueError("Sparse/interleaved semantic GLB is not supported")
            v = read_accessor(g, pa)
            pos = (np.column_stack((v[:, 0], v[:, 2], -v[:, 1])) - origin) / dx
            faces = read_accessor(g, ia).reshape(-1, 3)
            total += len(faces)
            if np.any(pos.max(axis=0) < 0) or np.any(pos.min(axis=0) >= shape):
                continue
            tri = pos[faces]
            tri = tri[(tri.max(axis=1) >= 0).all(axis=1) & (tri.min(axis=1) < shape).all(axis=1)]
            selected += len(tri)
            for j in range(0, len(tri), 512):
                _raster_batch(tri[j:j+512], mask)
    return mask, {"total_triangles": total, "triangle_aabbs_intersecting_crop": selected}


def obstruction_boxes(mask):
    """Losslessly merge occupied voxels into non-overlapping integer boxes."""
    left = mask.copy()
    for i, j, k in np.argwhere(mask):
        if not left[i, j, k]:
            continue
        a, b, c = i + 1, j + 1, k + 1
        while c < left.shape[2] and left[i, j, c]:
            c += 1
        while a < left.shape[0] and left[a, j, k:c].all():
            a += 1
        while b < left.shape[1] and left[i:a, b, k:c].all():
            b += 1
        left[i:a, j:b, k:c] = False
        yield [int(i), int(j), int(k)], [int(a), int(b), int(c)]


def fixture_and_probes(shell, dx):
    """Place one non-spreading standard source on a supported, clear floor patch.

    No fire output drives placement. The optical path passes through the plume
    at roughly 1.25 m above the burner and contains only gas cells.
    """
    nx, ny, nz = shell.shape
    elev = max(1, round(1.25/dx))
    options = []
    for y in range(1, min(4, ny-elev-2)):
        for x in range(2, nx-3):
            for z in range(2, nz-3):
                fp = (slice(x, x+2), slice(z, z+2))
                h = y+1+elev
                if not shell[fp[0], y-1, fp[1]].all() or shell[fp[0], y:h+1, fp[1]].any():
                    continue
                for di, dk in ((1,0), (-1,0), (0,1), (0,-1)):
                    end = 0
                    for s in range(1, int(2.5/dx)+1):
                        i, k = x+s*di, z+s*dk
                        if not (0 < i < nx-1 and 0 < k < nz-1) or shell[i, h, k]:
                            break
                        end = s
                    if end*dx < 1:
                        continue
                    # Prefer a central supported patch, then longer rays for the same patch.
                    score = ((x+1-nx/2)**2 + (z+1-nz/2)**2, -end, y, x, z, di, dk)
                    options.append((score,(x,y,z),(x,h,z),(x+di*end,h,z+dk*end)))
    if not options:
        raise ValueError("No supported 2x2 standard burner / clear optical path; choose another crop")
    _, ll, start, end = min(options)
    return ll, start, end
