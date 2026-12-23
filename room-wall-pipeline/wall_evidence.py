"""Calibrated photo evidence and scan texture preservation for the wall pipeline."""

import zipfile

import cv2
import numpy as np
from PIL import Image

from cameras import read_photo
from gpu import Renderer
from pipeline import atomic_json


def cache_index(path):
    if path is None or not path.is_dir():
        return {}
    entries = {}
    for exr in sorted(path.glob("DepthMapFilter/*/*_depthMap.exr"), key=lambda p: p.stat().st_mtime):
        entries[exr.name.removesuffix("_depthMap.exr")] = exr
    return entries


def cache_depth(path, camera, scan):
    """Verify EXR identity and the depth convention against the registered mesh."""
    if path is None:
        return scan, None
    try:
        image = cv2.imdecode(np.fromfile(path, "u1"), cv2.IMREAD_UNCHANGED)
    except (OSError, cv2.error):
        return scan, None
    if image is None or image.ndim not in (2, 3):
        return scan, None
    if image.ndim == 3:
        image = image[:, :, 0]
    if abs(image.shape[1] / image.shape[0] - camera.width / camera.height) > .02:
        return scan, None
    raw = cv2.resize(image, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)
    y, x = np.ogrid[:camera.height, :camera.width]
    k = camera.intrinsics
    ray = np.sqrt(1 + ((x - k[0, 2]) / k[0, 0]) ** 2 + ((y - k[1, 2]) / k[1, 1]) ** 2)
    near = (raw > 0) & (scan > 0) & np.isfinite(raw)
    if near.sum() < 1700:
        return scan, None
    choices = []
    for name, candidate in (("axis", raw), ("ray", raw / ray)):
        error = np.abs(candidate[near][::9] - scan[near][::9]) / np.maximum(scan[near][::9], .2)
        fraction = np.mean(error < .09)
        choices.append((float(np.median(error)), float(fraction), name, candidate))
    error, fraction, name, depth = min(choices, key=lambda item: item[0])
    if error > .055 or fraction < .65:
        return scan, None
    valid = np.isfinite(depth) & (depth > .015)
    agreement = (scan <= 0) | (np.abs(depth - scan) < np.maximum(.055, scan * .085))
    combined = np.where(valid & agreement, depth, scan).astype("f4")
    return combined, dict(convention=name, median_relative_error=error, agreeing_overlap_fraction=fraction)


def prepare_inputs(args, room, cameras, picked, exclusions, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    maps = {}
    vis_out = cache_index(args.meshroom_cache)
    renderer = Renderer(room)
    try:
        with zipfile.ZipFile(args.photos) as archive:
            for index in picked:
                original = cameras[index]
                camera = original.scaled(args.vision_width)
                name = f"view-{index:03d}"
                photo = folder / f"{name}.png"
                depth = folder / f"{name}-depth.npz"
                meta = folder / f"{name}-meshroom.json"
                prior = None if args.no_depth_prior or index in exclusions or args.no_vision else folder / f"{name}-prior.npz"
                if not photo.exists():
                    data = read_photo(archive, original, camera, maps)
                    Image.fromarray(data).save(photo, compress_level=2)
                if not (depth.exists() and meta.exists()):
                    scan = renderer.read_depth(camera)
                    data, audit = cache_depth(vis_out.get(original.identifier), camera, scan)
                    from structure_vision import atomic_npz
                    atomic_npz(depth, depth=data.astype("f2"))
                    atomic_json(meta, audit)
                rows[index] = dict(photo=str(photo), depth=str(depth), masks=str(folder / f"{name}-masks.npz"),
                                   prior=str(prior) if prior else None, meshroom=str(meta),
                                   mask_enabled=not args.no_vision)
                if len(rows) % 40 == 0:
                    print(f"Prepared camera evidence {len(rows)}/{len(picked)}", flush=True)
    finally:
        renderer.close()
    return rows, len(vis_out)


def photometric_rows(results, holdout, cameras):
    rows = [dict(row) for row in results if row["index"] not in holdout and row["coverage"] >= .35
            and row["median_error"] <= 45]
    if len(rows) < min(12, len(cameras) // 2):
        raise ValueError("Too few calibrated images agree with the source mesh")
    detail = max(3.0, np.median([row["detail"] for row in rows]))
    for row in rows:
        row["weight"] = float(np.clip(row["detail"] / detail, .48, 1.25) ** .45 *
                              np.clip(1.15 - row["median_error"] / 90, .59, 1.05))
    return rows


def _save_original_atlases(room, folder):
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for part in room.parts:
        image = room.document["images"][part.image]
        if image["mimeType"] != "image/jpeg":
            raise ValueError("The repair exporter expects the embedded JPEG atlases of room.glb")
        path = folder / f"original-{part.image:02d}.jpg"
        if not path.is_file():
            temp = path.with_suffix(".partial")
            temp.write_bytes(room.view(image["bufferView"]))
            temp.replace(path)
        paths[part.image] = path
    return paths
