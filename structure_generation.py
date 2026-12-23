"""Optional Hunyuan3D completion and independent silhouette acceptance."""

from itertools import permutations, product
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from structure_scene import _samples_for_mask
from structure_vision import atomic_npz, project


def worker(path):
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Hunyuan3D requires CUDA")
    request = json.loads(path.read_text(encoding="utf-8"))
    tasks = [item for item in request if not Path(item["asset"]).is_file()]
    if not tasks:
        return
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv", use_safetensors=True, device="cuda")
    for item in tasks:
        try:
            images = {}
            for direction, path in item["images"].items():
                with Image.open(path) as source:
                    images[direction] = source.convert("RGBA")
            try:
                mesh = pipeline(image=images, num_inference_steps=48, octree_resolution=320, num_chunks=15000,
                                generator=torch.manual_seed(22052), output_type="trimesh")[0]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                mesh = pipeline(image=images, num_inference_steps=40, octree_resolution=256, num_chunks=8000,
                                generator=torch.manual_seed(22052), output_type="trimesh")[0]
            if len(mesh.faces) > 90000:
                try:
                    mesh = mesh.simplify_quadric_decimation(face_count=90000)
                except (ImportError, ValueError, AttributeError):
                    pass
            atomic_npz(Path(item["asset"]), vertices=np.asarray(mesh.vertices, "f4"), faces=np.asarray(mesh.faces, "u4"))
            print(f"Hunyuan3D completed {item['name']}", flush=True)
        except (RuntimeError, OSError, ValueError, AttributeError) as error:
            Path(item["asset"]).with_suffix(".error.txt").write_text(str(error), encoding="utf-8")
            torch.cuda.empty_cache()
            print(f"Hunyuan3D {item['name']}: {error}", flush=True)


def _style(rows, images):
    row = max(rows, key=lambda current: current.score)
    with Image.open(images[row.frame]) as photo:
        data = np.asarray(photo.convert("RGB"))
    sample = data[row.mask]
    if not len(sample):
        return np.zeros(3)
    return np.median(sample, axis=0)


def prepare_jobs(records, layout, images, folder):
    tasks, group = [], []
    for name, track, fit in records:
        if not fit or track.kind not in {"Chair", "Sofa"} or len(track.rows) < 5:
            continue
        baseline = sorted(track.rows, key=lambda row: -row.score)[:14]
        conditioning = [row for index, row in enumerate(baseline) if index % 3 != 2]
        center, size, yaw = fit["pose"]
        style = _style(conditioning, images)
        duplicate = next((item for item in group if item["kind"] == track.kind and
                          np.max(np.abs(np.log(size / item["size"]))) < .13
                          and np.linalg.norm(style - item["style"]) < 39), None)
        if duplicate:
            fit["generation_asset"] = duplicate["asset"]
            fit["generation_source"] = duplicate["name"]
            continue
        target = folder / f"{name}.npz"
        best = {}
        front_yaw = yaw
        for row in conditioning:
            vec = layout.points(row.camera.center) - center
            angle = np.arctan2(vec[2], vec[0]) - front_yaw
            quadrant = int(np.rint(angle / (np.pi / 2))) % 4
            key = ("front", "left", "back", "right")[quadrant]
            rank = row.score * np.sqrt(row.mask.sum())
            if key not in best or rank > best[key][0]:
                best[key] = rank, row
        if len(best) < 2:
            continue
        if "front" not in best:
            best["front"] = best.pop(max(best, key=lambda key: best[key][0]))
        crops = {}
        for direction, (_, row) in best.items():
            with Image.open(images[row.frame]) as image:
                photo = np.asarray(image.convert("RGB"))
            y, x = np.nonzero(row.mask)
            xmin, xmax = int(x.min()), int(x.max()) + 1
            ymin, ymax = int(y.min()), int(y.max()) + 1
            rgb = photo[ymin:ymax, xmin:xmax]
            alpha = row.mask[ymin:ymax, xmin:xmax].astype("u1") * 255
            crop = Image.fromarray(np.dstack((rgb, alpha)))
            crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
            path = folder / f"{name}-{direction}.png"
            crop.save(path)
            crops[direction] = str(path)
        tasks.append(dict(name=name, asset=str(target), images=crops))
        group.append(dict(name=name, kind=track.kind, size=size, style=style, asset=target))
        fit["generation_asset"], fit["generation_source"] = target, name
    return tasks


def signed_rotations():
    for permutation in permutations(range(3)):
        for signs in product((-1., 1.), repeat=3):
            rotation = np.eye(3)[:, permutation] * signs
            if np.linalg.det(rotation) > .9:
                yield rotation


def _point_mask(camera, points):
    xy, z = project(camera, points)
    height, width = camera.height, camera.width
    valid = (z > 0) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < width) & (xy[:, 1] < height)
    x, y = xy[valid].astype(int).T
    result = np.zeros((height, width), "u1")
    result[y, x] = 1
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    return cv2.dilate(result, np.ones((3, 3), "u1")) != 0


def fit_completion(track, fit, layout):
    import xatlas

    asset = fit.get("generation_asset")
    if asset is None or not asset.is_file():
        return
    with np.load(asset, allow_pickle=False) as stored:
        vertices, faces = stored["vertices"], stored["faces"]
    if (len(vertices) < 32 or len(faces) < 32 or not np.isfinite(vertices).all()
            or faces.max() >= len(vertices) or len(faces) > 650000):
        return
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross, axis=1)
    if area.sum() <= 0:
        return
    rng = np.random.default_rng(22052)
    probability = area.astype("f8")
    probability /= probability.sum()
    chosen = triangles[rng.choice(len(faces), 14500, p=probability)]
    bary = rng.random((len(chosen), 2))
    bary[bary.sum(axis=1) > 1] = 1 - bary[bary.sum(axis=1) > 1]
    samples = chosen[:, 0] + ((chosen[:, 1:] - chosen[:, :1]) * bary[:, :, None]).sum(axis=1)
    rows = sorted(track.rows, key=lambda row: -row.score)[:14]
    train = [_samples_for_mask(row) for i, row in enumerate(rows) if i % 3 != 2][:7]
    checks = [_samples_for_mask(row) for i, row in enumerate(rows) if i % 3 == 2]
    origin, size, yaw = fit["pose"]
    c, s = np.cos(yaw), np.sin(yaw)
    orient = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def evaluate(points, rows):
        local = layout.local(points)
        values = []
        for camera, mask in rows:
            prediction = _point_mask(camera, local)
            values.append(np.count_nonzero(prediction & mask) / max(1, np.count_nonzero(prediction | mask)))
        return float(np.median(values))

    candidates = []
    for rotation in signed_rotations():
        posed = vertices @ rotation
        low, high = np.quantile(posed, [.005, .995], axis=0)
        extent = high - low
        if extent.min() <= 1e-5 or np.max(size / extent) / np.min(size / extent) > 3.3:
            continue
        transform = rotation @ np.diag(size / extent) @ orient.T
        translation = origin - ((high + low) * 0.5 * (size / extent)) @ orient.T
        points = samples @ transform + translation
        candidates.append((evaluate(points, train), transform, translation))
    if not candidates:
        return
    training_score, transform, translation = max(candidates, key=lambda row: row[0])
    cloud = samples @ transform + translation
    heldout_score = evaluate(cloud, checks)
    prior = layout.points(track.points())
    median_gap = float(np.median(cKDTree(cloud).query(prior)[0]))
    posed = vertices @ transform + translation
    in_room = np.all((posed >= layout.low - .10) & (posed <= layout.high + .10))
    minimum = max(.40, fit["heldout_iou"] - .015 if fit["accepted"] else .40)
    fit["generation_qc"] = dict(training_iou=training_score, heldout_iou=heldout_score,
                               median_scan_gap_m=median_gap, in_room=bool(in_room))
    if not in_room or heldout_score < minimum or training_score < .43 or median_gap > .16:
        return
    normal = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(normal, faces[:, i], cross)
    normal = normal @ np.linalg.inv(transform).T
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    normal[np.linalg.norm(normal, axis=1) < .25] = (0, 1, 0)
    mapping, triangles, uv = xatlas.parametrize(posed.astype("f4"), faces)
    fit.update(geom=(posed[mapping], normal[mapping], uv, triangles), accepted=True,
               heldout_iou=heldout_score, geometry_gap_m=median_gap, generated=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    worker(parser.parse_args().request)
