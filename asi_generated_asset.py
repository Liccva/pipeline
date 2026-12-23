"""Generate the pilot asset from ASI photographs and fit it to measured instances."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import zipfile

import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from cameras import read_photo
from mesh import Primitive
from pipeline import ROOT, atomic_json, fingerprint
from repair_vlm import _jpeg
from structure_generation import _point_mask, signed_rotations
from structure_scene import Scene, place, write_glb


HUNYUAN_PYTHON = Path(r"C:\room3d\.venv-hunyuan\Scripts\python.exe")
HUNYUAN_MODEL = "tencent/Hunyuan3D-2mv"
FACE_BUDGET = 72_000
VIEW_SCHEMA = dict(type="object", additionalProperties=False,
                   required=["front", "usable", "reason"], properties=dict(
    front=dict(type="integer", minimum=1, maximum=8),
    usable=dict(type="array", items=dict(type="integer", minimum=1, maximum=8), minItems=1, maxItems=8),
    reason=dict(type="string", maxLength=140)))


def generation_weights():
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    model = hub / "models--tencent--Hunyuan3D-2mv"
    revision = (model / "refs/main").read_text(encoding="utf-8").strip()
    weights = model / "snapshots" / revision / "hunyuan3d-dit-v2-mv/model.fp16.safetensors"
    if not weights.is_file() or weights.stat().st_size < 1_000_000_000:
        raise ValueError(f"Hunyuan3D weights are missing or incomplete: {weights}")
    return weights


def candidate_rows(chairs, layout):
    def quality(row):
        border = np.r_[row.mask[:3].ravel(), row.mask[-3:].ravel(), row.mask[:, :3].ravel(), row.mask[:, -3:].ravel()]
        return float(row.score * np.log1p(row.mask.sum()) * (1. if not border.any() else .72))

    def direction(row, exemplar):
        offset = layout.points(row.camera.center) - exemplar["center"]
        return float(np.arctan2(offset[0], -offset[2]))

    exemplar = max(chairs, key=lambda item: max(quality(row) for row in item["references"]))
    rows, directions = [], []
    for row in sorted(exemplar["references"], key=quality, reverse=True):
        angle = direction(row, exemplar)
        if any(abs((angle - other + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(12) for other in directions):
            continue
        rows.append(row)
        directions.append(angle)
        if len(rows) == 8:
            break
    if len(rows) < 3:
        rows = exemplar["train"][:6]
        directions = [direction(row, exemplar) for row in rows]
    return rows, np.asarray(directions), exemplar["name"]


def choose_views(model, chairs, frames, layout):
    rows, directions, exemplar = candidate_rows(chairs, layout)
    images = []
    for index, row in enumerate(rows, 1):
        with Image.open(frames[row.frame]["photo"]) as photo:
            rgb = np.asarray(photo.convert("RGB")).copy()
        ys, xs = np.nonzero(row.mask)
        pad = 20
        crop = (slice(max(0, ys.min() - pad), min(row.camera.height, ys.max() + pad + 1)),
                slice(max(0, xs.min() - pad), min(row.camera.width, xs.max() + pad + 1)))
        rgb[~row.mask] = (rgb[~row.mask] * .42 + 118).astype("u1")
        panel = rgb[crop].copy()
        cv2.putText(panel, str(index), (7, 23), cv2.FONT_HERSHEY_SIMPLEX, .65, (24, 190, 240), 2)
        images.append(_jpeg(panel))
    try:
        decision = model.chat("These numbered photographs show the same auditorium chair in several calibrated "
            "views. The bright target is the region used to generate the chair's 3D geometry. Choose the view "
            "most nearly facing the front of the chair, with the seat, back and support visible. Return its number "
            "as front. Return only sufficiently complete views of this same chair in usable. "
            "A crop that mixes in another chair or hides most of the base is weak. Use the specified JSON.",
            images, VIEW_SCHEMA)
        if (not isinstance(decision, dict) or set(decision) != set(VIEW_SCHEMA["required"]) or
                type(decision["front"]) is not int or not isinstance(decision["usable"], list) or
                any(type(index) is not int or not 1 <= index <= len(rows)
                    for index in [decision["front"], *decision["usable"]]) or
                decision["front"] not in decision["usable"] or not isinstance(decision["reason"], str)):
            raise ValueError("Invalid local VLM view selection")
    except (KeyError, ValueError, RuntimeError) as error:
        front = int(np.argmin(np.abs(directions))) + 1
        decision = dict(front=front, usable=list(range(1, len(rows) + 1)), fallback=str(error))
    front = decision["front"] - 1
    chosen = {"front": rows[front]}
    delta = (directions - directions[front] + np.pi) % (2 * np.pi) - np.pi
    for label, angle in (("left", -np.pi / 2), ("right", np.pi / 2), ("back", np.pi)):
        errors = np.abs((delta - angle + np.pi) % (2 * np.pi) - np.pi)
        eligible = [i - 1 for i in decision["usable"] if i - 1 != front and errors[i - 1] < np.deg2rad(33)]
        if eligible:
            chosen[label] = rows[min(eligible, key=lambda index: errors[index])]
    return chosen, dict(decision, exemplar=exemplar, reviewed_frames=[row.frame for row in rows],
                        conditioning={key: row.frame for key, row in chosen.items()})


def generate_mesh(args, cameras, selected):
    worker = ROOT / "structure_generation.py"
    weights = generation_weights()
    reducer = ROOT / "asi_generated_decimate.py"
    signature = (HUNYUAN_MODEL, weights.parent.parent.name, fingerprint(worker), fingerprint(reducer),
                 fingerprint(Path(__file__)), [(name, row.frame) for name, row in selected.items()])
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:16]
    destination = args.output / "generated" / key
    destination.mkdir(parents=True, exist_ok=True)
    asset = destination / "chair_shape.npz"
    crops = {}
    colors = []
    with zipfile.ZipFile(args.photos) as archive:
        maps = {}
        for name, row in selected.items():
            original = cameras[row.frame]
            camera = original.scaled(2400)
            image = read_photo(archive, original, camera, maps)
            mask = cv2.resize(row.mask.astype("u1"), (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)
            y, x = np.nonzero(mask)
            crop = np.s_[max(0, y.min()-12):min(camera.height, y.max()+13),
                         max(0, x.min()-12):min(camera.width, x.max()+13)]
            cutout = Image.fromarray(np.dstack((image[crop], mask[crop] * 255)))
            cutout.thumbnail((900, 900), Image.Resampling.LANCZOS)
            path = destination / f"{name}.png"
            cutout.save(path)
            crops[name] = str(path)
            colors.append(image[mask != 0][::29])
    request = destination / "generation.json"
    atomic_json(request, [dict(name="ASI photographed chair", images=crops, asset=str(asset))])
    if not asset.is_file():
        print(f"Generating one chair with {HUNYUAN_MODEL} from {len(crops)} calibrated viewpoints", flush=True)
        environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
        subprocess.run([str(args.hunyuan_python), "-u", str(worker), str(request)], env=environment, check=True)
    if not asset.is_file():
        detail = asset.with_suffix(".error.txt")
        raise RuntimeError(detail.read_text(encoding="utf-8") if detail.is_file() else "No mesh was returned by Hunyuan3D")
    with np.load(asset, allow_pickle=False) as data:
        face_count = len(data["faces"])
    prepared = asset
    if face_count > FACE_BUDGET:
        prepared = asset.with_name("chair_shape_simplified.npz")
        if not prepared.is_file():
            subprocess.run([str(args.blender), "--background", "--factory-startup", "--python-exit-code", "13",
                            "--python", str(reducer), "--", str(asset), str(prepared), str(FACE_BUDGET)], check=True)
    with np.load(prepared, allow_pickle=False) as data:
        vertices, faces = clean_mesh(data["vertices"], data["faces"])
    color = np.median(np.concatenate(colors), axis=0).astype("u1").tolist()
    return vertices, faces, color, prepared


def clean_mesh(vertices, faces):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or
            len(vertices) < 32 or len(faces) < 32 or not np.isfinite(vertices).all() or
            faces.min() < 0 or faces.max() >= len(vertices) or len(faces) > 800_000):
        raise ValueError("Image-to-3D returned an invalid or excessively dense mesh")
    tri = vertices[faces]
    doubled_area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    nondegenerate = doubled_area > max(float(doubled_area.max()) * 1e-8, 1e-14)
    faces, doubled_area = faces[nondegenerate], doubled_area[nondegenerate]
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    adjacency = sparse.coo_matrix((np.ones(len(edges), "u1"), (edges[:, 0], edges[:, 1])),
                                 shape=(len(vertices), len(vertices)))
    _, labels = connected_components(adjacency, directed=False)
    area = np.bincount(labels[faces[:, 0]], weights=doubled_area)
    kept = faces[area[labels[faces[:, 0]]] >= area.sum() * .002]
    used, indexes = np.unique(kept, return_inverse=True)
    if len(used) < 32 or len(kept) < 32:
        raise ValueError("Generated geometry has no usable connected surfaces")
    return vertices[used].astype("f4"), indexes.reshape(-1, 3).astype("u4")


def _points_on_surface(vertices, faces):
    tr = vertices[faces]
    areas = np.linalg.norm(np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]), axis=1).astype("f8")
    rng = np.random.default_rng(22052)
    selected = tr[rng.choice(len(tr), 16000, p=areas / areas.sum())]
    uv = rng.random((len(selected), 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    return selected[:, 0] + (uv[:, :, None] * (selected[:, 1:] - selected[:, :1])).sum(axis=1)


def fit_generated(vertices, faces, chairs, layout):
    """Infer common dimensions and fit the generated surface, using masks only."""
    surface = _points_on_surface(vertices, faces)
    wall, floor = layout.high[2], layout.low[1]
    measured = []
    for item in chairs:
        points = layout.points(np.concatenate([row.points for row in item["train"]]))
        low, high = np.quantile(points, [.06, .94], axis=0)
        measured.append([high[0] - low[0], high[1] - floor, wall - low[2]])
    size_seed = np.median(measured, axis=0)
    if len(chairs) > 1:
        pitch = np.diff([item["center"][0] for item in chairs]).min()
        size_seed[0] = min(size_seed[0], .97 * pitch)
        width_cap = pitch - .004
    else:
        width_cap = size_seed[0] * 1.2
    lo_dims, hi_dims = .81 * size_seed, 1.20 * size_seed
    hi_dims[0] = min(hi_dims[0], width_cap)

    def evaluate(normalized, pose, observations):
        center, size, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        basis = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        positioned = layout.local((normalized - .5) * size @ basis.T + center)
        stats = []
        for camera, mask in observations:
            prediction = _point_mask(camera, positioned)
            stats.append(np.count_nonzero(prediction & mask) / max(1, np.count_nonzero(prediction | mask)))
        return float(np.median(stats))

    def origin(chair, size):
        return np.array([chair["center"][0], floor + size[1] / 2, wall - .53 * size[2]])

    exemplar = max(chairs, key=lambda item: len(item["fit_views"]))
    candidates = []
    for orientation in signed_rotations():
        posed = vertices @ orientation
        lower = posed.min(0)
        size = np.ptp(posed, axis=0)
        distortion = size_seed / np.maximum(size, 1e-7)
        if distortion.max() / distortion.min() > 3.1:
            continue
        normalized = (surface @ orientation - lower) / size
        initial_pose = origin(exemplar, size_seed), size_seed.copy(), np.pi
        value = evaluate(normalized, initial_pose, exemplar["fit_views"]) - .045 * float(np.std(np.log(distortion)))
        candidates.append((value, normalized, (posed - lower) / size, initial_pose))
    if not candidates:
        raise ValueError("Generated object proportions could not be matched to the photographed row")
    best, normalized, model, pose = max(candidates, key=lambda item: item[0])

    def optimize(chair, initial, tune_size):
        current = initial
        score = evaluate(normalized, current, chair["fit_views"])
        for step in (.060, .030, .015):
            for axis in range(6 if tune_size else 3):
                for sign in (-1, 1):
                    center, size, yaw = current[0].copy(), current[1].copy(), current[2]
                    if axis < 2:
                        center[(0, 2)[axis]] += step * sign
                    elif axis == 2:
                        yaw += step * sign * 1.8
                    else:
                        size[axis-3] = np.clip(size[axis-3] + step * sign, lo_dims[axis-3], hi_dims[axis-3])
                    center[1] = floor + size[1] / 2
                    if (abs(center[0] - chair["center"][0]) > .115 or abs(yaw - np.pi) > .19 or
                            center[2] + size[2] / 2 > wall + .022 or center[2] < wall - size[2] * .73):
                        continue
                    value = evaluate(normalized, (center, size, yaw), chair["fit_views"])
                    if value > score:
                        current, score = (center, size, yaw), value
        return current, score

    shared, _ = optimize(exemplar, pose, True)
    results = []
    for chair in chairs:
        placed, score = optimize(chair, (origin(chair, shared[1]), shared[1], shared[2]), False)
        validation = evaluate(normalized, placed, chair["check_views"])
        results.append(dict(pose=placed, training_iou=score, check_iou=validation))
    return model, results


def texture_geometry(vertices, faces, color, resolution=1024):
    import xatlas

    tr = vertices[faces]
    cross = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
    normals = np.zeros_like(vertices)
    for column in range(3):
        np.add.at(normals, faces[:, column], cross)
    length = np.linalg.norm(normals, axis=1)
    normals[length <= 1e-10] = (0, 1, 0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mapping, triangles, uv = xatlas.parametrize(vertices.astype("f4"), faces.astype("u4"))
    material = Image.new("RGB", (resolution, resolution), tuple(color))
    return (vertices[mapping], normals[mapping], uv, triangles), material


def export_generated_chair(geometry, size, image, output):
    position, normal, uv, faces = place(geometry, np.array([0., size[1] / 2, 0.]), size, 0.)
    part = Primitive(position.astype("f4"), normal.astype("f4"), uv.astype("f4"), faces.astype("u4"), 0, ())
    scene = Scene(float(np.linalg.norm(size)), roughness={0: .69})
    scene.add(part, "Hunyuan3D generated chair", False)
    scene.evidence[scene.groups[0]] = dict(method="image_to_3d", model=HUNYUAN_MODEL)
    write_glb(scene, {}, {0: image}, output, lit=False)
