"""Texture completion, portable QC, and optional local visual review."""

import base64
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cameras import read_photo
from pipeline import photo_metrics
from structure_vision import unpack_masks, unproject


def mask_photo(camera, image, person_masks):
    ratio = min(1.0, 1280 / camera.width)
    small = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA) if ratio < 1 else image
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    mask = np.zeros(image.shape[:2], "u1")
    if ids is not None:
        for quad, marker in zip(corners, ids.ravel()):
            if marker not in (0, 1, 2):
                continue
            q = quad.reshape(4, 2) / ratio
            center = q.mean(axis=0)
            cv2.fillConvexPoly(mask, np.rint(center + (q - center) * 1.50).astype("i4"), 1)
    path = person_masks.get(camera.identifier)
    if path is not None:
        labels, scores, masks = unpack_masks(path)
        confident = (labels == "Person") & (scores >= .43)
        if np.any(confident):
            people = np.any(masks[confident], axis=0).astype("u1")
            people = cv2.resize(people, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)
            mask |= cv2.dilate(people, np.ones((9, 9), "u1"))
    if mask.any():
        image = image.copy()
        image[mask != 0] = 0
    return image


def verify_marker_scale(rows, cameras, layout, baseline_lengths):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    found = {0: [], 1: [], 2: []}
    for index, row in rows.items():
        photo = cv2.imdecode(np.fromfile(row["photo"], "u1"), cv2.IMREAD_GRAYSCALE)
        if photo is None:
            continue
        camera = cameras[index].scaled(photo.shape[1])
        markers, identifiers, _ = detector.detectMarkers(photo)
        if identifiers is None:
            continue
        origin = layout.points(camera.center)
        for quad, label in zip(markers, identifiers.ravel()):
            if label not in found:
                continue
            homogeneous = np.column_stack((quad.reshape(4, 2), np.ones(4)))
            first, second = [np.cross(*homogeneous[k::2]) for k in (0, 1)]
            pixel = np.cross(first, second)
            if abs(pixel[2]) < 1e-9:
                continue
            pixel /= pixel[2]
            direction = layout.points(unproject(camera, pixel[:1], pixel[1:2], np.ones(1)))[0] - origin
            if abs(direction[1]) < 1e-5:
                continue
            distance = (layout.low[1] - origin[1]) / direction[1]
            if .10 < distance < 15:
                found[label].append(origin + direction * distance)
    report = {}
    for label, other, reference in (("AB", 1, baseline_lengths[0]), ("AC", 2, baseline_lengths[1])):
        first, last = found[0], found[other]
        result = dict(views_a=len(first), views_b=len(last), expected_m=reference)
        if min(len(first), len(last)) >= 3:
            dist = float(np.linalg.norm(np.median(first, axis=0) - np.median(last, axis=0)))
            result.update(measured_m=dist, relative_error=float(abs(dist - reference) / reference))
        report[label] = result
    return report


def fill_unseen(pixels, kind):
    """Multiscale UV interpolation. Unobserved colors are accounted for in QC."""
    alpha = pixels[:, :, 3]
    surface, known = alpha > 0, alpha >= 115
    missing = surface & ~known
    if not missing.any() or known.sum() < 160:
        return pixels
    height, width = alpha.shape
    rgb = pixels[:, :, :3]
    resolution = (min(640, width), min(640, height))
    weight = cv2.resize(known.astype("f4"), resolution, interpolation=cv2.INTER_AREA)
    scaled = cv2.resize(rgb.astype("f4") * known[:, :, None], resolution, interpolation=cv2.INTER_AREA)
    seeds = weight > 0.10
    if not seeds.any():
        return pixels
    normalized = scaled / np.maximum(weight[:, :, None], .0001)
    _, nearest = cv2.distanceTransformWithLabels(np.ascontiguousarray(~seeds, dtype="u1"),
                                                 cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.zeros((int(nearest.max()) + 1, 3), "f4")
    palette[nearest[seeds]] = normalized[seeds]
    completed = cv2.GaussianBlur(palette[nearest], (0, 0), 3.2)
    color = cv2.resize(np.clip(completed, 0, 255).astype("u1"), (width, height), interpolation=cv2.INTER_LINEAR)
    if kind == "Floor" and min(width, height) >= 512:
        # Carry only fine frequency content from a well-observed piece of tile.
        # The mirrored tile keeps the low-frequency fill and its seam continuous.
        side = width // 12
        support = cv2.boxFilter(weight, -1, (31, 31), normalize=True)
        support[:16] = support[-16:] = 0
        support[:, :16] = support[:, -16:] = 0
        y, x = np.unravel_index(support.argmax(), support.shape)
        y, x = round(y * height / resolution[1]), round(x * width / resolution[0])
        y, x = max(side, y), max(side, x)
        patch = rgb[y - side:y, x - side:x].astype("f4")
        if patch.shape == (side, side, 3) and np.mean(known[y - side:y, x - side:x]) > .85:
            detail = np.clip(patch - cv2.GaussianBlur(patch, (0, 0), 7), -20, 20) * .50
            tile = np.vstack((np.hstack((detail, detail[:, ::-1])),
                              np.hstack((detail[::-1], detail[::-1, ::-1]))))
            y, x = np.nonzero(missing)
            color[y, x] = np.clip(color[y, x] + tile[y % len(tile), x % len(tile)], 0, 255).astype("u1")
    blend = np.clip((alpha[missing].astype("f4") - 64.0) / 51.0, 0, 1)[:, None]
    rgb[missing] = rgb[missing] * blend + color[missing] * (1.0 - blend)
    return pixels


def evaluate_scene(old_cache, renderer, cameras, archive_path, textures, holdout, contact_path):
    maps, outcomes, sample_frames = {}, [], []
    with zipfile.ZipFile(archive_path) as archive:
        for index in holdout:
            original = cameras[index]
            camera = original.scaled(640)
            original_photo = read_photo(archive, original, camera, maps)
            photo = original_photo.copy()
            sanitized = mask_photo(camera, photo, {})
            markers = np.any(sanitized != photo, axis=2)
            with Image.open(old_cache / f"reference-{index:03d}.png") as old:
                before = np.asarray(old)
            after = renderer.render(camera, textures)
            acceptable = cv2.erode((~markers).astype("u1"), np.ones((7, 7), "u1")).astype(bool)
            if acceptable.sum() < 10000:
                continue
            entry = dict(index=index, photo=original.member)
            for name, pixels in (("before", before), ("after", after)):
                stats = photo_metrics(pixels, original_photo, acceptable)
                mse = np.square(pixels[:, :, :3].astype("f4") - original_photo)[acceptable].mean()
                stats["psnr"] = float(10 * np.log10(255 ** 2 / max(mse, 1e-5)))
                entry[name] = stats
            outcomes.append(entry)
            sample_frames.append((original.member, original_photo, before[:, :, :3], after[:, :, :3]))
    if not outcomes:
        raise ValueError("Structured reconstruction has no evaluable hold-out photos")
    means = {stage: {metric: float(np.mean([row[stage][metric] for row in outcomes]))
                     for metric in outcomes[0][stage]} for stage in ("before", "after")}
    samples = np.linspace(0, len(sample_frames) - 1, min(8, len(sample_frames)), dtype=int)
    canvas = Image.new("RGB", (1200, 23 + 320 * len(samples)), (24, 26, 28))
    draw = ImageDraw.Draw(canvas)
    for i, title in enumerate(("Photograph", "Original scan", "Structured scene")):
        draw.text((8 + i * 400, 4), title, fill="white")
    for i, n in enumerate(samples):
        name, *images = sample_frames[n]
        draw.text((8, 22 + i * 320), Path(name).name, fill="white")
        for column, data in enumerate(images):
            image = Image.fromarray(data)
            image.thumbnail((400, 300), Image.Resampling.LANCZOS)
            canvas.paste(image, (column * 400, 41 + i * 320))
    canvas.save(contact_path, quality=93)
    return means, outcomes, sample_frames


def judge_frames(model, frames, outcomes):
    """Ollama runs on localhost. The schema limits the result to QC evidence."""
    issues = ["missing_furniture", "distorted_furniture", "wall", "floor", "ceiling", "opening", "texture"]
    schema = dict(type="object", properties={
        "issues": dict(type="array", items=dict(type="object", properties={
            "kind": dict(type="string", enum=issues), "detail": dict(type="string"),
            "severity": dict(type="integer", minimum=1, maximum=3)},
            required=["kind", "detail", "severity"], additionalProperties=False))},
        required=["issues"], additionalProperties=False)
    darkest = sorted(range(len(frames)), key=lambda idx: outcomes[idx]["after"]["ssim"])[:5]
    review = []
    for index in darkest:
        name, photo, _, render = frames[index]
        encoded = []
        for image in (photo, render):
            with io.BytesIO() as stream:
                Image.fromarray(image).save(stream, format="JPEG", quality=89)
                encoded.append(base64.b64encode(stream.getvalue()).decode())
        body = dict(model=model, format=schema, stream=False, options=dict(temperature=0),
                    messages=[dict(role="user", images=encoded, content=
                        "Compare a room photograph (first image) with a 3D reconstruction (second image). "
                        "Report only clearly visible differences. Focus on missing furniture, geometry, "
                        "openings and texture. Use severity 1 for minor and 3 for large differences.")])
        request = urllib.request.Request("http://127.0.0.1:11434/api/chat",
            json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=300) as response:
            data = json.loads(response.read())
        records = json.loads(data["message"]["content"])["issues"]
        filtered = [item for item in records if isinstance(item, dict) and item.get("kind") in issues
                    and isinstance(item.get("detail"), str) and item.get("severity") in (1, 2, 3)]
        review.append(dict(photo=name, issues=filtered))
    return review
