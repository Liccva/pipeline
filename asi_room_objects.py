"""Photo inventory, multi-view instances and fitting of newly generated objects."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from asi_generated_asset import _points_on_surface
from cameras import read_photo
from repair_vlm import _jpeg
from structure_generation import _point_mask, signed_rotations
from structure_vision import OPENINGS, box_iou, observations, project


BUILTIN_LABELS = {"window": "Window", "door": "Door", "glass partition": "Glass", "person": "Person"}
INVENTORY_SCHEMA = dict(type="object", additionalProperties=False, required=["labels"], properties=dict(
    labels=dict(type="array", maxItems=15, items=dict(type="string", maxLength=44))))
REFERENCE_SCHEMA = dict(type="object", additionalProperties=False,
    required=["same_object", "front", "usable", "reason"], properties=dict(
        same_object=dict(type="boolean"), front=dict(type="integer", minimum=1, maximum=4),
        usable=dict(type="array", maxItems=4, items=dict(type="integer", minimum=1, maximum=4)),
        reason=dict(type="string", maxLength=130)))


@dataclass
class Instance:
    kind: str
    bounds: np.ndarray
    center: np.ndarray
    train: list = field(default_factory=list)
    check: list = field(default_factory=list)
    key: str = ""


def montage(images):
    columns = min(2, len(images))
    canvas = Image.new("RGB", (300 * columns, 258 * math.ceil(len(images) / columns)), (28, 29, 31))
    draw = ImageDraw.Draw(canvas)
    for index, rgb in enumerate(images):
        photo = Image.fromarray(rgb)
        photo.thumbnail((294, 230), Image.Resampling.LANCZOS)
        x, y = (index % columns) * 300, (index // columns) * 258
        draw.text((x + 5, y + 3), str(index + 1), fill="white")
        canvas.paste(photo, (x + 3, y + 21))
    return _jpeg(np.asarray(canvas))


def _read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def sample_room_frames(cameras, indices, layout, count=20):
    centers = layout.points(np.asarray([cameras[i].center for i in indices]))
    forward = np.asarray([cameras[i].rotation[2] for i in indices]) @ layout.room_from_local.T
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    features = np.column_stack((centers / np.maximum(layout.size, .1), forward * .75))
    chosen = [int(np.argmax(forward[:, 1])), int(np.argmin(forward[:, 1]))]
    while len(set(chosen)) < min(count, len(features)):
        best = np.min(np.linalg.norm(features[:, None] - features[chosen][None, :], axis=2), axis=1)
        best[chosen] = -1
        chosen.append(int(best.argmax()))
    return [indices[i] for i in dict.fromkeys(chosen)]


def inventory(model, frames, cameras, layout):
    samples = sample_room_frames(cameras, sorted(frames), layout)
    counts, errors = {}, []
    for start in range(0, len(samples), 3):
        indices = samples[start:start + 3]
        panel = montage([_read_rgb(frames[i]["photo"]) for i in indices])
        try:
            response = model.chat("List visible physical objects in these photos of one room. Include furniture, "
                "electronics, storage and distinct fixtures like luminaires, pipes or ceiling equipment when clear. "
                "Use short, singular English object names suitable for an open-vocabulary object detector. "
                "Include repeated object types once. Exclude people, the room surfaces, doors, windows, printed "
                "markers and outdoor objects. Describe items that are visibly present. Return the specified JSON.",
                [panel], INVENTORY_SCHEMA)
            if not isinstance(response, dict) or not isinstance(response.get("labels"), list):
                raise ValueError("Invalid VLM inventory")
            for raw in response["labels"]:
                if not isinstance(raw, str):
                    continue
                label = " ".join(raw.lower().strip().split())
                if re.fullmatch(r"[a-z][a-z0-9 -]{1,43}", label) and label not in BLOCKED_LABELS:
                    counts[label] = counts.get(label, 0) + 1
        except (RuntimeError, ValueError, KeyError) as error:
            errors.append(dict(frames=indices, message=str(error)))
    if not counts:
        return dict(labels={}, examined_frames=samples, errors=errors)
    ranked = sorted(counts, key=lambda label: (-counts[label], label))[:48]
    # Consolidate aliases from different views while keeping actual distinctions visible in the photographs.
    try:
        result = model.chat("Merge duplicate names for the same visible type in this room. Preserve distinct shapes "
            "when the supplied labels distinguish them. Choose concise English detector prompts from this list: "
            + json.dumps(ranked) + ". Return between one and 36 labels in the specified JSON.",
            [montage([_read_rgb(frames[i]["photo"]) for i in samples[:3]])],
            dict(INVENTORY_SCHEMA, properties=dict(labels=dict(INVENTORY_SCHEMA["properties"]["labels"], maxItems=36))))
        unique = [label for label in result["labels"] if isinstance(label, str) and label in counts]
    except (RuntimeError, ValueError, KeyError, TypeError) as error:
        errors.append(dict(stage="consolidation", message=str(error)))
        unique = []
    # Keep recurring visible classes even if the consolidation response omits them.
    chosen = list(dict.fromkeys([*unique, *[label for label in ranked if counts[label] >= 2], *ranked]))[:36]
    return dict(labels={name: name for name in chosen}, examined_frames=samples, errors=errors, counts=counts)


BLOCKED_LABELS = set(BUILTIN_LABELS) | {"wall", "ceiling", "floor", "person", "people", "outdoor scene", "aruco marker"}


def _bounds(points):
    return np.quantile(points, [.055, .945], axis=0).ravel(), np.median(points, axis=0)


def _view_distance(row, center):
    delta = row.camera.center - center
    return delta / max(np.linalg.norm(delta), 1e-9)


def choose_diverse(rows, center, count, angle=11):
    selected, directions = [], []
    for row in sorted(rows, key=lambda r: (-r.score * np.log1p(r.mask.sum()), r.frame)):
        vector = _view_distance(row, center)
        if any(vector @ previous > np.cos(np.deg2rad(angle)) for previous in directions):
            continue
        directions.append(vector)
        selected.append(row)
        if len(selected) >= count:
            break
    return selected


def gather_instances(layout, cameras, frames):
    rows, skipped = {}, {}
    for index, frame in frames.items():
        with np.load(frame["depth"], allow_pickle=False) as raw:
            depth = raw["depth"].astype("f4")
        camera = cameras[index].scaled(depth.shape[1])
        for row in observations(index, camera, depth, Path(frame["masks"])):
            if row.kind in OPENINGS or len(row.points) < 35 or row.score < .23:
                continue
            points = layout.points(row.points)
            inside = np.all((points >= layout.low - .14) & (points <= layout.high + .14), axis=1)
            if inside.mean() < .64:
                skipped[row.kind] = skipped.get(row.kind, 0) + 1
                continue
            row.points = row.points[inside]
            limits, center = _bounds(points[inside])
            span = np.maximum(limits[3:] - limits[:3], .02)
            if span.max() < .085 or np.any(span > layout.size * .91):
                continue
            reduced = camera.scaled(512)
            row.mask = cv2.resize(row.mask.astype("u1"), (reduced.width, reduced.height),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            if row.mask.sum() < 20:
                continue
            row.camera, row.depth = reduced, None
            rows.setdefault(row.kind, []).append((row, limits, center))
    tracks = []
    for kind, detections in rows.items():
        groups = []
        for row, box, center in sorted(detections, key=lambda item: (-item[0].score, item[0].frame)):
            if row.frame % 5 == 1:
                continue
            matches = []
            for group in groups:
                if any(row.frame == known.frame for known in group.train):
                    continue
                score = association(box, center, group)
                if score is not None:
                    matches.append((score, group))
            if matches:
                group = max(matches, key=lambda value: value[0])[1]
                count = min(9, len(group.train))
                group.bounds = (group.bounds * count + box) / (count + 1)
                group.center = (group.center * count + center) / (count + 1)
                group.train.append(row)
            else:
                groups.append(Instance(kind, box, center, [row]))
        for row, box, center in detections:
            if row.frame % 5 != 1:
                continue
            matches = [(association(box, center, group), group) for group in groups]
            matches = [(score, group) for score, group in matches if score is not None and
                       not any(previous.frame == row.frame for previous in group.check)]
            if matches:
                max(matches, key=lambda value: value[0])[1].check.append(row)
        tracks.extend(groups)
    results, rejected = [], []
    for track in sorted(tracks, key=lambda item: (-len(item.train), item.kind)):
        if len(track.train) < 4 or len(track.check) < 2:
            if len(track.train) >= 2:
                rejected.append(dict(label=track.kind, state="too_few_independent_views", views=len(track.train),
                                     check_views=len(track.check), center_m=track.center.tolist()))
            continue
        if any(box_iou(track.bounds, other.bounds) > .43 and
               np.linalg.norm(track.center - other.center) < .26 for other in results):
            continue
        center = layout.local(track.center)
        keep_train = choose_diverse(track.train, center, 20, angle=6)
        keep_check = choose_diverse(track.check, center, 5, angle=7)
        if len(keep_train) < 3 or len(keep_check) < 2:
            rejected.append(dict(label=track.kind, state="insufficient_view_baseline", center_m=track.center.tolist()))
            continue
        track.key = f"Object_{len(results) + 1:03d}"
        track.train, track.check = keep_train, keep_check
        results.append(track)
    return results, rejected, skipped


def association(box, center, group):
    span = np.maximum(box[3:] - box[:3], .035)
    width = np.maximum(group.bounds[3:] - group.bounds[:3], .035)
    distance = np.linalg.norm((center - group.center) / np.maximum(np.maximum(span, width), .22))
    overlap = box_iou(box, group.bounds)
    if distance > .76 or (overlap < .09 and distance > .37):
        return None
    return overlap - distance * .55


def rgba_crop(image, mask):
    visible = cv2.resize(mask.astype("u1"), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    y, x = np.nonzero(visible)
    if not len(x):
        raise ValueError("An object crop has no foreground pixels")
    bounds = (slice(max(0, y.min() - 8), min(len(image), y.max() + 9)),
              slice(max(0, x.min() - 8), min(image.shape[1], x.max() + 9)))
    return np.dstack((image[bounds], visible[bounds] * 255))


def condition_object(model, item, frames, layout):
    rows = choose_diverse(item.train, layout.local(item.center), 4, angle=15)
    photos = []
    for row in rows:
        image = _read_rgb(frames[row.frame]["photo"])
        crop = rgba_crop(image, row.mask)
        rgb = Image.fromarray(crop).convert("RGBA")
        background = Image.new("RGBA", rgb.size, (118, 118, 118, 255))
        background.alpha_composite(rgb)
        photos.append(np.asarray(background.convert("RGB")))
    try:
        decision = model.chat(f"The numbered crops show the proposed object '{item.kind}' from registered cameras. "
            "Decide whether the same physical object is visible across the crops. Identify the most complete view "
            "that shows its front. That numbered crop is front and usable contains the other clear views plus front. "
            "Flag combined adjacent objects or background masks as same_object false. Return the specified JSON.",
            [montage(photos)], REFERENCE_SCHEMA)
        if (not isinstance(decision, dict) or type(decision.get("same_object")) is not bool or
                type(decision.get("front")) is not int or not isinstance(decision.get("usable"), list) or
                not all(type(i) is int and 1 <= i <= len(rows) for i in [decision["front"], *decision["usable"]])):
            raise ValueError("Invalid VLM photo selection")
        if decision["same_object"] and decision["front"] not in decision["usable"]:
            raise ValueError("VLM omitted its front image from usable images")
    except (RuntimeError, KeyError, ValueError) as error:
        decision = dict(same_object=True, front=1, usable=list(range(1, len(rows) + 1)), fallback=str(error))
    if not decision["same_object"]:
        return dict(decision=decision, reviewed=[row.frame for row in rows], views={})
    front = rows[decision["front"] - 1]
    choices = {"front": front.frame}
    allowed = {rows[i - 1].frame for i in decision["usable"]}
    denied = {row.frame for row in rows} - allowed
    directions = [(row, layout.points(row.camera.center) - item.center) for row in item.train
                  if row.frame != front.frame and row.frame not in denied]
    base = layout.points(front.camera.center) - item.center
    front_angle = math.atan2(base[0], base[2])
    for direction, angle in (("left", -np.pi / 2), ("right", np.pi / 2), ("back", np.pi)):
        candidates = []
        for row, vector in directions:
            measured = math.atan2(vector[0], vector[2]) - front_angle
            error = abs((measured - angle + np.pi) % (2 * np.pi) - np.pi)
            if error <= np.deg2rad(34) and abs(vector[1] / max(np.linalg.norm(vector), .001)) < .78:
                candidates.append((error - .12 * row.score, row.frame))
        if candidates:
            choices[direction] = min(candidates)[1]
    return dict(decision=decision, reviewed=[row.frame for row in rows], views=choices)


def write_crops(item, views, folder, cameras, archive_path, maps):
    listed = {row.frame: row for row in item.train}
    images, colors = {}, []
    with zipfile.ZipFile(archive_path) as archive:
        for direction, index in views.items():
            row = listed[index]
            original = cameras[index]
            rgb = read_photo(archive, original, original.scaled(2400), maps)
            rgba = rgba_crop(rgb, row.mask)
            colors.append(rgba[rgba[:, :, 3] > 0, :3][::15])
            photo = Image.fromarray(rgba)
            photo.thumbnail((880, 880), Image.Resampling.LANCZOS)
            path = folder / f"{direction}-{index:03d}.png"
            photo.save(path)
            images[direction] = str(path)
    return images, np.median(np.concatenate(colors), axis=0).astype("u1").tolist()


def pose_points(points, pose):
    center, size, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    return (points - .5) * size @ rotation.T + center


def fit_object(vertices, faces, item, layout):
    surface = _points_on_surface(vertices, faces)
    measured = layout.points(np.concatenate([row.points for row in item.train]))
    low, high = np.quantile(measured, [.035, .965], axis=0)
    raw_size = np.clip(high - low, .045, layout.size * .75)
    floor, roof = layout.low[1], layout.high[1]
    grounded = bool(low[1] - floor < max(.11, raw_size[1] * .16) and raw_size[1] > .20)
    mounted = bool(roof - high[1] < max(.075, raw_size[1] * .16) and low[1] > roof - 1.)
    lower = low.copy()
    if grounded:
        lower[1] = floor
    upper = high.copy()
    if mounted:
        upper[1] = roof
    center = (lower + upper) / 2
    desired = np.maximum(upper - lower, .045)
    center_local = layout.local(center)
    fit_rows = choose_diverse(item.train, center_local, 7, angle=9)

    def comparison(rows):
        entries = []
        for row in rows:
            camera = row.camera.scaled(224)
            mask = cv2.resize(row.mask.astype("u1"), (camera.width, camera.height),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
            entries.append((camera, mask))
        return entries

    training, holdout = comparison(fit_rows), comparison(item.check)

    def score(points, pose, rows):
        posed = layout.local(pose_points(points, pose))
        scores = []
        for camera, mask in rows:
            predicted = _point_mask(camera, posed)
            scores.append(np.count_nonzero(predicted & mask) / max(1, np.count_nonzero(predicted | mask)))
        return float(np.median(scores))

    options = []
    for orient in signed_rotations():
        rotated = vertices @ orient
        offset, dimensions = rotated.min(0), np.ptp(rotated, axis=0)
        if dimensions.min() <= 1e-8:
            continue
        points = (surface @ orient - offset) / dimensions
        for yaw in (0., np.pi / 4):
            c, s = np.cos(yaw), np.sin(yaw)
            basis = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
            rotated_measured = (measured - center) @ basis
            bounds = np.quantile(rotated_measured, [.035, .965], axis=0)
            size = np.maximum(bounds[1] - bounds[0], .045)
            size[1] = desired[1]
            distortion = size / dimensions
            if distortion.max() > 5.2 * distortion.min():
                continue
            pose = center.copy(), size, yaw
            fit = score(points, pose, training) - .036 * float(np.std(np.log(distortion)))
            options.append((fit, pose, points, (rotated - offset) / dimensions))
    if not options:
        return None
    _, initial, points, normalized = max(options, key=lambda entry: entry[0])
    pose, fit = initial, score(points, initial, training)
    for step in (.12, .055, .025):
        for dimension in range(7):
            for sign in (-1, 1):
                offset, size, yaw = pose[0].copy(), pose[1].copy(), pose[2]
                if dimension < 3:
                    if dimension == 1 and (grounded or mounted):
                        continue
                    offset[dimension] += sign * step * max(.30, initial[1][dimension])
                elif dimension < 6:
                    axis = dimension - 3
                    size[axis] = np.clip(size[axis] * (1 + sign * step), .70 * initial[1][axis], 1.30 * initial[1][axis])
                else:
                    yaw += sign * step * 1.7
                if grounded:
                    offset[1] = floor + size[1] / 2
                if mounted:
                    offset[1] = roof - size[1] / 2
                if np.linalg.norm(offset - center) > max(.13, .28 * initial[1].max()):
                    continue
                trial = offset, size, yaw
                trial_score = score(points, trial, training)
                if trial_score > fit:
                    pose, fit = trial, trial_score
    placed = pose_points(normalized, pose)
    surface_samples = pose_points(points, pose)
    heldout = score(points, pose, holdout)
    distances = cKDTree(surface_samples).query(measured[::5], workers=1)[0]
    gap = float(np.median(distances))
    inside = bool(np.mean(np.all((placed >= layout.low - .08) & (placed <= layout.high + .08), axis=1)) >= .98)
    return dict(normalized=normalized, pose=pose, training_iou=fit, holdout_iou=heldout, contact_floor=grounded,
                contact_ceiling=mounted, scan_gap_m=gap, inside_room=inside)
