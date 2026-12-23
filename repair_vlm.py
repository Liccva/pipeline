"""Local, multimodal part review and point-prompted SAM2 refinement."""

from dataclasses import dataclass
from pathlib import Path
import argparse
import base64
import io
import json
import math
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image

from structure_vision import atomic_npz, observations


LABELS = ("office_chair", "desk", "desk_partition", "sofa", "cabinet", "whiteboard_stand",
          "monitor", "pc_case", "trash_bin", "cardboard_box", "floor_marker", "wall", "window",
          "door", "other", "unknown")
TEMPLATE_KIND = dict(office_chair="Chair", desk="Desk", desk_partition="Divider",
                     sofa="Sofa", cabinet="Cabinet", monitor="Monitor")
DETECTOR_LABEL = {value: key for key, value in TEMPLATE_KIND.items()}
ACTIONS = ("keep", "refine_mask", "smooth_surface", "complete_part", "unknown")
COMPONENTS = ("none", "leg", "seat", "backrest", "armrest", "base", "tabletop",
              "divider_panel", "monitor_stand", "monitor_screen", "cabinet_panel")
POINT = dict(type="array", items=dict(type="integer", minimum=0, maximum=1000),
             minItems=2, maxItems=2)
PROPERTIES = dict(
    label=dict(type="string", enum=list(LABELS)), confidence=dict(type="number", minimum=0, maximum=1),
    action=dict(type="string", enum=list(ACTIONS)), component=dict(type="string", enum=list(COMPONENTS)),
    is_complete=dict(type=["boolean", "null"]), contains_other_objects=dict(type=["boolean", "null"]),
    positive_points=dict(type="array", maxItems=4, items=POINT),
    negative_points=dict(type="array", maxItems=4, items=POINT),
    reasoning=dict(type="string", maxLength=220))
SCHEMA = dict(type="object", properties=PROPERTIES, required=list(PROPERTIES), additionalProperties=False)
VERIFY = dict(type="object", properties=dict(label=PROPERTIES["label"], action=PROPERTIES["action"],
             confirmed=dict(type="boolean"), reasoning=PROPERTIES["reasoning"]),
             required=["label", "action", "confirmed", "reasoning"], additionalProperties=False)


def _points(items):
    return (isinstance(items, list) and len(items) <= 4 and
            all(isinstance(row, list) and len(row) == 2 and
                all(type(value) is int and 0 <= value <= 1000 for value in row) for row in items))


def validate_review(data):
    if not isinstance(data, dict) or set(data) != set(PROPERTIES):
        raise ValueError("VLM response does not match the repair schema")
    confidence = data["confidence"]
    if (data["label"] not in LABELS or data["action"] not in ACTIONS or data["component"] not in COMPONENTS
            or type(confidence) not in {float, int} or not math.isfinite(confidence) or not 0 <= confidence <= 1
            or any(type(data[key]) not in {bool, type(None)} for key in ("is_complete", "contains_other_objects"))
            or not _points(data["positive_points"]) or not _points(data["negative_points"])
            or not isinstance(data["reasoning"], str) or len(data["reasoning"]) > 220):
        raise ValueError("VLM returned unsupported repair data")
    return data


def vote(ratings, minimum=2):
    # Each rating represents an independent calibrated camera position.
    valid = [row for row in ratings if row["confidence"] >= .60 and row["label"] != "unknown"]
    ranked = {}
    for row in valid:
        action = "refine_mask" if row["contains_other_objects"] is True else row["action"]
        component = row["component"] if action == "complete_part" else "none"
        if action == "complete_part" and (component == "none" or row["is_complete"] is not False):
            action, component = "unknown", "none"
        key = (row["label"], action, component)
        ranked.setdefault(key, []).append(row["confidence"])
    if not ranked:
        return None
    key, scores = max(ranked.items(), key=lambda pair: (len(pair[1]), sum(pair[1])))
    if len(scores) < minimum or len(scores) * 3 < len(ratings) * 2 or np.median(scores) < .65:
        return None
    return dict(label=key[0], action=key[1], component=key[2], agreeing=len(scores),
                views=len(ratings), confidence=float(np.median(scores)))


class LocalOllama:
    def __init__(self, model, url="http://127.0.0.1:11434"):
        from urllib.parse import urlsplit
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
                or parsed.username is not None or parsed.password is not None
                or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
            raise ValueError("VLM endpoint must be a local Ollama HTTP server")
        self.url = url.rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        names = [row.get("name") for row in self._request("/api/tags").get("models", [])]
        preferred = ("qwen3-vl:8b", "qwen2.5vl:7b", "qwen3-vl:4b", "qwen3-vl:32b", "qwen2.5vl:32b")
        model = model if model != "auto" else next((item for item in preferred if item in names), None)
        if model not in names or model is None or model.endswith("-cloud") or model.endswith(":cloud"):
            raise ValueError("No requested local VLM found. Install qwen3-vl:8b or pass an installed vision model.")
        self.model = model
        info = self._request("/api/show", {"model": model})
        if "vision" not in info.get("capabilities", []):
            raise ValueError(f"{model} does not advertise image input")

    def _request(self, path, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=270 if data else 8) as response:
                return json.loads(response.read())
        except urllib.error.URLError as error:
            raise RuntimeError(f"Local Ollama request failed at {path}: {error}") from error

    def chat(self, prompt, images, schema):
        if not images:
            raise ValueError("A furniture review requires actual image evidence")
        result = self._request("/api/chat", dict(model=self.model, stream=False, think=False,
            keep_alive="4m", format=schema, options=dict(temperature=0, num_ctx=4096, num_predict=420),
            messages=[dict(role="user", images=images, content=prompt)]))
        return json.loads(result["message"]["content"])

    def unload(self):
        self._request("/api/generate", dict(model=self.model, stream=False, keep_alive=0))


def _jpeg(image):
    with io.BytesIO() as stream:
        value = Image.fromarray(image)
        value.thumbnail((448, 448), Image.Resampling.LANCZOS)
        value.save(stream, format="JPEG", quality=93)
        return base64.b64encode(stream.getvalue()).decode("ascii")


@dataclass
class View:
    row: object
    photo: np.ndarray
    render: np.ndarray
    surface: np.ndarray
    bounds: tuple

    def payload(self):
        x0, y0, x1, y1 = self.bounds
        frame = self.photo[y0:y1, x0:x1]
        mask = self.row.mask[y0:y1, x0:x1]
        overlay = frame.copy()
        overlay[mask] = (frame[mask] * .64 + np.array((39, 209, 121)) * .36).astype("u1")
        edge = mask & ~cv2.erode(mask.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
        overlay[edge] = (32, 236, 126)
        return [_jpeg(frame), _jpeg(overlay), _jpeg(self.render[y0:y1, x0:x1, :3]),
                _jpeg(self.surface[y0:y1, x0:x1])]


def geometry_shading(camera, depth):
    """Shade rendered depth in camera space so color seams cannot look like holes."""
    height, width = depth.shape
    y, x = np.ogrid[:height, :width]
    k = camera.intrinsics
    xyz = np.empty((height, width, 3), "f4")
    xyz[:, :, 0] = (x - k[0, 2]) * depth / k[0, 0]
    xyz[:, :, 1] = (y - k[1, 2]) * depth / k[1, 1]
    xyz[:, :, 2] = depth
    horizontal = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    vertical = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
    normal = np.cross(horizontal, vertical)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-10)
    color = np.zeros(depth.shape, "u1")
    light = np.array([-.33, -.39, .86], "f4")
    diffuse = np.clip(np.abs(normal @ light), 0, 1)
    color[1:-1, 1:-1] = np.where(depth[1:-1, 1:-1] > 0, 48 + 178 * diffuse, 19)
    return cv2.cvtColor(color, cv2.COLOR_GRAY2RGB)


def build_view(row, image, render, surface=None):
    y, x = np.nonzero(row.mask)
    pad_x = max(20, round((x.max() - x.min()) * .28))
    pad_y = max(20, round((y.max() - y.min()) * .28))
    if surface is None:
        surface = geometry_shading(row.camera, row.depth)
    return View(row, image, render, surface, (max(0, x.min() - pad_x), max(0, y.min() - pad_y),
                min(image.shape[1], x.max() + pad_x + 1), min(image.shape[0], y.max() + pad_y + 1)))


def review_view(vlm, view, prior_label, dimensions, base_height):
    prompt = (
        "Four crops share the exact same camera: 1 real photo, 2 the same photo with a green target mask, "
        "3 the current textured scan, 4 gray shaded scan geometry without textures. Evaluate the green mask "
        "and compare the scan geometry. Use image 4 to distinguish holes and dents from color seams. "
        f"Detector guess: {prior_label}. Approximate metric dimensions XYZ: {dimensions}. "
        f"Estimated bottom height above the floor: {base_height:.3f} m. Measurements can include merged parts. "
        "Pick keep for acceptable geometry, refine_mask if different objects are merged, smooth_surface for "
        "jitter on an existing surface, complete_part only for a clearly visible component absent in the mesh. "
        "A hidden or offscreen part is unknown, not missing. A shadow or printed edge is not a geometric hole. "
        "For a merged mask give positive and negative click coordinates in the first crop on a 0-1000 grid. "
        "Positive clicks are inside the intended object, negative clicks on the attached foreign object. "
        "Use empty arrays if uncertain. One short observable reason. " + json.dumps(SCHEMA))
    return validate_review(vlm.chat(prompt, view.payload(), SCHEMA))


def confirm(vlm, views, decision):
    images = [image for view in views[:2] for image in view.payload()]
    prompt = ("Independently compare each group of four crops: photo, mask, textured scan, gray scan geometry. Decide the "
              "object class and the least intrusive useful action. Confirm the proposed action only when visible "
              "in both views. Treat occlusion and new props as uncertainty. "
              f"Proposal to check: {decision['label']}, {decision['action']}, {decision['component']}. "
              + json.dumps(VERIFY))
    result = vlm.chat(prompt, images, VERIFY)
    if (not isinstance(result, dict) or set(result) != set(VERIFY["required"])
            or result["label"] not in LABELS or result["action"] not in ACTIONS
            or type(result["confirmed"]) is not bool or not isinstance(result["reasoning"], str)
            or len(result["reasoning"]) > 220):
        raise ValueError("VLM verification does not match its schema")
    return result


def diverse(rows, center, maximum=5):
    remaining = sorted(rows, key=lambda row: -row.score)
    selected, directions = [], []
    for row in remaining:
        delta = row.camera.center - center
        delta /= max(np.linalg.norm(delta), 1e-9)
        if any(delta @ direction > np.cos(np.deg2rad(13)) for direction in directions):
            continue
        selected.append(row)
        directions.append(delta)
        if len(selected) >= maximum:
            break
    return selected


def prompt_request(view, result, photo, folder, prefix, kind):
    """Use VLM clicks only when they also agree with measurable mask geometry."""
    x0, y0, x1, y1 = view.bounds
    row = view.row
    mask = row.mask
    if not mask.any():
        return None
    distance = cv2.distanceTransform(mask.astype("u1"), cv2.DIST_L2, 3)
    def valid_clicks(key, allowed):
        coords = []
        for x, y in result[key]:
            x = min(x1 - 1, x0 + round(x * (x1 - x0 - 1) / 1000))
            y = min(y1 - 1, y0 + round(y * (y1 - y0 - 1) / 1000))
            if allowed[y, x]:
                coords.append([x, y])
        return coords
    positive = valid_clicks("positive_points", distance >= 2)
    negative = valid_clicks("negative_points", distance >= 1)
    if not positive or not negative or min(np.linalg.norm(np.array(a) - b)
                                         for a in positive for b in negative) < 6:
        return None
    prior = folder / f"{prefix}-{row.frame:03d}-prior.npz"
    target = folder / f"{prefix}-{row.frame:03d}-revised.npz"
    atomic_npz(prior, mask=mask)
    return dict(photo=photo, frame=row.frame, prior=str(prior), output=str(target),
                points=positive + negative, flags=[1] * len(positive) + [0] * len(negative),
                score=row.score, kind=kind)


def replace_mask(request, original):
    path = Path(request["output"])
    if not path.is_file():
        return None
    updated = observations(original.frame, original.camera, original.depth, path)
    return updated[0] if updated else None


def sam_worker(manifest):
    import torch
    from transformers import Sam2Model, Sam2Processor
    requests = json.loads(manifest.read_text(encoding="utf-8"))
    requests = [row for row in requests if not Path(row["output"]).is_file()]
    if not requests:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("SAM2 refinement requires the installed CUDA vision environment")
    checkpoint = "facebook/sam2.1-hiera-tiny"
    processor = Sam2Processor.from_pretrained(checkpoint)
    model = Sam2Model.from_pretrained(checkpoint).eval().to("cuda")
    for request in requests:
        with Image.open(request["photo"]) as photo, np.load(request["prior"], allow_pickle=False) as data:
            photo, prior = photo.convert("RGB"), data["mask"]
        with torch.inference_mode():
            inputs = processor(images=photo, input_points=[[request["points"]]],
                input_labels=[[request["flags"]]], return_tensors="pt").to("cuda")
            prediction = model(**inputs)
            masks = processor.post_process_masks(
                prediction.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][0].numpy()
            scores = prediction.iou_scores[0, 0].cpu().numpy()
        coords = np.array(request["points"])
        labels = np.array(request["flags"], dtype=bool)
        candidates = []
        for mask, score in zip(masks, scores):
            check = mask[coords[:, 1], coords[:, 0]]
            overlap = (mask & prior).sum() / max(1, (mask | prior).sum())
            if (np.all(check == labels) and .27 <= overlap <= .94
                    and .28 * prior.sum() <= mask.sum() <= 1.12 * prior.sum()):
                candidates.append((float(score) + .18 * overlap, mask))
        if candidates:
            _, preferred = max(candidates, key=lambda row: row[0])
            atomic_npz(Path(request["output"]), labels=np.asarray([request["kind"]]),
                       scores=np.asarray([request["score"]], dtype="f4"), shape=np.asarray(prior.shape),
                       masks=np.packbits(preferred[None], axis=-1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    sam_worker(parser.parse_args().manifest)
