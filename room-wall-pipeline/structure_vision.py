"""Local vision inference and metric association for the structured reconstruction."""

from dataclasses import dataclass, field
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


LABELS = {"office chair": "Chair", "desk": "Desk", "sofa": "Sofa",
          "storage cabinet": "Cabinet", "computer monitor": "Monitor",
          "acoustic desk divider": "Divider", "window": "Window", "door": "Door",
          "glass partition": "Glass", "person": "Person"}
OPENINGS = {"Window", "Door", "Glass"}
MINIMUM = {"Chair": (0.32, 0.55, 0.30), "Desk": (0.58, 0.50, 0.38),
           "Sofa": (0.65, 0.48, 0.52), "Cabinet": (0.35, 0.45, 0.23),
           "Monitor": (0.25, 0.20, 0.08), "Divider": (0.40, 0.19, 0.035)}
MAXIMUM = {"Chair": (1.15, 1.60, 1.15), "Desk": (2.6, 1.25, 1.5),
           "Sofa": (3.5, 1.40, 1.65), "Cabinet": (3.6, 2.65, 1.5),
           "Monitor": (1.2, .80, .52), "Divider": (2.6, 1.1, 0.45)}


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def worker(request):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, AutoModelForZeroShotObjectDetection
    from transformers import AutoProcessor, Sam2Model, Sam2Processor

    if not torch.cuda.is_available():
        raise RuntimeError("This vision worker requires a CUDA PyTorch environment")
    torch.backends.cuda.matmul.allow_tf32 = True
    config = json.loads(request.read_text(encoding="utf-8"))
    rows = config["frames"]
    labels_by_prompt = config.get("labels", LABELS)
    model_id = "IDEA-Research/grounding-dino-tiny"
    sam_id = "facebook/sam2.1-hiera-tiny"
    if any(not Path(row["masks"]).is_file() for row in rows):
        detector_processor = AutoProcessor.from_pretrained(model_id)
        detector = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).eval().to("cuda")
        sam_processor = Sam2Processor.from_pretrained(sam_id)
        sam = Sam2Model.from_pretrained(sam_id).eval().to("cuda")
        vocabulary = list(labels_by_prompt)
        groups = [vocabulary[index:index + 12] for index in range(0, len(vocabulary), 12)]
        for i, row in enumerate(rows):
            destination = Path(row["masks"])
            if destination.is_file():
                continue
            with Image.open(row["photo"]) as image:
                image = image.convert("RGB")
            if row.get("mask_enabled", True):
                with torch.inference_mode():
                    ranked = []
                    for group in groups:
                        inputs = detector_processor(images=image, text=". ".join(group) + ".",
                                                    return_tensors="pt").to("cuda")
                        result = detector_processor.post_process_grounded_object_detection(
                            detector(**inputs), inputs.input_ids, threshold=0.28, text_threshold=0.23,
                            target_sizes=[(image.height, image.width)])[0]
                        for score, text, box in zip(result["scores"].tolist(), result["text_labels"], result["boxes"].tolist()):
                            label = text.lower().strip(". ")
                            kind = labels_by_prompt.get(label)
                            if kind is None and "labels" in config and label:
                                matches = {labels_by_prompt[entry] for entry in group if entry.endswith(" " + label)}
                                if len(matches) == 1:
                                    kind = next(iter(matches))
                            if kind is not None:
                                ranked.append((score, kind, box))
                    ranked.sort(reverse=True)
                    labels, scores, boxes = [], [], []
                    for score, kind, box in ranked:
                        if (box[2] - box[0]) * (box[3] - box[1]) < 150:
                            continue
                        if any(kind == bound and box_iou(box, other) > 0.66 for bound, other in zip(labels, boxes)):
                            continue
                        labels.append(kind)
                        scores.append(score)
                        boxes.append(box)
                        if len(boxes) == 32:
                            break
                    if boxes:
                        inputs = sam_processor(images=image, input_boxes=[boxes], return_tensors="pt").to("cuda")
                        prediction = sam(**inputs, multimask_output=False)
                        masks = sam_processor.post_process_masks(
                            prediction.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][:, 0].numpy()
                        scores = np.asarray(scores) * np.clip(prediction.iou_scores[0, :, 0].cpu().numpy(), .2, 1)
                    else:
                        masks = np.zeros((0, image.height, image.width), dtype=bool)
            else:
                labels, scores = [], []
                masks = np.zeros((0, image.height, image.width), dtype=bool)
            atomic_npz(destination, labels=np.asarray(labels, dtype="U64"), scores=np.asarray(scores, dtype="f4"),
                       masks=np.packbits(masks, axis=-1), shape=np.array((image.height, image.width)))
            if (i + 1) % 16 == 0:
                print(f"Grounded SAM2 {i + 1}/{len(rows)}", flush=True)
        del detector, detector_processor, sam, sam_processor
        torch.cuda.empty_cache()
    depth_rows = [row for row in rows if row.get("prior") and not Path(row["prior"]).is_file()]
    if depth_rows:
        depth_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
        try:
            processor = AutoImageProcessor.from_pretrained(depth_id)
            model = AutoModelForDepthEstimation.from_pretrained(depth_id).eval().to("cuda")
        except (OSError, RuntimeError) as error:
            print(f"Depth Anything unavailable. Retaining measured Meshroom depth: {error}", flush=True)
            return
        for i, row in enumerate(depth_rows):
            try:
                with Image.open(row["photo"]) as image, torch.inference_mode():
                    size = (image.height, image.width)
                    inputs = processor(images=image.convert("RGB"), return_tensors="pt").to("cuda")
                    result = processor.post_process_depth_estimation(model(**inputs), target_sizes=[size])[0]
                    atomic_npz(Path(row["prior"]), depth=result["predicted_depth"].cpu().numpy().astype("f2"))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("Depth Anything exhausted available GPU memory. Retaining measured Meshroom depth.", flush=True)
                break
            if (i + 1) % 16 == 0:
                print(f"Metric depth {i + 1}/{len(depth_rows)}", flush=True)


def box_iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a) // 2
    intersect = np.prod(np.maximum(0, np.minimum(a[n:], b[n:]) - np.maximum(a[:n], b[:n])))
    union = np.prod(a[n:] - a[:n]) + np.prod(b[n:] - b[:n]) - intersect
    return float(intersect / max(union, 1e-9))


def unproject(camera, x, y, depth):
    k = camera.intrinsics
    view = np.column_stack(((x - k[0, 2]) / k[0, 0] * depth, (y - k[1, 2]) / k[1, 1] * depth, depth))
    return view @ camera.rotation + camera.center


def project(camera, points):
    view = (points - camera.center) @ camera.rotation.T
    homogeneous = view @ camera.intrinsics.T
    return homogeneous[:, :2] / np.maximum(view[:, 2:3], 1e-7), view[:, 2]


def depth_prior(camera, reference, predicted):
    valid = (reference > 0) & np.isfinite(predicted) & (predicted > 0.02)
    valid &= (np.abs(cv2.Laplacian(reference, cv2.CV_32F)) < 0.02)
    if valid.sum() < 1400:
        return None
    a, b = predicted[valid][::19].astype(np.float64), reference[valid][::19]
    keep = np.ones(len(a), dtype=bool)
    for _ in range(4):
        design = np.column_stack((a[keep], np.ones(keep.sum())))
        slope, bias = np.linalg.lstsq(design, b[keep], rcond=None)[0]
        errors = np.abs(slope * a + bias - b)
        keep = errors <= max(0.015, 2.6 * np.median(errors))
    if slope <= 0 or np.median(errors) > 0.095 or keep.sum() < 65:
        return None
    depth = predicted.astype("f4") * slope + bias
    height, width = depth.shape
    y, x = np.mgrid[0:height:6, 0:width:6]
    keep = ((x < width - 3) & (y < height - 3) & (depth[y, x] > 0.08)
            & (np.abs(cv2.Laplacian(depth, cv2.CV_32F)[y, x]) < .028))
    y, x = y[keep], x[keep]
    a = unproject(camera, x, y, depth[y, x])
    b = unproject(camera, x + 3, y, depth[y, x + 3])
    c = unproject(camera, x, y + 3, depth[y + 3, x])
    norm = np.cross(b - a, c - a)
    norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-12)
    return np.column_stack((a, norm))[::3].astype("f4")


@dataclass
class Observation:
    kind: str
    frame: int
    score: float
    mask: np.ndarray
    points: np.ndarray
    camera: object
    depth: np.ndarray


@dataclass
class Track:
    kind: str
    rows: list = field(default_factory=list)

    def points(self):
        return np.concatenate([row.points for row in self.rows])


def unpack_masks(path):
    with np.load(path, allow_pickle=False) as data:
        width = int(data["shape"][1])
        return data["labels"], data["scores"], np.unpackbits(data["masks"], axis=-1, count=width).astype(bool)


def observations(frame, camera, depth, path):
    labels, scores, masks = unpack_masks(path)
    result = []
    for kind, score, mask in zip(labels, scores, masks):
        minimum = 180 if kind in OPENINGS else 95
        if kind == "Person" or score < .20 or mask.sum() < minimum or mask.mean() > .82:
            continue
        core = cv2.erode(mask.astype("u1"), np.ones((3, 3), "u1")).astype(bool) & (depth > 0)
        y, x = np.nonzero(core)
        if len(y) < 40 and kind not in OPENINGS:
            continue
        take = np.linspace(0, len(y) - 1, min(460, len(y)), dtype=int)
        y, x = y[take], x[take]
        z = depth[y, x]
        if len(z):
            z_median = np.median(z)
            tol = max(.20, min(.70, 3 * np.median(np.abs(z - z_median))))
            inside = np.abs(z - z_median) < tol
            points = unproject(camera, x[inside], y[inside], z[inside])
        else:
            points = np.empty((0, 3))
        result.append(Observation(str(kind), frame, float(score), mask, points, camera, depth))
    return result


def _compact(points):
    bounds = np.quantile(points, [.06, .94], axis=0)
    return bounds.ravel(), np.median(points, axis=0)


def associate(rows, layout):
    from scipy.spatial import cKDTree

    tracks = []
    for observation in sorted(rows, key=lambda row: (-row.score, row.frame)):
        if observation.kind not in MINIMUM or len(observation.points) < 25:
            continue
        p = layout.points(observation.points)
        bounds, center = _compact(p)
        matches = []
        for track in tracks:
            if observation.kind != track.kind or any(row.frame == observation.frame for row in track.rows):
                continue
            q = layout.points(track.points())
            qb, qc = _compact(q)
            dist = np.linalg.norm((center - qc) * (1, 1.5, 1))
            limit = 0.56 if observation.kind in {"Desk", "Sofa", "Cabinet"} else 0.36
            if dist > limit or abs(center[1] - qc[1]) > .35:
                continue
            sharing = np.mean(cKDTree(q).query(p, k=1)[0] < .125)
            overlap = box_iou(bounds, qb)
            if sharing >= .19 or overlap >= .16:
                matches.append((sharing + overlap - dist * 0.4, track))
        if matches:
            max(matches, key=lambda pair: pair[0])[1].rows.append(observation)
        else:
            tracks.append(Track(observation.kind, [observation]))
    return [track for track in tracks if len(track.rows) >= 3 and
            np.linalg.norm(np.ptp(np.array([x.camera.center for x in track.rows]), axis=0)) >= .10]


def find_openings(rows, layout):
    groups = []
    for obs in rows:
        if obs.kind not in OPENINGS:
            continue
        y, x = np.nonzero(obs.mask)
        take = np.linspace(0, len(x) - 1, min(len(x), 360), dtype=int)
        direction = layout.points(unproject(obs.camera, x[take], y[take], np.ones(len(take))))
        center = layout.points(obs.camera.center)
        direction -= center
        options = []
        for axis in (0, 2):
            cross = 2 - axis
            for sign, limits in ((-1, layout.low), (1, layout.high)):
                denominator = direction[:, axis]
                times = np.divide(limits[axis] - center[axis], denominator,
                                  out=np.full(len(denominator), -1.0), where=np.abs(denominator) > 1e-8)
                hit = center + times[:, None] * direction
                good = (times > .15) & np.all((hit >= layout.low - .10) & (hit <= layout.high + .10), axis=1)
                if good.mean() < .68:
                    continue
                rect = np.quantile(hit[good][:, [cross, 1]], [.03, .97], axis=0).ravel()
                span = rect[2:] - rect[:2]
                if span[0] < .46 or span[1] < .45 or np.prod(span) > layout.size[cross] * layout.size[1] * .80:
                    continue
                if obs.kind == "Door" and rect[1] > layout.low[1] + .30:
                    continue
                score = good.mean() - 0.08 * np.median(times[good])
                if len(obs.points):
                    scan_gap = abs(np.median(layout.points(obs.points)[:, axis]) - limits[axis])
                    score -= .16 * min(2, scan_gap)
                options.append((score, axis, sign, rect))
        if not options:
            continue
        _, axis, sign, rect = max(options, key=lambda option: option[0])
        compatible = [g for g in groups if g["axis"] == axis and g["sign"] == sign and
                      obs.frame not in g["frames"] and box_iou(np.median(g["bounds"], axis=0), rect) > .30]
        if compatible:
            group = max(compatible, key=lambda g: box_iou(np.median(g["bounds"], axis=0), rect))
        else:
            group = dict(axis=axis, sign=sign, bounds=[], frames=[], labels=[])
            groups.append(group)
        group["frames"].append(obs.frame)
        group["bounds"].append(rect)
        group["labels"].append(obs.kind)
    result = []
    for group in groups:
        if len(group["frames"]) < 3:
            continue
        rect = np.median(group["bounds"], axis=0)
        matches = [box_iou(rect, b) for b in group["bounds"]]
        if np.median(matches) < .47:
            continue
        kind = max(sorted(set(group["labels"])), key=group["labels"].count)
        if kind == "Door":
            rect[1] = layout.low[1]
        result.append(dict(kind=kind, axis=group["axis"], sign=group["sign"],
                           rect=rect.tolist(), supporting_views=len(group["frames"]),
                           mask_consistency=float(np.median(matches))))
    result.sort(key=lambda item: item["supporting_views"], reverse=True)
    selected = []
    for row in result:
        if not any(item["axis"] == row["axis"] and item["sign"] == row["sign"] and
                   box_iou(item["rect"], row["rect"]) > .35 for item in selected):
            selected.append(row)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    worker(parser.parse_args().request)
