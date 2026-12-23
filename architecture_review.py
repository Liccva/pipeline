"""Review ambiguous architectural openings against calibrated photos in local Ollama."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from architecture_repair import SCANS, source_cache
from cameras import Camera
from mesh import Room
from pipeline import ROOT, atomic_json
from repair_vlm import LocalOllama, _jpeg
from structure_layout import fit_layout
from structure_vision import project


KINDS = ("window", "door", "open_passage", "glass_partition", "wall", "other", "uncertain")
SCHEMA = dict(type="object", additionalProperties=False,
              required=["kind", "confidence", "same_feature", "explanation"], properties=dict(
                  kind=dict(type="string", enum=list(KINDS)),
                  confidence=dict(type="number", minimum=0, maximum=1),
                  same_feature=dict(type="boolean"), explanation=dict(type="string", maxLength=200)))


def select_photos(opening, layout, cameras, baseline, holdout):
    left, bottom, right, top = opening["rect"]
    axis, side = opening["axis"], opening["sign"]
    corners = np.zeros((4, 3))
    corners[:, 2 - axis] = (left, right, right, left)
    corners[:, 1] = (bottom, bottom, top, top)
    corners[:, axis] = (layout.low if side < 0 else layout.high)[axis]
    local = layout.local(corners)
    views = []
    for index, original in enumerate(cameras):
        if index in holdout:
            continue
        frame = baseline / "observations" / f"view-{index:03d}.png"
        if not frame.is_file():
            continue
        # The vision cache stores rectified images with the same aspect ratio as the camera.
        center = layout.points(original.center)
        vector = corners.mean(axis=0) - center
        incidence = side * vector[axis] / max(np.linalg.norm(vector), .001)
        if incidence < .4:
            continue
        uv, depth = project(original, local)
        low, high = uv.min(axis=0), uv.max(axis=0)
        span = high - low
        if depth.min() <= 0 or span.min() < 45:
            continue
        limits = np.array([original.width, original.height])
        in_view = np.prod(np.maximum(np.minimum(high, limits) - np.maximum(low, 0), 0)) / np.prod(span)
        if in_view < .88 or np.prod(span / limits) > .74:
            continue
        score = float(in_view * incidence * min(1, np.sqrt(np.prod(span / limits)) / .32))
        views.append((score, index, frame, center, uv / limits))
    shots = []
    for _, index, frame, center, uv in sorted(views, key=lambda item: -item[0]):
        if any(np.linalg.norm(center - prev_center) < .55 for _, _, prev_center in shots):
            continue
        photo = cv2.imdecode(np.fromfile(frame, "u1"), cv2.IMREAD_COLOR)
        if photo is None:
            continue
        height, width = photo.shape[:2]
        quad = np.rint(uv * (width, height)).astype("i4")
        low, high = quad.min(0), quad.max(0)
        margin = np.maximum(22, (high - low) // 3)
        x0, y0 = np.maximum(low - margin, 0)
        x1, y1 = np.minimum(high + margin, (width, height))
        cv2.polylines(photo, [quad], True, (65, 195, 255), 2, cv2.LINE_AA)
        shots.append((index, _jpeg(cv2.cvtColor(photo[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)), center))
        if len(shots) == 3:
            break
    return shots


def review(scan, result, model):
    report = json.loads((result / "architecture_report.json").read_bytes())
    holdout = report["holdout"]
    baseline = source_cache(scan, holdout)
    manifest = json.loads((scan / "input/cameras.json").read_bytes())
    cameras = [Camera.from_json(item) for item in manifest["cameras"]]
    layout = fit_layout(Room(scan / "input/room.glb"), cameras)
    candidates = [row for row in report["openings"] if not row["accepted"] and row["supporting_views"] >= 8]
    candidates.sort(key=lambda row: (row.get("duplicate", False), row["connected_rear_fraction"] >= .3,
                                     row["kind"] == "Door", row["supporting_views"]), reverse=True)
    output = result / "opening_review.json"
    findings = []
    for candidate in candidates[:3]:
        shots = select_photos(candidate, layout, cameras, baseline, holdout)
        if len(shots) < 2:
            continue
        print(f'{scan.name}: checking {candidate["kind"]} in {len(shots)} photographs', flush=True)
        record = dict(candidate=candidate, photos=[cameras[index].member for index, _, _ in shots])
        try:
            decision = model.chat(
                "Each photograph shows the projection of one proposed architectural opening with an orange "
                "outline. Identify the physical feature inside it across views. A cabinet, desk screen, reflected "
                "image, or wall marking can resemble an opening. Determine whether the outlined region shows the "
                "same wall opening or leaf in multiple views. A glass wall and furniture are different features. "
                "Choose uncertain for heavy occlusion or mismatched views. Describe the visible evidence briefly. "
                "Return the JSON object with kind, confidence, same_feature and explanation.",
                [payload for _, payload, _ in shots], SCHEMA)
            if (not isinstance(decision, dict) or decision.get("kind") not in KINDS or
                    type(decision.get("same_feature")) is not bool or
                    type(decision.get("confidence")) not in (float, int) or
                    not 0 <= decision["confidence"] <= 1 or not isinstance(decision.get("explanation"), str)):
                raise ValueError("Unexpected local visual review response")
            record["result"] = decision
        except (KeyError, ValueError, RuntimeError) as error:
            record["error"] = str(error)
        findings.append(record)
        atomic_json(output, dict(model=model.model, observations=findings))
    atomic_json(output, dict(model=model.model, observations=findings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", choices=(*SCANS, "all"), nargs="?", default="all")
    parser.add_argument("--queue", type=Path, default=ROOT / "output/repair-queue")
    parser.add_argument("--architecture", type=Path, default=ROOT / "output/architecture")
    parser.add_argument("--model", default="qwen2.5vl:32b")
    args = parser.parse_args()
    model = LocalOllama(args.model)
    try:
        for label in SCANS if args.scan == "all" else (args.scan,):
            review(args.queue / label, args.architecture / label, model)
    finally:
        model.unload()


if __name__ == "__main__":
    main()
