"""Fit a shared chair mesh to a short row in ASI, with local visual review."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from architecture_repair import source_cache
from cameras import Camera, fingerprint
from gpu import Renderer
from mesh import Primitive, Room
from pipeline import ROOT, atomic_json, bake, run_lock
from repair_pipeline import _save_original_atlases
from repair_vlm import LocalOllama, _jpeg, diverse
from structure_layout import fit_layout, world_transform
from structure_scene import Scene, _scan_part, _samples_for_mask, place, write_glb
from structure_vision import associate, observations, project


ASI = ROOT / "output/repair-queue/asi"
BASE = ROOT / "output/architecture/asi/room_architecture.glb"
SCOPE = "three_adjacent_chairs_against_solid_wall"
JUDGE_SCHEMA = dict(type="object", additionalProperties=False, required=["choice", "reason"], properties=dict(
    choice=dict(type="string", enum=["original", "rebuilt", "uncertain"]),
    reason=dict(type="string", maxLength=160)))


def load_inputs():
    manifest_path = ASI / "input/cameras.json"
    manifest = json.loads(manifest_path.read_bytes())
    previous = json.loads((ASI / "result/repair_report.json").read_bytes())
    architecture = json.loads(BASE.with_name("architecture_report.json").read_bytes())
    if architecture["output"] != BASE.name or not architecture["passed_photo_check"] or not BASE.is_file():
        raise ValueError("The validated ASI architecture GLB is required")
    baseline = source_cache(ASI, previous["global_holdout"])
    paths = sorted((baseline / "observations").glob("view-*-masks.npz"))
    frames = {}
    for path in paths:
        index = int(path.name.split("-")[1])
        depth = path.with_name(path.name.replace("-masks", "-depth"))
        photo = path.with_name(path.name.replace("-masks.npz", ".png"))
        if 0 <= index < len(manifest["cameras"]) and photo.is_file() and depth.is_file():
            frames[index] = dict(mask=path, photo=photo, depth=depth)
    if len(frames) < 40 or manifest["schema"] != 1:
        raise ValueError("ASI requires its completed cache of rectified photographs, masks and depth maps")
    photos = ASI / "input/photos.zip"
    mesh = ASI / "input/room.glb"
    if not photos.is_file() or not mesh.is_file():
        raise ValueError("Missing calibrated input mesh or photo archive")
    return manifest, baseline, frames, mesh, photos


def read_depth(frame):
    with np.load(frame["depth"], allow_pickle=False) as archive:
        return archive["depth"].astype(np.float32)


def find_row(cameras, frames, layout, count):
    wall = layout.high[2]
    training, validation = [], []
    for index, frame in frames.items():
        depth = read_depth(frame)
        camera = cameras[index].scaled(depth.shape[1])
        for detection in observations(index, camera, depth, frame["mask"]):
            if detection.kind != "Chair" or len(detection.points) < 60 or detection.score < .22:
                continue
            points = layout.points(detection.points)
            x, y, z = np.median(points, axis=0)
            if not (-.76 <= x <= 1.26 and .30 <= y <= .75 and wall - .66 <= z <= wall + .21):
                continue
            detection.depth = None
            (validation if index % 5 == 1 else training).append(detection)
    options = []
    for track in associate(training, layout):
        points = layout.points(track.points())
        center = np.median(points, axis=0)
        span = np.subtract(*np.quantile(points, [.95, .05], axis=0))
        if not (.34 <= span[0] <= .68 and .41 <= span[1] <= .90 and len(track.rows) >= 9):
            continue
        center_local = layout.local(center)
        training_rows = diverse(track.rows, center_local, maximum=9)
        ranked = [(row, np.median(layout.points(row.points), axis=0)) for row in validation]
        check_rows = [row for row, observed in ranked if abs(observed[0] - center[0]) < .19
                      and abs(observed[1] - center[1]) < .20 and abs(observed[2] - center[2]) < .38]
        by_frame = {}
        for row in sorted(check_rows, key=lambda item: -item.score):
            by_frame.setdefault(row.frame, row)
        check_rows = diverse(list(by_frame.values()), center_local, maximum=4)
        if len(training_rows) >= 4 and len(check_rows) >= 2:
            options.append(dict(center=center, train=training_rows, check=check_rows, views=len(track.rows),
                                references=track.rows,
                                fit_views=[_samples_for_mask(row) for row in training_rows],
                                check_views=[_samples_for_mask(row) for row in check_rows]))
    options.sort(key=lambda item: item["center"][0])
    groups = []
    for length in range(1, count + 1):
        for start in range(len(options) - length + 1):
            group = options[start:start + length]
            gaps = np.diff([item["center"][0] for item in group])
            if np.all((gaps >= .36) & (gaps <= .68)):
                groups.append(group)
    if not groups:
        raise ValueError("No seats in the ASI pilot row had enough independent photo masks")
    chairs = max(groups, key=lambda group: (len(group), sum(item["views"] for item in group)))
    for index, item in enumerate(chairs, 1):
        item["name"] = f"ASI_Row_Chair_{index:02d}"
    return chairs


def photo_crop(row, frame):
    with Image.open(frame["photo"]) as image:
        rgb = np.asarray(image.convert("RGB"))
    y, x = np.nonzero(row.mask)
    dx, dy = max(14, int(np.ptp(x) * .19)), max(14, int(np.ptp(y) * .27))
    crop = (slice(max(0, y.min() - dy), min(row.camera.height, y.max() + dy + 1)),
            slice(max(0, x.min() - dx), min(row.camera.width, x.max() + dx + 1)))
    return rgb, crop


def choose_style(model, chairs, frames):
    from asi_chair_asset import STYLES

    style_schema = dict(type="object", additionalProperties=False,
                        required=["style", "back", "frame", "confidence", "reason"], properties=dict(
        style=dict(type="string", enum=[*STYLES, "uncertain"]),
        back=dict(type="string", enum=["mesh", "upholstery", "uncertain"]),
        frame=dict(type="string", enum=["silver", "dark", "uncertain"]),
        confidence=dict(type="number", minimum=0, maximum=1), reason=dict(type="string", maxLength=160)))
    exemplar = max(chairs, key=lambda item: item["views"])
    full = [row for row in exemplar["train"] if not row.mask[-5:].any()]
    available = full if len(full) >= 3 else exemplar["train"]
    chosen = diverse(available, np.median(np.concatenate([row.points for row in available]), axis=0), maximum=3)
    pictures = []
    for row in chosen:
        rgb, crop = photo_crop(row, frames[row.frame])
        pictures.append(_jpeg(rgb[crop]))
    decision = model.chat(
        "These are calibrated crops of one armless auditorium chair, possibly with identical neighbors. "
        "Describe the chair construction visibly supported by multiple views. A sled has paired floor runners "
        "with front and rear legs. Four legs have separate feet. A cantilever has no rear upright. "
        "Choose uncertain if feet are cropped. Distinguish dark mesh from upholstered back, and silver tubing "
        "from dark painted tubing. Return the specified JSON and one short reason.", pictures, style_schema)
    if (not isinstance(decision, dict) or set(decision) != set(style_schema["required"]) or
            any(decision[key] not in style_schema["properties"][key]["enum"] for key in ("style", "back", "frame")) or
            type(decision["confidence"]) not in (int, float) or not 0 <= decision["confidence"] <= 1 or
            not isinstance(decision["reason"], str)):
        raise ValueError("The local VLM did not return a valid chair choice")
    return decision, [row.frame for row in chosen]


def remove_old_chairs(scene, base, layout, jobs, frames):
    removed = dict.fromkeys([item["name"] for item in jobs], 0)
    observations_by_chair = []
    scale = np.linalg.norm(layout.room_from_local[1])
    for job in jobs:
        rows = [(row, read_depth(frames[row.frame])) for row in job["train"]]
        observations_by_chair.append(rows)
    for group, part in zip(base.groups, base.parts):
        if group != "Original_scan_details":
            scene.add(part, group, True)
            continue
        local_centers = part.position[part.faces].mean(axis=1)
        centers = layout.points(local_centers)
        keep = np.ones(len(part.faces), dtype=bool)
        for job, rows in zip(jobs, observations_by_chair):
            center, size, _ = job["fit"]["pose"]
            lower = center - size * [.51, .50, .56] - [.015, 0, .075]
            upper = center + size * [.51, .50, .56] + [.015, .04, .080]
            lower[1] = layout.low[1] + .016
            ids = np.flatnonzero(keep & np.all((centers >= lower) & (centers <= upper), axis=1))
            seen = np.zeros(len(ids), dtype="u1")
            matches = np.zeros(len(ids), dtype="u1")
            for row, reference in rows:
                uv, depth = project(row.camera, local_centers[ids])
                x, y = np.rint(np.clip(uv, -12000, 12000)).astype("i4").T
                valid = np.flatnonzero((depth > 0) & (x >= 1) & (x < row.camera.width - 1) &
                                       (y >= 1) & (y < row.camera.height - 1))
                measured = reference[y[valid], x[valid]]
                consistent = (measured > 0) & (np.abs(measured - depth[valid]) * scale <= .095)
                support = valid[consistent]
                seen[support] += 1
                matches[support] += row.mask[y[support], x[support]]
            discard = ids[(matches >= 2) & (matches * 3 >= seen * 2)]
            removed[job["name"]] += len(discard)
            keep[discard] = False
        if keep.all():
            scene.add(part, group, True)
        elif keep.any():
            _scan_part(scene, part, part.faces[keep], part.image, group)
    return removed


def render_originals(base, jobs):
    originals = Renderer(base)
    try:
        return {row.frame: originals.render(row.camera) for job in jobs for row in job["check"][:2]}
    finally:
        originals.close()


def render_comparison(before_images, renderer, textures, jobs, frames, path, scale):
    sheets, answers, metrics = [], [], []
    for job in jobs:
        for row in job["check"][:2]:
            photo, crop = photo_crop(row, frames[row.frame])
            before, after = before_images[row.frame], renderer.render(row.camera, textures)
            mask = row.mask
            old_error, new_error = [float(np.abs(image[:, :, :3].astype("f4") - photo)[mask].mean())
                                    for image in (before, after)]
            actual = read_depth(frames[row.frame])
            predicted = renderer.read_depth(row.camera, only=(job["part_index"],))
            usable = mask & (actual > 0) & (predicted > 0)
            rendered_mask = predicted > 0
            iou = float(np.count_nonzero(mask & rendered_mask) / max(1, np.count_nonzero(mask | rendered_mask)))
            depth_error = float(np.median(np.abs(actual[usable] - predicted[usable])) * scale) if usable.sum() >= 200 else None
            metrics.append(dict(chair=job["name"], camera=row.frame, before=old_error, after=new_error,
                                median_depth_error_m=depth_error, rendered_silhouette_iou=iou))
            sheets.append((row.camera.member, photo[crop], before[crop][:, :, :3], after[crop][:, :, :3]))
    sheet = Image.new("RGB", (960, 26 + 246 * len(sheets)), (29, 30, 32))
    draw = ImageDraw.Draw(sheet)
    for column, title in enumerate(("Photo", "ASI scan", "Pilot chair")):
        draw.text((8 + column * 320, 6), title, fill="white")
    for index, (name, *panels) in enumerate(sheets):
        draw.text((8, 26 + index * 246), Path(name).name, fill="white")
        review_strip = Image.new("RGB", (750, 272), (29, 30, 32))
        review_labels = ImageDraw.Draw(review_strip)
        for column, panel in enumerate(panels):
            image = Image.fromarray(panel)
            image.thumbnail((310, 220), Image.Resampling.LANCZOS)
            sheet.paste(image, (column * 320, 44 + index * 246))
            image.thumbnail((246, 244), Image.Resampling.LANCZOS)
            review_strip.paste(image, (column * 250, 20))
            review_labels.text((5 + column * 250, 4), ("Photo", "Original", "Rebuilt")[column], fill="white")
        if index in (0, len(sheets) - 1):
            answers.append(_jpeg(np.asarray(review_strip)))
    sheet.save(path, quality=94)
    return metrics, answers


def run(args, inputs):
    manifest, baseline, frames, mesh, photos = inputs
    args.photos = photos
    if fingerprint(mesh) != manifest["mesh_sha256"] or fingerprint(args.photos) != manifest["archive_sha256"]:
        raise ValueError("The mesh and photos must match ASI's calibrated camera manifest")
    cameras = [Camera.from_json(row) for row in manifest["cameras"]]
    input_room, base = Room(mesh), Room(BASE, grouped=True)
    if not all(np.allclose(a, b) for a, b in zip(world_transform(input_room), world_transform(base))):
        raise ValueError("The architecture scene and calibrated input use different coordinate systems")
    layout = fit_layout(input_room, cameras)
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "pilot_report.json"
    report = dict(scope=SCOPE, state="identifying_chairs", requested_count=args.count, source=str(BASE),
                  model=args.model, result=None, geometry_source="image_to_3d" if args.generated else "procedural")
    atomic_json(report_path, report)
    chairs = find_row(cameras, frames, layout, args.count)
    print(f"ASI: {len(chairs)} chairs with independently observed silhouettes", flush=True)
    model = LocalOllama(args.model)
    if args.generated:
        from asi_generated_asset import (HUNYUAN_MODEL, choose_views, export_generated_chair,
                                         fit_generated, generate_mesh, texture_geometry)

        try:
            views, decision = choose_views(model, chairs, frames, layout)
        finally:
            model.unload()
        report.update(state="generating", photo_selection=decision, generator=HUNYUAN_MODEL)
        atomic_json(report_path, report)
        vertices, faces, color, asset = generate_mesh(args, cameras, views)
        report.update(state="fitting", generated_shape=str(asset))
        atomic_json(report_path, report)
        normalized, fitted = fit_generated(vertices, faces, chairs, layout)
        report["selected_geometry"] = HUNYUAN_MODEL
        selected = "photographed_asset"
        geometry, prior = texture_geometry(normalized, faces, color)
        output_asset = args.output / "chair_generated.glb"
        prior_path = asset.with_name("chair_base_color.jpg")
        prior.save(prior_path, quality=94)
        export_generated_chair(geometry, fitted[0]["pose"][1], prior_path, output_asset)
        report["generated_asset_glb"] = output_asset.name
    else:
        from asi_chair_asset import STYLES, chair_components, fit_row, prepare_asset

        try:
            decision, seen = choose_style(model, chairs, frames)
        finally:
            model.unload()
        report.update(state="fitting", vlm_classification=decision, vlm_photo_indices=seen)
        atomic_json(report_path, report)
        print(f'VLM observed base: {decision["style"]}; now fitting the three candidate geometries', flush=True)
        fits = {style: fit_row(chair_components(style), chairs, layout) for style in STYLES}
        training = {style: float(np.mean([item["training_iou"] for item in rows])) for style, rows in fits.items()}
        strength = .040 * decision["confidence"] if decision["confidence"] >= .55 else 0.
        selected = max(STYLES, key=lambda style: training[style] + strength * (style == decision["style"]))
        fitted = fits[selected]
        report.update(selected_geometry=selected, candidate_training_iou=training)
    jobs = []
    report["chair_fits"] = []
    for chair, fit in zip(chairs, fitted):
        center, size, yaw = fit["pose"]
        accepted = fit["training_iou"] >= .46 and fit["check_iou"] >= .42
        report["chair_fits"].append(dict(chair=chair["name"], center_m=center.tolist(), size_m=size.tolist(),
            yaw_deg=float(np.degrees(yaw)), training_iou=fit["training_iou"], heldout_iou=fit["check_iou"],
            training_frames=[row.frame for row in chair["train"]], heldout_frames=[row.frame for row in chair["check"]],
            accepted_fit=accepted))
        if accepted:
            jobs.append(dict(chair, fit=fit))
    if not jobs:
        report.update(state="no_fit_passed", seconds=round(time.perf_counter() - started, 1))
        atomic_json(report_path, report)
        print("No silhouette fit passed. See pilot_report.json", flush=True)
        return

    scene = Scene(base.extent, original=dict(base.original))
    doc = base.document
    for original in doc["materials"]:
        material = original["pbrMetallicRoughness"]
        key = doc["textures"][material["baseColorTexture"]["index"]]["source"]
        scene.roughness[key] = material.get("roughnessFactor", 1.)
    scene.evidence.update({node["name"]: node.get("extras", {}) for node in doc["nodes"]})
    removed = remove_old_chairs(scene, base, layout, jobs, frames)
    if any(count < 40 for count in removed.values()) or sum(removed.values()) > 50_000:
        report.update(state="unsafe_scan_replacement", removed_triangles=removed)
        atomic_json(report_path, report)
        print("The target scan fragments could not be isolated safely. See pilot_report.json", flush=True)
        return
    master = max(jobs, key=lambda job: job["fit"]["training_iou"])
    if not args.generated:
        geometry, prior = prepare_asset(chair_components(selected), decision["back"], decision["frame"], 1024)
    material = max(scene.original) + 1
    scene.original[material], scene.roughness[material] = prior, .69
    for job in jobs:
        position, normal, uv, faces = place(geometry, *job["fit"]["pose"])
        job["part_index"] = len(scene.parts)
        if job is master:
            target = job["part_index"]
        scene.add(Primitive(layout.local(position).astype("f4"), layout.normal_to_local(normal).astype("f4"),
                            uv.astype("f4"), faces.astype("u4"), material, ()), job["name"], False)
        scene.evidence[job["name"]] = dict(method="image_to_3d" if args.generated else "procedural_chair_fitted_to_photos",
            family=selected,
            shared_shape=master["name"], unseen_surfaces="inferred", removed_scan_faces=removed[job["name"]])

    report.update(state="baking", removed_triangles=removed)
    atomic_json(report_path, report)
    folder = args.output / "work" / str(time.time_ns())
    folder.mkdir(parents=True)
    lookup = {row.camera.identifier: row for row in master["train"]}
    measurements = json.loads((baseline / "analysis.json").read_bytes())
    sources = [dict(index=row.frame, gain=measurements[row.frame]["gain"], weight=.7 + row.score * .3)
               for row in master["train"]]

    def mask_photo(camera, photo):
        masked = cv2.erode(lookup[camera.identifier].mask.astype("u1"), np.ones((5, 5), "u1"))
        keep = cv2.resize(masked, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)
        return np.dstack((photo, keep * 255))

    before_images = render_originals(base, jobs)
    renderer = Renderer(scene)
    textures = {}
    try:
        originals = _save_original_atlases(base, folder / "source")
        images, texture_stats = bake(renderer, cameras, sources, args, folder, 1024, [target], prepare=mask_photo)
        originals[material] = images[target]
        for key in {part.image for part in scene.parts}:
            with Image.open(originals[key]) as photo:
                textures[key] = renderer.texture(photo.convert("RGB"))
        metrics, proof = render_comparison(before_images, renderer, [textures[p.image] for p in scene.parts],
                                           jobs, frames, args.output / "comparison.jpg",
                                           np.linalg.norm(layout.room_from_local[1]))
    finally:
        for texture in textures.values():
            texture.release()
        renderer.close()

    report.update(state="visual_check", photo_metrics=metrics, atlas=texture_stats[target])
    atomic_json(report_path, report)
    try:
        try:
            verdict = model.chat("Each strip shows the real held-out photo on the left, original scan in the "
                "middle and rebuilt chair on the right. Judge only the central target chair. Consider outline, "
                "seat and back proportions, frame and color. Choose the more faithful chair across the strips, "
                "or uncertain if compromised. Return the specified JSON.", proof, JUDGE_SCHEMA)
            if (not isinstance(verdict, dict) or set(verdict) != set(JUDGE_SCHEMA["required"]) or
                    verdict["choice"] not in ("original", "rebuilt", "uncertain") or
                    not isinstance(verdict["reason"], str)):
                raise ValueError("The local VLM did not return a valid visual check")
        finally:
            model.unload()
    except (KeyError, ValueError, RuntimeError) as error:
        verdict = dict(choice="uncertain", error=str(error))
    ratio = float(np.mean([row["after"] for row in metrics]) / max(1, np.mean([row["before"] for row in metrics])))
    depth_errors = [row["median_depth_error_m"] for row in metrics if row["median_depth_error_m"] is not None]
    exact_iou = float(np.median([row["rendered_silhouette_iou"] for row in metrics]))
    passed = bool(ratio <= 1.07 and verdict["choice"] == "rebuilt" and exact_iou >= .42 and len(depth_errors) >= len(jobs)
                  and np.median(depth_errors) <= .19)
    destination = args.output / ("asi_pilot.glb" if passed else "asi_pilot_candidate.glb")
    transform = {key: value for key, value in base.document["nodes"][0].items()
                 if key in ("translation", "rotation", "scale", "matrix")}
    write_glb(scene, transform, originals, destination, lit=False)
    if args.generated:
        export_generated_chair(geometry, master["fit"]["pose"][1], originals[material], output_asset)
    report.update(state="completed", result=destination.name, rebuilt_chairs=[job["name"] for job in jobs],
                  vlm_comparison=verdict, photometric_error_ratio=ratio, passed_review=passed,
                  seconds=round(time.perf_counter() - started, 1))
    atomic_json(report_path, report)
    print(f"ASI pilot ready: {destination}", flush=True)


def main():
    from asi_generated_asset import HUNYUAN_PYTHON, generation_weights
    from meshroom_queue import BLENDER, BLENDER_ALTERNATE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check local inputs and dependencies without inference")
    parser.add_argument("--count", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--model", default="qwen2.5vl:32b")
    parser.add_argument("--generated", action="store_true", help="generate the shape from photos using local Hunyuan3D")
    parser.add_argument("--hunyuan-python", type=Path, default=HUNYUAN_PYTHON)
    parser.add_argument("--blender", type=Path, default=BLENDER if BLENDER.is_file() else BLENDER_ALTERNATE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = (args.output or ROOT / "output" / ("asi-pilot-generated" if args.generated else "asi-pilot")).resolve()
    args.photo_width, args.prefetch, args.strength = 2048, 3, .87
    try:
        import xatlas
        inputs = load_inputs()
        if args.generated:
            if not args.hunyuan_python.is_file():
                raise ValueError(f"Hunyuan3D Python environment is missing: {args.hunyuan_python}")
            if not args.blender.is_file():
                raise ValueError(f"Blender executable is missing: {args.blender}")
            weights = generation_weights()
            print(f"Hunyuan3D cache ready ({weights.stat().st_size / 1e9:.2f} GB)", flush=True)
        print(f"ASI ready: {len(inputs[0]['cameras'])} cameras and {len(inputs[2])} complete evidence frames", flush=True)
        if not args.check:
            args.output.mkdir(parents=True, exist_ok=True)
            with run_lock(args.output):
                run(args, inputs)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.CalledProcessError) as error:
        print(f"ASI pilot: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
