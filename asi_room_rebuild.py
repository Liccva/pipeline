"""Rebuild ASI from measured architecture and photo-generated objects only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

from architecture_repair import measure_architecture, source_cache
from architecture_texture import complete_texture, mask_architecture, recover_floor_targets
from asi_generated_asset import FACE_BUDGET, HUNYUAN_MODEL, HUNYUAN_PYTHON, clean_mesh, generation_weights, texture_geometry
from asi_room_objects import (BUILTIN_LABELS, condition_object, fit_object, gather_instances,
                              inventory, montage, pose_points, write_crops)
from asi_room_textures import add_photo_backdrops, fill_object_charts, object_photo
from cameras import Camera, fingerprint
from gpu import Renderer
from mesh import Primitive, Room
from meshroom_queue import BLENDER, BLENDER_ALTERNATE
from pipeline import ROOT, analyze, atomic_json, available_gpu_memory, bake, run_lock
from repair_vlm import LocalOllama
from structure_layout import fit_layout
from structure_quality import evaluate_scene
from structure_scene import Scene, build_shell, place, write_glb
from structure_vision import LABELS, OPENINGS
from structured_pipeline import DEFAULT_VISION, photometric_rows, prepare_inputs


ASI = ROOT / "output/repair-queue/asi"
ASI_INPUT = ASI / "input"
ASI_DEPTH = ROOT / "output/meshroom-asi/MeshroomCache"
MODULES = ("asi_room_rebuild.py", "asi_room_objects.py", "asi_room_textures.py", "asi_generated_asset.py",
           "asi_generated_decimate.py", "structure_vision.py", "structure_generation.py", "architecture_repair.py",
           "architecture_texture.py", "structure_scene.py", "structure_layout.py", "gpu.py", "pipeline.py")
ROOM_REVIEW = dict(type="object", additionalProperties=False, required=["summary", "missing_or_wrong"],
                   properties=dict(summary=dict(type="string", maxLength=180), missing_or_wrong=dict(
                   type="array", maxItems=6, items=dict(type="string", maxLength=70))))


def say(value):
    print(value, flush=True)


def read_inputs(args):
    manifest = json.loads(args.cameras.read_bytes())
    if (manifest.get("schema") != 1 or fingerprint(args.mesh) != manifest["mesh_sha256"] or
            fingerprint(args.photos) != manifest["archive_sha256"]):
        raise ValueError("The supplied GLB, ZIP and calibrated camera manifest must describe the same capture")
    cameras = [Camera.from_json(row) for row in manifest["cameras"]]
    if len(cameras) < 20:
        raise ValueError("A complete room needs at least 20 calibrated photographs for fitting and independent checks")
    baseline, holdout = None, None
    previous = ASI / "result/repair_report.json"
    if (args.cameras.resolve() == (ASI_INPUT / "cameras.json").resolve() and previous.is_file()):
        holdout = json.loads(previous.read_bytes())["global_holdout"]
        try:
            baseline = source_cache(ASI, holdout)
        except ValueError:
            pass
    if holdout is None:
        holdout = np.linspace(2, len(cameras) - 3, min(16, len(cameras) // 5), dtype=int).tolist()
    for executable in (args.vision_python, args.hunyuan_python, args.blender):
        if not executable.is_file():
            raise ValueError(f"Required local executable is missing: {executable}")
    generation_weights()
    return manifest, cameras, holdout, baseline


def ensure_reference_frames(args, room, cameras, source_baseline, holdout, work):
    baseline = source_baseline or work / "baseline"
    baseline.mkdir(exist_ok=True)
    if source_baseline is None:
        renderer = Renderer(room)
        try:
            analysis = analyze(renderer, cameras, args.photos, baseline, holdout)
        finally:
            renderer.close()
    else:
        analysis = json.loads((baseline / "analysis.json").read_bytes())
    metrics = photometric_rows(analysis, set(holdout), cameras)
    evidence = work / "observations"
    evidence.mkdir(exist_ok=True)
    sources = baseline / "observations"
    expected = {}
    missing = []
    for row in metrics:
        i = row["index"]
        name = f"view-{i:03d}"
        paths = dict(photo=evidence / f"{name}.png", depth=evidence / f"{name}-depth.npz",
                     meshroom=evidence / f"{name}-meshroom.json", masks=evidence / f"{name}-masks.npz")
        for key in ("photo", "depth", "meshroom"):
            target = paths[key]
            source = sources / target.name
            if target.is_file() or not source.is_file():
                continue
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        if any(not paths[k].is_file() for k in ("photo", "depth", "meshroom")):
            missing.append(i)
        expected[i] = dict({k: str(v) for k, v in paths.items()}, prior=None, mask_enabled=True)
    if missing:
        # Prepare a missing frame as a single consistent resolution, independently of reused frames.
        for i in missing:
            for key in ("photo", "depth", "meshroom", "masks"):
                Path(expected[i][key]).unlink(missing_ok=True)
        prepare_inputs(args, room, cameras, missing, set(holdout), evidence)
    return baseline, expected, metrics


def only_wanted(items, maximum):
    if maximum is None:
        return items, []
    chosen, overflow = items[:maximum], items[maximum:]
    return chosen, [dict(key=item.key, label=item.kind, state="omitted_by_object_limit") for item in overflow]


def detector_fallback(baseline):
    counts = {}
    for path in (baseline / "observations").glob("view-*-masks.npz"):
        with np.load(path, allow_pickle=False) as raw:
            labels = raw["labels"]
        for label in set(labels.tolist()) - OPENINGS - {"Person"}:
            name = label.lower()
            counts[name] = counts.get(name, 0) + 1
    prompts = {kind.lower(): prompt for prompt, kind in LABELS.items()}
    return {prompts.get(name, name): name for name, count in counts.items() if count >= 4}


def collect_inventory(args, baseline, work, cameras, layout, frames):
    path = work / "inventory.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    model = LocalOllama(args.model)
    try:
        say(f"Reading the room photographs with local {model.model}")
        record = inventory(model, frames, cameras, layout)
    finally:
        model.unload()
    observed_labels = detector_fallback(baseline)
    if not record["labels"]:
        record["labels"] = observed_labels
        record["source"] = "previous_photo_detections"
    else:
        record["source"] = "local_vlm"
        record["labels"].update({prompt: kind for prompt, kind in observed_labels.items() if prompt not in record["labels"]})
        record["additional_prompts_from_cached_photo_masks"] = list(observed_labels)
    if not record["labels"]:
        raise ValueError("No furniture inventory could be obtained from the photographs")
    atomic_json(path, record)
    return record


def detect(args, work, frames, labels):
    if all(Path(frame["masks"]).is_file() for frame in frames.values()):
        say("Reusing per-image masks")
        return
    request = work / "detect.json"
    atomic_json(request, dict(frames=list(frames.values()), labels={**labels, **BUILTIN_LABELS}))
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
    subprocess.run([str(args.vision_python), "-u", str(ROOT / "structure_vision.py"), str(request)],
                   env=environment, check=True)


def prepare_generation(args, items, frames, cameras, layout, folder, records):
    result = []
    model = None
    maps = {}
    try:
        for item in items:
            target = folder / item.key
            target.mkdir(parents=True, exist_ok=True)
            choice_file = target / "view_selection.json"
            if choice_file.is_file():
                choice = json.loads(choice_file.read_bytes())
            else:
                model = model or LocalOllama(args.model)
                choice = condition_object(model, item, frames, layout)
                atomic_json(choice_file, choice)
            records[item.key].update(photo_selection=choice, state="preparing_generation")
            if not choice["views"]:
                records[item.key]["state"] = "mixed_or_unverified_masks"
                continue
            images, color = write_crops(item, {key: int(index) for key, index in choice["views"].items()},
                                        target, cameras, args.photos, maps)
            result.append(dict(item=item, images=images, color=color, folder=target, attempt=1,
                               asset=target / "shape.npz", conditioning=choice["views"]))
            say(f'{item.key} {item.kind}: {len(images)} conditioning views')
    finally:
        if model is not None:
            model.unload()
    return result


def generate(args, jobs, request):
    remaining = [job for job in jobs if not job["asset"].is_file()]
    if not remaining:
        return
    say(f"Generating {len(remaining)} new object meshes with {HUNYUAN_MODEL}")
    atomic_json(request, [dict(name=f'{job["item"].key} {job["item"].kind}', images=job["images"],
                               asset=str(job["asset"])) for job in remaining])
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
    subprocess.run([str(args.hunyuan_python), "-u", str(ROOT / "structure_generation.py"), str(request)],
                   check=True, env=environment)


def retry_jobs(args, failures, cameras, layout):
    jobs = []
    for job in failures:
        item = job["item"]
        front = int(job["conditioning"]["front"])
        rows = {row.frame: row for row in item.train}
        direction = layout.points(rows[front].camera.center) - item.center
        direction /= max(np.linalg.norm(direction), .001)
        alternatives = []
        for row in item.train:
            if row.frame in {int(index) for index in job["conditioning"].values()}:
                continue
            angle = layout.points(row.camera.center) - item.center
            facing = angle @ direction / max(np.linalg.norm(angle), .001)
            if facing >= .45:
                alternatives.append((row.score * np.log1p(row.mask.sum()) * max(.50, facing), row.frame))
        if not alternatives:
            continue
        # Retry a different genuine photograph when the initial generated surface failed.
        views = {"front": max(alternatives)[1]}
        folder = job["folder"] / "retry"
        folder.mkdir(exist_ok=True)
        images, color = write_crops(item, views, folder, cameras, args.photos, {})
        jobs.append(dict(job, images=images, color=color, folder=folder, attempt=2,
                         conditioning=views, asset=folder / "shape.npz"))
    return jobs


def open_generated(args, job):
    source = job["asset"]
    with np.load(source, allow_pickle=False) as stored:
        count = len(stored["faces"])
    asset = source
    if count > FACE_BUDGET:
        asset = source.with_name("simplified.npz")
        if not asset.is_file():
            subprocess.run([str(args.blender), "--background", "--factory-startup", "--python-exit-code", "13",
                            "--python", str(ROOT / "asi_generated_decimate.py"), "--", str(source), str(asset),
                            str(FACE_BUDGET)], check=True)
    with np.load(asset, allow_pickle=False) as stored:
        return clean_mesh(stored["vertices"], stored["faces"])


def measure_object(renderer, item, vertices, faces, frames, scale):
    results = []
    for row in item.check:
        z = renderer.part_depth(row.camera, vertices, faces)
        mask = row.mask
        shown = z > 0
        iou = np.count_nonzero(shown & mask) / max(1, np.count_nonzero(shown | mask))
        with np.load(frames[row.frame]["depth"], allow_pickle=False) as raw:
            observed = cv2.resize(raw["depth"].astype("f4"), (row.camera.width, row.camera.height),
                                  interpolation=cv2.INTER_NEAREST)
        both = shown & mask & (observed > 0) & np.isfinite(observed)
        diff = float(np.median(np.abs(observed[both] - z[both])) * scale) if both.sum() >= 35 else None
        results.append(dict(frame=row.frame, silhouette_iou=float(iou), median_depth_error_m=diff))
    return results


def fit_batch(args, jobs, frames, layout, room, records):
    accepted, failed = [], []
    renderer = Renderer(Scene(room.extent))
    scale = np.linalg.norm(layout.room_from_local[1])
    try:
        for job in jobs:
            item = job["item"]
            check = records[item.key]
            mark = dict(attempt=job["attempt"], conditioning=job["conditioning"])
            check.setdefault("attempts", []).append(mark)
            try:
                if not job["asset"].is_file():
                    detail = job["asset"].with_suffix(".error.txt")
                    raise ValueError(detail.read_text(encoding="utf-8") if detail.is_file() else "no mesh returned")
                vertices, faces = open_generated(args, job)
                fit = fit_object(vertices, faces, item, layout)
                if fit is None:
                    raise ValueError("no compatible measured pose")
                placed = layout.local(pose_points(fit["normalized"], fit["pose"]))
                measured = measure_object(renderer, item, placed, faces, frames, scale)
                iou = float(np.median([row["silhouette_iou"] for row in measured]))
                depths = [row["median_depth_error_m"] for row in measured if row["median_depth_error_m"] is not None]
                depth = float(np.median(depths)) if depths else None
                size = fit["pose"][1]
                limit = float(np.clip(.26 * size.max(), .125, .32))
                accepted_shape = bool(fit["inside_room"] and fit["training_iou"] >= .39 and iou >= .34 and
                                       depth is not None and len(depths) >= 2 and depth <= limit and
                                       fit["scan_gap_m"] <= max(.17, limit))
                mark.update({key: value for key, value in fit.items() if key not in ("pose", "normalized")})
                mark.update(inside_iou=iou, depth_error_m=depth, views=measured, accepted=accepted_shape)
                if accepted_shape:
                    accepted.append(dict(job, fit=fit, faces=faces))
                    check.update(state="generated_accepted", accepted_attempt=job["attempt"],
                                 center_m=fit["pose"][0].tolist(), size_m=size.tolist())
                else:
                    check["state"] = "generated_fit_rejected"
                    failed.append(job)
                say(f"{item.key} {item.kind}: hold-out IoU {iou:.3f}, {check['state']}")
            except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
                mark.update(accepted=False, error=str(error))
                check["state"] = "generation_or_fit_failed"
                failed.append(job)
                say(f"{item.key} {item.kind}: {error}")
    finally:
        renderer.close()
    return accepted, failed


def build_new_scene(room, layout, openings, cameras, rows, jobs, args):
    scene = build_shell(layout, openings, room.extent, args.shell_atlas)
    planes = list(range(len(scene.parts)))
    panes = add_photo_backdrops(scene, layout, openings, cameras, rows, 1024)
    indices = {}
    for job in jobs:
        fit, item = job["fit"], job["item"]
        geometry, prior = texture_geometry(fit["normalized"], job["faces"], job["color"], args.object_atlas)
        position, normal, uv, faces = place(geometry, *fit["pose"])
        key = max(scene.original) + 1
        scene.original[key] = prior
        scene.roughness[key] = .76
        name = f"{item.key} {item.kind}"
        indices[item.key] = len(scene.parts)
        scene.add(Primitive(layout.local(position).astype("f4"), layout.normal_to_local(normal).astype("f4"),
                            uv.astype("f4"), faces.astype("u4"), key, ()), name, False)
        scene.evidence[name] = dict(method="image_to_3d", generator=HUNYUAN_MODEL, texture_source="masked_input_photos",
                                    photo_views=job["conditioning"], unseen_geometry="generated")
    if any(scene.trusted_colors) or len(scene.parts) != len(planes) + len(panes) + len(jobs):
        raise RuntimeError("Scene provenance check failed")
    return scene, planes, panes, indices


def texture_scene(args, work, scene, source, layout, cameras, photo_rows, frames, holdout, planes, panes, jobs, indices,
                  baseline, foreground, report):
    people = {cameras[index].identifier: Path(frame["masks"]) for index, frame in frames.items()}
    markers = recover_floor_targets(layout, cameras, people, set(holdout))
    free = available_gpu_memory()
    budget = max(1100, int(free * .58) - 750) if free else 1500
    scale = np.linalg.norm(layout.room_from_local[1])
    renderer = Renderer(scene, reference_parts=source.parts, source_tolerance=.105 / scale)
    paths, atlases, textures = {}, {}, {}
    stamp = hashlib.sha256(json.dumps([(scene.groups[i], p.position.shape, len(p.faces),
                hashlib.sha256(p.position.tobytes()).hexdigest()) for i, p in enumerate(scene.parts)]).encode()).hexdigest()[:12]
    folder = work / f"textures-{stamp}"
    folder.mkdir(exist_ok=True)
    shell_mask = lambda camera, photo: mask_architecture(camera, photo, people, markers, foreground)
    try:
        def collect(images, stats):
            paths.update({scene.parts[index].image: path for index, path in images.items()})
            atlases.update({scene.groups[index]: value for index, value in stats.items()})

        collect(*bake(renderer, cameras, photo_rows, args, folder, budget, indices=planes, prepare=shell_mask,
                      finish=lambda index, pixels: complete_texture(pixels, scene.groups[index].split("_")[0],
                                                                      layout, scene.parts[index], markers)))
        for index, sources in panes:
            collect(*bake(renderer, cameras, sources, args, folder, budget, indices=[index],
                          prepare=shell_mask, finish=lambda _, pixels: fill_object_charts(pixels)))
        renderer.project["symmetric_source_depth"] = True
        renderer.project["source_tolerance"] = .19 / scale
        weights = {row["index"]: row for row in photo_rows}
        for job in jobs:
            item = job["item"]
            index = indices[item.key]
            training = {cameras[row.frame].identifier: row for row in item.train if row.frame in weights}
            selected = [weights[row.frame] for row in item.train if row.frame in weights]
            if not selected:
                raise ValueError(f"No independent texture views for {item.key}")
            say(f"Projecting texture for {item.key}: {len(selected)} accepted photo masks")
            collect(*bake(renderer, cameras, selected, args, folder, budget, indices=[index],
                          prepare=lambda camera, photo: object_photo(camera, photo, training),
                          finish=lambda _, pixels: fill_object_charts(pixels)))
        from PIL import Image
        for key, path in paths.items():
            with Image.open(path) as image:
                textures[key] = renderer.texture(image.convert("RGB"))
        metrics, validation, samples = evaluate_scene(baseline, renderer, cameras, args.photos,
            [textures[part.image] for part in scene.parts], holdout, args.output / "comparison.jpg")
        report.update(textures=atlases, heldout_metrics=metrics, heldout_views=validation, removed_markers=len(markers))
        return paths, samples
    finally:
        for value in textures.values():
            value.release()
        renderer.close()


def review_room(args, samples):
    model = None
    try:
        model = LocalOllama(args.model)
        images = [np.concatenate((sample[1], sample[3]), axis=1) for sample in samples[::max(1, len(samples) // 3)][:3]]
        review = model.chat("Each row has a real ASI photograph on the left and a new scene rendered from the same "
            "camera on the right. Identify missing items, incorrect shapes and visible texture artifacts. The scene "
            "contains only newly reconstructed geometry. Return an honest short summary and a list of the most visible issues.",
            [montage(images)], ROOM_REVIEW)
        if not isinstance(review, dict) or not isinstance(review.get("summary"), str) or not isinstance(review.get("missing_or_wrong"), list):
            raise ValueError("Invalid local visual review")
        return review
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        return dict(error=str(error))
    finally:
        if model is not None:
            try:
                model.unload()
            except RuntimeError:
                pass


def run(args, inputs):
    manifest, cameras, holdout, cached = inputs
    source = Room(args.mesh)
    layout = fit_layout(source, cameras)
    key_material = (manifest["mesh_sha256"], manifest["archive_sha256"], args.model, holdout,
                    args.photo_width, args.vision_width, args.shell_atlas, args.object_atlas,
                    [fingerprint(ROOT / name) for name in MODULES])
    key = hashlib.sha256(json.dumps(key_material).encode()).hexdigest()[:16]
    work = args.output / "work" / key
    work.mkdir(parents=True, exist_ok=True)
    report_file = args.output / "room_rebuild_report.json"
    started = time.perf_counter()
    report = dict(state="preparing_photos", source_mesh=str(args.mesh), photos=str(args.photos),
                  cameras=str(args.cameras), generator=HUNYUAN_MODEL, vlm=args.model, holdout=holdout,
                  source_triangles_in_export=0, output=None)
    atomic_json(report_file, report)
    baseline, frames, photo_rows = ensure_reference_frames(args, source, cameras, cached, holdout, work)
    record = collect_inventory(args, baseline, work, cameras, layout, frames)
    report.update(state="segmenting", inventory=record)
    atomic_json(report_file, report)
    detect(args, work, frames, record["labels"])
    report["state"] = "measuring_architecture_and_objects"
    atomic_json(report_file, report)
    architecture_path = work / "architecture.json"
    if architecture_path.is_file():
        architecture = json.loads(architecture_path.read_bytes())
    else:
        architecture, _ = measure_architecture(layout, cameras, work, set(holdout))
        atomic_json(architecture_path, architecture)
    openings = [opening for opening in architecture["openings"] if opening["accepted"]]
    items, unverified, skipped = gather_instances(layout, cameras, frames)
    items, overflow = only_wanted(items, args.max_objects)
    objects = {item.key: dict(label=item.kind, state="awaiting_generation", initial_center_m=item.center.tolist(),
        conditioning_frames=[row.frame for row in item.train], validation_frames=[row.frame for row in item.check])
        for item in items}
    report.update(objects=objects, discarded_tracks=unverified + overflow, rejected_projections=skipped,
                  architecture=architecture, state="choosing_object_views")
    atomic_json(report_file, report)
    say(f"Found {len(items)} distinct candidates with independent views")
    jobs = prepare_generation(args, items, frames, cameras, layout, work / "objects", objects)
    report["state"] = "generating_objects"
    atomic_json(report_file, report)
    generate(args, jobs, work / "generate.json")
    report["state"] = "fitting_objects"
    atomic_json(report_file, report)
    accepted, failures = fit_batch(args, jobs, frames, layout, source, objects)
    if args.attempts > 1 and failures:
        retries = retry_jobs(args, failures, cameras, layout)
        generate(args, retries, work / "retry.json")
        verified, _ = fit_batch(args, retries, frames, layout, source, objects)
        accepted.extend(verified)
    photo_rows = [row for row in photo_rows if np.all(layout.points(cameras[row["index"]].center) >= layout.low - .03)
                  and np.all(layout.points(cameras[row["index"]].center) <= layout.high + .03)]
    scene, planes, panes, indices = build_new_scene(source, layout, openings, cameras, photo_rows, accepted, args)
    report.update(state="baking", exported_parts=scene.evidence, generated_objects=len(accepted),
                  ready_geometry_triangles=sum(len(part.faces) for part in scene.parts))
    atomic_json(report_file, report)
    paths, samples = texture_scene(args, work, scene, source, layout, cameras, photo_rows, frames, holdout,
        planes, panes, accepted, indices, baseline, ("Person", *record["labels"].values()), report)
    report["state"] = "visual_review"
    atomic_json(report_file, report)
    report["vlm_review"] = review_room(args, samples)
    score = report["heldout_metrics"]
    quality = bool(len(accepted) > 0 and len(accepted) >= .55 * len(items) and
                   score["after"]["ssim"] >= score["before"]["ssim"] - .045 and
                   score["after"]["rgb_mae"] <= score["before"]["rgb_mae"] * 1.18)
    glb = args.output / ("asi_room_rebuilt.glb" if quality else "asi_room_rebuilt_candidate.glb")
    transform = {name: value for name, value in source.document["nodes"][0].items()
                 if name in {"translation", "rotation", "scale", "matrix"}}
    write_glb(scene, transform, paths, glb, lit=False)
    report.update(state="completed", output=glb.name, photo_gate=quality, elapsed_seconds=round(time.perf_counter() - started))
    atomic_json(report_file, report)
    say(f"Rebuilt ASI: {glb}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=ASI_INPUT / "room.glb")
    parser.add_argument("--photos", type=Path, default=ASI_INPUT / "photos.zip")
    parser.add_argument("--cameras", type=Path, default=ASI_INPUT / "cameras.json")
    parser.add_argument("--meshroom-cache", type=Path, default=ASI_DEPTH)
    parser.add_argument("--output", type=Path, default=ROOT / "output/asi-room-rebuilt")
    parser.add_argument("--model", default="qwen2.5vl:32b")
    parser.add_argument("--vision-python", type=Path, default=DEFAULT_VISION)
    parser.add_argument("--hunyuan-python", type=Path, default=HUNYUAN_PYTHON)
    parser.add_argument("--blender", type=Path, default=BLENDER if BLENDER.is_file() else BLENDER_ALTERNATE)
    parser.add_argument("--max-objects", type=int)
    parser.add_argument("--attempts", type=int, choices=(1, 2), default=2)
    parser.add_argument("--check", action="store_true", help="check local inputs and weights without running inference")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.max_objects is not None and args.max_objects < 1:
        parser.error("--max-objects must be positive")
    args.photo_width, args.vision_width = 4032, 1024
    args.shell_atlas, args.object_atlas = 4096, 1024
    args.prefetch, args.strength, args.no_depth_prior, args.no_vision = 6, .93, True, False
    try:
        import xatlas

        inputs = read_inputs(args)
        say(f"Ready: {len(inputs[1])} calibrated photographs, {len(inputs[2])} withheld views and local Hunyuan3D weights")
        if args.check:
            return
        args.output.mkdir(parents=True, exist_ok=True)
        with run_lock(args.output):
            run(args, inputs)
    except (KeyError, ValueError, RuntimeError, OSError, ImportError, subprocess.CalledProcessError) as error:
        print(f"ASI rebuild: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
