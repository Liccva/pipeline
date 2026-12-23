"""Review and repair small parts of the original scan with a local visual model."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

from cameras import Camera, fingerprint
from gpu import Renderer
from mesh import Room
from pipeline import (ROOT, analyze, atomic_json, available_gpu_memory, bake, evaluate,
                      run_lock)
from repair_geometry import WeldedScan, capture_views, complete_component, test_smoothing
from repair_vlm import (DETECTOR_LABEL, TEMPLATE_KIND, LocalOllama, build_view, confirm, diverse,
                        geometry_shading, prompt_request, replace_mask, review_view, vote)
from structure_layout import fit_layout
from structure_quality import fill_unseen, mask_photo
from structure_scene import Scene, write_glb
from structure_vision import associate
from structured_pipeline import (DEFAULT_MESHROOM, DEFAULT_VISION, cache_index, photometric_rows,
                                 prepare_inputs, vision_results)


def say(message):
    print(message, flush=True)


def geometry_hint(rows, layout):
    points = layout.points(np.concatenate([row.points for row in rows]))
    bounds = np.quantile(points, [.04, .96], axis=0)
    return np.round(bounds[1] - bounds[0], 3).tolist(), float(bounds[0, 1] - layout.low[1])


def choose_tracks(observations, layout):
    items = []
    totals = defaultdict(int)
    for track in associate(observations, layout):
        center = np.median(track.points(), axis=0)
        candidates = diverse(track.rows, center, maximum=9)
        if len(candidates) < 4:
            continue
        totals[track.kind] += 1
        name = f"{track.kind}_{totals[track.kind]:02d}"
        training = candidates[:-2]
        heldout = candidates[-2:]
        items.append(dict(name=name, kind=track.kind, review=training[:5], train=training, check=heldout,
                          available_views=len(track.rows), audit={}, prompts=[]))
    return items


def create_views(room, items, frames):
    renderer = Renderer(room)
    rendered = {}
    try:
        views = {}
        for item in items:
            for row in item["review"]:
                if row.frame not in rendered:
                    path = frames[row.frame]["photo"]
                    encoded = np.fromfile(path, "u1")
                    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Could not decode review image {path}")
                    rendered[row.frame] = (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), renderer.render(row.camera),
                                           geometry_shading(row.camera, renderer.read_depth(row.camera)))
                views[(item["name"], row.frame)] = build_view(row, *rendered[row.frame])
        return views
    finally:
        renderer.close()


def cached_model_review(vlm, item, views, layout, folder, revision=False):
    report = item["audit"]
    key = "refined_mask_review" if revision else "initial_review"
    artifact = folder / f"{item['name']}-{key}.json"
    if artifact.is_file():
        audit = json.loads(artifact.read_text(encoding="utf-8"))
        report[key] = audit
        return audit
    cameras = item["review"]
    dimensions, floor_height = geometry_hint(item["train"], layout)
    reviews, errors = [], []
    for row in cameras:
        view = views[(item["name"], row.frame)]
        try:
            result = review_view(vlm, view, DETECTOR_LABEL[item["kind"]], dimensions, floor_height)
        except (KeyError, ValueError, RuntimeError) as error:
            errors.append(dict(frame=row.frame, message=str(error)))
            continue
        reviews.append(dict(frame=row.frame, result=result))
    decision = vote([item["result"] for item in reviews]) if len(reviews) >= len(cameras) - 1 else None
    audit = dict(dimensions_m=dimensions, height_above_floor_m=floor_height, opinions=reviews,
                 errors=errors, decision=decision)
    if decision and decision["action"] in {"smooth_surface", "complete_part"}:
        try:
            confirmation = confirm(vlm, [views[(item["name"], row.frame)] for row in cameras[::-1]], decision)
            audit["confirmation"] = confirmation
            if (not confirmation["confirmed"] or confirmation["label"] != decision["label"]
                    or confirmation["action"] != decision["action"]):
                audit.update(decision=None, rejection="visual_verification_disagreed")
        except (KeyError, ValueError, RuntimeError) as error:
            errors.append(dict(stage="verification", message=str(error)))
            audit.update(decision=None, rejection="visual_verification_failed")
    report[key] = audit
    # Transport errors may be transient. Only cache complete model responses.
    if not errors:
        atomic_json(artifact, audit)
    return audit


def review_objects(room, items, frames, layout, args, folder, models):
    folder.mkdir(parents=True, exist_ok=True)
    if not items:
        return models.model
    views = create_views(room, items, frames)
    requests = []
    for item in items:
        name = item["name"]
        say(f"VLM review {name}: {len(item['review'])} viewpoints")
        audit = cached_model_review(models, item, views, layout, folder)
        decision = audit["decision"]
        item["decision"] = decision
        if decision is None:
            continue
        if decision["action"] == "refine_mask":
            kind = TEMPLATE_KIND.get(decision["label"])
            if kind is None:
                item["audit"]["rejection"] = "unsupported_refinement_class"
                continue
            for opinion in audit["opinions"]:
                result = opinion["result"]
                if not result["contains_other_objects"]:
                    continue
                frame = opinion["frame"]
                prompt = prompt_request(views[(name, frame)], result, frames[frame]["photo"], folder, name, kind)
                if prompt:
                    item["prompts"].append(prompt)
            if len(item["prompts"]) >= 2:
                requests.extend(item["prompts"])
    models.unload()
    del views
    if not requests:
        return models.model
    request = folder / "sam2-refinement.json"
    atomic_json(request, requests)
    say(f"SAM2 point-prompt refinement on {len(requests)} views")
    subprocess.run([str(args.vision_python), "-u", str(ROOT / "repair_vlm.py"), str(request)], check=True)
    revised = []
    for item in items:
        if len(item["prompts"]) < 2:
            continue
        prompt_map = {entry["frame"]: entry for entry in item["prompts"]}
        replacements = {}
        for row in item["review"]:
            if row.frame in prompt_map:
                value = replace_mask(prompt_map[row.frame], row)
                if value is not None:
                    replacements[row.frame] = value
        item["audit"]["masks_refined"] = sorted(replacements)
        if len(replacements) < 2:
            item["audit"]["rejection"] = "insufficient_confirmed_mask_revisions"
            continue
        target_kind = TEMPLATE_KIND[item["decision"]["label"]]
        if target_kind != item["kind"]:
            item["class_revised"] = True
            item["kind"] = target_kind
            item["train"] = list(replacements.values())
            item["review"] = list(replacements.values())
        else:
            item["train"] = [replacements.get(row.frame, row) for row in item["train"]]
            item["review"] = [replacements.get(row.frame, row) for row in item["review"]]
        revised.append(item)
    if revised:
        fixed = create_views(room, revised, frames)
        for item in revised:
            audit = cached_model_review(models, item, fixed, layout, folder, revision=True)
            item["decision"] = audit["decision"]
        models.unload()
    return models.model


def repair_objects(renderer, room, items, frames, layout):
    for item in items:
        previous = item["audit"].get("initial_review", {}).get("decision")
        current = item.get("decision")
        report = item["audit"]
        report.update(action="kept", object=item["name"], detected_class=DETECTOR_LABEL[item["kind"]],
                      visible_views=item["available_views"], holdout_frames=[row.frame for row in item["check"]])
        if current and current["action"] == "refine_mask" and previous and previous["action"] == "refine_mask":
            report.setdefault("rejection", "mixed_mask_unresolved")
    jobs = [item for item in items if item.get("decision") and item["decision"]["action"] in
            {"smooth_surface", "complete_part"} and item["decision"]["label"] in TEMPLATE_KIND and
            TEMPLATE_KIND[item["decision"]["label"]] == item["kind"]]
    mesh = WeldedScan(room.parts) if any(item["decision"]["action"] == "smooth_surface" for item in jobs) else None
    occupied = np.zeros(len(mesh.positions), bool) if mesh else None
    additions, volumes, atlas_faces = [], [], defaultdict(list)
    width_m = np.linalg.norm(layout.room_from_local[1])
    inverse_scale = 1. / width_m
    photos = {i: row["photo"] for i, row in frames.items()}
    for item in jobs:
        name, audit = item["name"], item["audit"]
        proposal = item["decision"]
        if proposal["action"] == "smooth_surface":
            samples = capture_views(renderer, item["check"], photos)
            points = np.concatenate([row.points for row in item["train"]])
            options = mesh.proposals(points, item["train"], inverse_scale, occupied)
            candidates = []
            for change, roughness in options:
                try:
                    mesh.update(change, room.parts, renderer)
                    passed, checks = test_smoothing(renderer, samples, inverse_scale)
                finally:
                    mesh.update(change, room.parts, renderer, reverse=True)
                candidates.append((passed, roughness, change, checks))
            audit["smoothing_candidates"] = [
                dict(passed=passed, roughness_reduction=roughness, views=checks)
                for passed, roughness, _, checks in candidates]
            safe = [option for option in candidates if option[0]]
            if not safe:
                audit["rejection"] = "surface_change_not_supported_on_holdout"
                continue
            _, gain, change, checks = max(safe, key=lambda option: option[1] +
                12 * np.mean([x["ssim_delta"] for x in option[3]]))
            for index, faces in mesh.update(change, room.parts, renderer).items():
                atlas_faces[index].append(faces)
            occupied[change.indices] = True
            audit.update(action="smoothed", moved_vertices=len(change.indices), roughness_reduction=gain,
                         largest_move_m=float(np.max(np.linalg.norm(change.after - change.before, axis=1)) * width_m))
            say(f"{name}: local surface smoothing accepted")
        else:
            if item.get("class_revised"):
                audit["rejection"] = "independent_masks_do_not_validate_the_revised_class"
                continue
            found, failures = complete_component(renderer, item["train"], item["check"], item["kind"],
                                                   layout, proposal["component"], volumes)
            audit["rejected_components"] = failures
            for i, patch in enumerate(found, 1):
                patch.update(name=f"{name}_{proposal['component']}_{i}", kind=item["kind"], item=item)
                additions.append(patch)
            if found:
                audit.update(action="component_added", added_pieces=[patch["name"] for patch in found],
                             completed_geometry_inferred=True)
                say(f"{name}: {len(found)} component(s) accepted")
            else:
                audit["rejection"] = "missing_part_lacks_measured_support"
    return {index: np.unique(np.concatenate(faces)) for index, faces in atlas_faces.items()}, additions


def _scene(room, additions, layout, size):
    scene = Scene(room.extent)
    scene.original.update(room.original)
    for part in room.parts:
        scene.roughness[part.image] = .82
        scene.add(part, "Original_scan", True)
    scene.evidence["Original_scan"] = dict(method="original_photogrammetry_with_local_repairs")
    for patch in additions:
        position, normals, uv, faces = patch["geometry"]
        # The geometry validator returns local coordinates. Scene.add_surface
        # expects metric Manhattan coordinates.
        position = layout.points(position)
        normals = normals @ np.linalg.inv(layout.room_from_local)
        normal_scale = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        scene.add_surface(patch["name"], patch["kind"], (position, normals / normal_scale, uv, faces),
                          layout, size, dict(method="locally_completed_part", **patch["qc"]))
        patch["part_index"] = len(scene.parts) - 1
    return scene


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


def _write_scan_copy(source, destination):
    temporary = destination.with_suffix(".partial")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def textures_and_quality(room, layout, atlas_faces, additions, cameras, photo_rows, frames, holdout, args, cache):
    scene = _scene(room, additions, layout, args.patch_texture_size)
    original_atlases = _save_original_atlases(room, cache / "images")
    atlas_paths = original_atlases.copy()
    renderer = Renderer(scene, atlas_faces=atlas_faces)
    free = available_gpu_memory()
    budget = args.atlas_budget_mib or max(900, int(free * .58) - 700)
    quality = {"smoothed_atlases": {}, "patch_atlases": {}}
    try:
        people = {cameras[i].identifier: Path(row["masks"]) for i, row in frames.items()}
        if atlas_faces:
            target = cache / "rebake-original"
            target.mkdir(parents=True, exist_ok=True)
            images, metadata = bake(renderer, cameras, photo_rows, args, target, budget, indices=sorted(atlas_faces),
                        prepare=lambda camera, photo: mask_photo(camera, photo, people),
                        preserve_padding=atlas_faces)
            atlas_paths.update({scene.parts[i].image: path for i, path in images.items()})
            quality["smoothed_atlases"] = metadata
        for patch in additions:
            source_indices = set(patch["source_frames"])
            row_masks = {cameras[row.frame].identifier: row.mask for row in patch["item"]["train"]}
            sources = [row for row in photo_rows if row["index"] in source_indices]
            target = cache / "rebake-parts" / patch["name"]
            target.mkdir(parents=True, exist_ok=True)
            def view_mask(camera, photo):
                photo = mask_photo(camera, photo, people).copy()
                pixels = cv2.resize(row_masks[camera.identifier].astype("u1"),
                                    (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)
                photo[pixels == 0] = 0
                return photo
            images, metadata = bake(renderer, cameras, sources, args, target, budget,
                        indices=[patch["part_index"]], prepare=view_mask,
                        finish=lambda index, pixels: fill_unseen(pixels, patch["kind"]))
            atlas_paths.update({scene.parts[i].image: path for i, path in images.items()})
            quality["patch_atlases"][patch["name"]] = metadata[patch["part_index"]]
        by_part = {i: atlas_paths[part.image] for i, part in enumerate(scene.parts)}
        metrics, views = evaluate(renderer, cameras, args.photos, cache, args.output, by_part, sorted(holdout))
        quality.update(metrics=metrics, validation_views=views)
    finally:
        renderer.close()
    return scene, atlas_paths, quality


def run(args):
    if args.output.resolve() == args.mesh.resolve().parent:
        raise ValueError("Use a separate output folder for this repair")
    manifest = json.loads(args.cameras.read_text(encoding="utf-8"))
    if (manifest.get("schema") != 1 or
            (fingerprint(args.mesh), fingerprint(args.photos)) !=
            (manifest["mesh_sha256"], manifest["archive_sha256"])):
        raise ValueError("The input mesh and photo archive must match their calibrated camera manifest")
    cameras = [Camera.from_json(row) for row in manifest["cameras"]]
    if len(cameras) < 12:
        raise ValueError("At least 12 calibrated frames are needed to reserve hold-out checks")
    if not args.vision_python.is_file():
        raise ValueError("CUDA vision Python is required. Pass --vision-python with a working SAM2 environment.")
    installed = LocalOllama(args.ollama_model, args.ollama_url)
    args.ollama_model = installed.model
    holdout = set(np.linspace(2, len(cameras) - 3, min(16, max(4, len(cameras) // 12)), dtype=int).tolist())
    version = {name: fingerprint(ROOT / name) for name in (
        "repair_pipeline.py", "repair_vlm.py", "repair_geometry.py", "structure_vision.py", "gpu.py",
        "pipeline.py", "structure_scene.py", "structured_pipeline.py", "cameras.py", "mesh.py")}
    files = [(view, p.stat().st_size, p.stat().st_mtime_ns) for view, p in cache_index(args.meshroom_cache).items()]
    settings = [fingerprint(args.cameras), args.ollama_model, args.vision_width, args.photo_width,
                args.patch_texture_size, args.focus, str(args.meshroom_cache), files, version]
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
    cache = args.work / key
    cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with run_lock(args.output), run_lock(cache):
        room = Room(args.mesh)
        renderer = Renderer(room)
        try:
            gpu = renderer.ctx.info["GL_RENDERER"]
            stats = analyze(renderer, cameras, args.photos, cache, holdout)
        finally:
            renderer.close()
        photo_rows = photometric_rows(stats, holdout, cameras)
        picked = [row["index"] for row in photo_rows]
        frames, depth_maps = prepare_inputs(args, room, cameras, picked, holdout, cache / "observations")
        observations, _, depth_checks = vision_results(frames, cameras, args, cache, holdout)
        layout = fit_layout(room, cameras)
        items = choose_tracks(observations, layout)
        if args.focus:
            selected = {name.casefold() for name in args.focus}
            items = [item for item in items if item["kind"].casefold() in selected or
                     item["name"].casefold() in selected or DETECTOR_LABEL[item["kind"]].casefold() in selected]
        say(f"{len(items)} tracked objects with independent calibration views, model {args.ollama_model}")
        model = review_objects(room, items, frames, layout, args, cache / "vlm", installed)
        if not any(item.get("decision") for item in items):
            say("No object reached a stable visual decision. See the review records for the reason.")
        report = dict(model=model, gpu=gpu, input_photos=len(cameras), projection_photos=len(photo_rows),
                      global_holdout=sorted(holdout), cache_depth_maps=depth_maps,
                      compared_depth_maps=len(depth_checks), objects={item["name"]: item["audit"] for item in items})
        output = args.output / ("review_report.json" if args.review_only else "repair_report.json")
        if args.review_only:
            report["review_only"] = True
            atomic_json(output, report)
            say(f"Visual review saved: {output}")
            return
        renderer = Renderer(room)
        try:
            atlas_faces, additions = repair_objects(renderer, room, items, frames, layout)
        finally:
            renderer.close()
        destination = args.output / "room_repaired.glb"
        report["status"] = "validating_and_baking" if atlas_faces or additions else "keeping_original"
        atomic_json(output, report)
        if atlas_faces or additions:
            scene, atlas_paths, quality = textures_and_quality(
                room, layout, atlas_faces, additions, cameras, photo_rows, frames, holdout, args, cache)
            score = quality["metrics"]
            accept = bool(score["after"]["ssim"] >= score["before"]["ssim"] - .008 and
                          score["after"]["rgb_mae"] <= score["before"]["rgb_mae"] * 1.035)
            world = {key: value for key, value in room.document["nodes"][0].items()
                     if key in {"translation", "rotation", "scale", "matrix"}}
            if accept:
                write_glb(scene, world, atlas_paths, destination, lit=False)
            else:
                write_glb(scene, world, atlas_paths, args.output / "room_repair_candidate.glb", lit=False)
                _write_scan_copy(args.mesh, destination)
            report.update(quality=quality, scene_validation_passed=accept, requested_changes=True)
        else:
            _write_scan_copy(args.mesh, destination)
            report.update(requested_changes=False, scene_validation_passed=None)
            say("No local geometry change passed all checks. Published a byte-for-byte copy of the input scan.")
        report.update(status="complete", output=destination.name, seconds=round(time.perf_counter() - start, 1))
        atomic_json(output, report)
        say(f"Repair output: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=ROOT / "room.glb")
    parser.add_argument("--photos", type=Path, default=ROOT / "photos.zip")
    parser.add_argument("--cameras", type=Path, default=ROOT / "room_cameras.json")
    parser.add_argument("--meshroom-cache", type=Path, default=DEFAULT_MESHROOM)
    parser.add_argument("--work", type=Path, default=ROOT / "work" / "repair")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "repair")
    parser.add_argument("--vision-python", type=Path, default=DEFAULT_VISION)
    parser.add_argument("--ollama-model", default="auto")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--focus", nargs="+", help="Optional class or reported instance names")
    parser.add_argument("--review-only", action="store_true")
    parser.add_argument("--vision-width", type=int, default=1024)
    parser.add_argument("--photo-width", type=int, default=4032)
    parser.add_argument("--patch-texture-size", type=int, default=1024)
    parser.add_argument("--atlas-budget-mib", type=int, default=0)
    parser.add_argument("--prefetch", type=int, default=3)
    args = parser.parse_args()
    if (args.photo_width < 640 or args.vision_width < 640 or args.prefetch < 1 or args.atlas_budget_mib < 0
            or not 256 <= args.patch_texture_size <= 4096):
        parser.error("Check photo and texture dimensions, VRAM budget and prefetch")
    args.no_vision = False
    args.no_depth_prior = True
    args.strength = 1.0
    cv2.setNumThreads(max(1, (os.cpu_count() or 8) - 2))
    try:
        run(args)
    except (ValueError, RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Repair pipeline failed: {error}\n")


if __name__ == "__main__":
    main()
