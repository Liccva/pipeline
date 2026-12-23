"""Calibrated images to an editable room shell and separate furniture."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
from PIL import Image

from cameras import Camera, fingerprint, read_photo
from gpu import Renderer
from mesh import Room
from pipeline import ROOT, analyze, atomic_json, available_gpu_memory, bake, run_lock
from structure_generation import fit_completion, prepare_jobs
from structure_layout import fit_layout
from structure_quality import evaluate_scene, fill_unseen, judge_frames, mask_photo, verify_marker_scale
from structure_scene import attach_scan, build_shell, closed_mesh, fit_furniture, write_glb
from structure_vision import associate, depth_prior, find_openings, observations


DEFAULT_MESHROOM = Path(r"C:\room3d\work\f80e7e32225b4806b163\meshroom-cache")
DEFAULT_VISION = Path(r"C:\room3d\.venv\Scripts\python.exe")
DEFAULT_HUNYUAN = Path(r"C:\room3d\.venv-hunyuan\Scripts\python.exe")


def log(message):
    print(message, flush=True)


def cache_index(path):
    if path is None or not path.is_dir():
        return {}
    entries = {}
    for exr in sorted(path.glob("DepthMapFilter/*/*_depthMap.exr"), key=lambda p: p.stat().st_mtime):
        entries[exr.name.removesuffix("_depthMap.exr")] = exr
    return entries


def cache_depth(path, camera, scan):
    """Verify EXR identity and the depth convention against the registered mesh."""
    if path is None:
        return scan, None
    try:
        image = cv2.imdecode(np.fromfile(path, "u1"), cv2.IMREAD_UNCHANGED)
    except (OSError, cv2.error):
        return scan, None
    if image is None or image.ndim not in (2, 3):
        return scan, None
    if image.ndim == 3:
        image = image[:, :, 0]
    if abs(image.shape[1] / image.shape[0] - camera.width / camera.height) > .02:
        return scan, None
    raw = cv2.resize(image, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)
    y, x = np.ogrid[:camera.height, :camera.width]
    k = camera.intrinsics
    ray = np.sqrt(1 + ((x - k[0, 2]) / k[0, 0]) ** 2 + ((y - k[1, 2]) / k[1, 1]) ** 2)
    near = (raw > 0) & (scan > 0) & np.isfinite(raw)
    if near.sum() < 1700:
        return scan, None
    choices = []
    for name, candidate in (("axis", raw), ("ray", raw / ray)):
        error = np.abs(candidate[near][::9] - scan[near][::9]) / np.maximum(scan[near][::9], .2)
        fraction = np.mean(error < .09)
        choices.append((float(np.median(error)), float(fraction), name, candidate))
    error, fraction, name, depth = min(choices, key=lambda item: item[0])
    if error > .055 or fraction < .65:
        return scan, None
    valid = np.isfinite(depth) & (depth > .015)
    agreement = (scan <= 0) | (np.abs(depth - scan) < np.maximum(.055, scan * .085))
    combined = np.where(valid & agreement, depth, scan).astype("f4")
    return combined, dict(convention=name, median_relative_error=error, agreeing_overlap_fraction=fraction)


def prepare_inputs(args, room, cameras, picked, exclusions, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    maps = {}
    vis_out = cache_index(args.meshroom_cache)
    renderer = Renderer(room)
    try:
        with zipfile.ZipFile(args.photos) as archive:
            for index in picked:
                original = cameras[index]
                camera = original.scaled(args.vision_width)
                name = f"view-{index:03d}"
                photo = folder / f"{name}.png"
                depth = folder / f"{name}-depth.npz"
                meta = folder / f"{name}-meshroom.json"
                prior = None if args.no_depth_prior or index in exclusions or args.no_vision else folder / f"{name}-prior.npz"
                if not photo.exists():
                    data = read_photo(archive, original, camera, maps)
                    Image.fromarray(data).save(photo, compress_level=2)
                if not (depth.exists() and meta.exists()):
                    scan = renderer.read_depth(camera)
                    data, audit = cache_depth(vis_out.get(original.identifier), camera, scan)
                    from structure_vision import atomic_npz
                    atomic_npz(depth, depth=data.astype("f2"))
                    atomic_json(meta, audit)
                rows[index] = dict(photo=str(photo), depth=str(depth), masks=str(folder / f"{name}-masks.npz"),
                                   prior=str(prior) if prior else None, meshroom=str(meta),
                                   mask_enabled=not args.no_vision)
                if len(rows) % 40 == 0:
                    log(f"Prepared camera evidence {len(rows)}/{len(picked)}")
    finally:
        renderer.close()
    return rows, len(vis_out)


def vision_results(rows, cameras, args, cache, holdout):
    if not args.no_vision:
        if args.vision_python is None or not args.vision_python.is_file():
            raise ValueError("CUDA vision Python is required. Pass --vision-python or use --no-vision.")
        if any(not Path(row["masks"]).exists() or (row["prior"] and not Path(row["prior"]).exists())
               for row in rows.values()):
            manifest = cache / "vision-request.json"
            atomic_json(manifest, dict(frames=list(rows.values())))
            subprocess.run([str(args.vision_python), "-u", str(ROOT / "structure_vision.py"), str(manifest)], check=True)
    observations_list, priors, depth_checks = [], [], []
    for index, row in rows.items():
        if index in holdout:
            continue
        camera = cameras[index].scaled(args.vision_width)
        with np.load(row["depth"], allow_pickle=False) as data:
            measured = data["depth"].astype("f4")
        checked = json.loads(Path(row["meshroom"]).read_text())
        if checked:
            depth_checks.append(checked)
        if row["prior"] and Path(row["prior"]).is_file():
            with np.load(row["prior"], allow_pickle=False) as prior:
                samples = depth_prior(camera, measured, prior["depth"])
            if samples is not None and len(samples):
                priors.append(samples[::2])
        if not args.no_vision:
            observations_list.extend(observations(index, camera, measured, Path(row["masks"])))
    return observations_list, np.concatenate(priors) if priors else None, depth_checks


def make_tracks(obs, layout, rows, args, folder):
    tracks, counters = [], {}
    for track in associate(obs, layout):
        counters[track.kind] = counters.get(track.kind, 0) + 1
        name = f"{track.kind}_{counters[track.kind]:02d}"
        tracks.append((name, track, fit_furniture(track, layout)))
    if args.hunyuan_python and args.hunyuan_python.is_file() and tracks and not args.no_generation:
        folder.mkdir(parents=True, exist_ok=True)
        files = {index: row["photo"] for index, row in rows.items()}
        jobs = prepare_jobs(tracks, layout, files, folder)
        if jobs:
            request = folder / "generate.json"
            atomic_json(request, jobs)
            try:
                subprocess.run([str(args.hunyuan_python), "-u", str(ROOT / "structure_generation.py"),
                                str(request)], check=True)
            except subprocess.CalledProcessError as error:
                log(f"Hunyuan3D worker exited with {error.returncode}. Continuing with the evaluated parametric assets.")
        for name, track, fit in tracks:
            if fit and fit.get("generation_asset"):
                try:
                    fit_completion(track, fit, layout)
                except (ValueError, RuntimeError, ImportError) as error:
                    fit["generation_error"] = str(error)
    return tracks


def furniture_evidence(track, fit, promoted):
    data = dict(kind=track.kind, observed_frames=len(track.rows), method="segmented_photogrammetry")
    if fit is None:
        return data
    if promoted:
        data["method"] = "Hunyuan3D" if fit.get("generated") else "fitted_parametric_geometry"
        data["unseen_geometry_inferred"] = True
        data["watertight"] = closed_mesh(fit["geom"][0], fit["geom"][3])
    for key in ("training_iou", "heldout_iou", "geometry_gap_m", "generation_source", "generation_qc", "generation_error"):
        if key in fit:
            data[key] = fit[key]
    return data


def make_scene(room, layout, openings, tracks, args, conservative):
    openings = [op for op in openings if not conservative or op["supporting_views"] >= 5]
    scene = build_shell(layout, openings, room.extent, args.shell_texture_size)
    filtered = []
    for name, track, guess in tracks:
        fit = dict(guess) if guess else None
        if fit is not None and conservative:
            fit["accepted"] = fit["accepted"] and fit["heldout_iou"] >= .53
        promoted = bool(fit and fit.get("accepted"))
        evidence = furniture_evidence(track, fit, promoted)
        scene.evidence[name] = evidence
        if promoted:
            scene.add_surface(name, track.kind, fit["geom"], layout, args.object_texture_size, evidence)
        filtered.append((name, track, fit))
    attach_scan(scene, room, layout, filtered, openings, clearance=.105 if conservative else .168)
    if args.clean_only:
        keep = [i for i, trusted in enumerate(scene.trusted_colors) if not trusted]
        scene.parts = [scene.parts[i] for i in keep]
        scene.groups = [scene.groups[i] for i in keep]
        scene.trusted_colors = [False] * len(keep)
        keys = {part.image for part in scene.parts}
        scene.original = {key: image for key, image in scene.original.items() if key in keys}
    return scene, openings


def photometric_rows(results, holdout, cameras):
    rows = [dict(row) for row in results if row["index"] not in holdout and row["coverage"] >= .35
            and row["median_error"] <= 45]
    if len(rows) < min(12, len(cameras) // 2):
        raise ValueError("Too few calibrated images agree with the source mesh")
    detail = max(3.0, np.median([row["detail"] for row in rows]))
    for row in rows:
        row["weight"] = float(np.clip(row["detail"] / detail, .48, 1.25) ** .45 *
                              np.clip(1.15 - row["median_error"] / 90, .59, 1.05))
    return rows


def evaluate_variant(scene, original, layout, camera_rows, camera_list, args, folder,
                     baseline, holdout, people, budget):
    folder.mkdir(parents=True, exist_ok=True)
    local_scale = np.linalg.norm(layout.room_from_local[1])
    renderer = Renderer(scene, reference_parts=original.parts, source_tolerance=.18 / local_scale)
    textures = {}
    try:
        bake_indices = [i for i, trusted in enumerate(scene.trusted_colors) if not trusted]
        images, reports = bake(renderer, camera_list, camera_rows, args, folder, budget,
            indices=bake_indices, prepare=lambda camera, image: mask_photo(camera, image, people),
            finish=lambda idx, pixels: fill_unseen(pixels, scene.groups[idx].split("_")[0]))
        final_images = {scene.parts[i].image: path for i, path in images.items()}
        for key, image in scene.original.items():
            if key not in final_images:
                path = folder / f"scan-atlas-{key:02d}.jpg"
                if not path.is_file():
                    image.save(path, quality=96, subsampling=0)
                final_images[key] = path
            with Image.open(final_images[key]) as base:
                textures[key] = renderer.texture(base.convert("RGB"))
        metrics, views, frames = evaluate_scene(baseline, renderer, camera_list, args.photos,
            [textures[part.image] for part in scene.parts], holdout, folder / "comparison.jpg")
    finally:
        for texture in textures.values():
            texture.release()
        renderer.close()
    counts = {"surface_texels": sum(item["surface_texels"] for item in reports.values()),
              "reprojected_texels": sum(item["reprojected_texels"] for item in reports.values()),
              "high_confidence_texels": sum(item["high_confidence_texels"] for item in reports.values())}
    review, review_error = [], None
    if args.ollama_model:
        try:
            review = judge_frames(args.ollama_model, frames, views)
        except (KeyError, ValueError, OSError) as error:
            review_error = str(error)
    render = metrics["after"]
    penalties = sum(item["severity"] >= 3 for row in review for item in row["issues"])
    score = float(render["ssim"] + .014 * render["psnr"] + .20 * render["visible_fraction"] - .008 * penalties)
    return final_images, dict(metrics=metrics, validation_views=views, atlas_totals=counts,
                             atlases=reports, score=score, vlm_review=review, vlm_error=review_error)


def _blender(args, output):
    if args.no_blend:
        return None
    choices = [args.blender, shutil.which("blender"),
               Path(r"C:\blender-4.5.9-windows-x64\blender-4.5.9-windows-x64\blender.exe"),
               Path(r"C:\3d\blender-4.5.9-windows-x64\blender.exe")]
    executable = next((str(p) for p in choices if p and Path(p).is_file()), None)
    if executable is None:
        return "Blender executable unavailable"
    step = subprocess.run([executable, "--background", "--factory-startup", "--python-exit-code", "11",
                           "--python", str(ROOT / "structure_blender.py"), "--", str(output)],
                          check=False)
    return None if step.returncode == 0 else f"Blender exited with {step.returncode}"


def run(args):
    start = time.perf_counter()
    cfg = json.loads(args.cameras.read_text(encoding="utf-8"))
    if cfg["schema"] != 1 or (fingerprint(args.mesh), fingerprint(args.photos)) != (
            cfg["mesh_sha256"], cfg["archive_sha256"]):
        raise ValueError("Camera manifest does not match the source GLB and ZIP")
    cameras = [Camera.from_json(row) for row in cfg["cameras"]]
    holdout = np.linspace(2, len(cameras) - 3, min(16, max(3, len(cameras) // 12)), dtype=int).tolist()
    signature = dict(input=cfg["mesh_sha256"], cameras=fingerprint(args.cameras),
                     data=str(args.meshroom_cache), depth_files=[(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                             for p in cache_index(args.meshroom_cache).values()],
                     settings=[args.vision_width, args.no_vision, args.no_depth_prior, args.no_generation,
                               args.photo_width, args.shell_texture_size, args.object_texture_size],
                     code=[fingerprint(ROOT / name) for name in ("structured_pipeline.py", "structure_layout.py",
                          "structure_vision.py", "structure_scene.py", "structure_quality.py", "structure_generation.py",
                          "gpu.py", "mesh.py", "pipeline.py", "cameras.py")], clean_only=args.clean_only)
    cache = args.work / hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output), run_lock(cache):
        room = Room(args.mesh)
        source_renderer = Renderer(room)
        gpu = source_renderer.ctx.info["GL_RENDERER"]
        try:
            results = analyze(source_renderer, cameras, args.photos, cache, holdout)
        finally:
            source_renderer.close()
        selected = photometric_rows(results, holdout, cameras)
        frames = sorted({item["index"] for item in selected} | set(holdout))
        rows, cache_files = prepare_inputs(args, room, cameras, frames, holdout, cache / "observations")
        obs, prior, checks = vision_results(rows, cameras, args, cache, holdout)
        layout = fit_layout(room, cameras, prior)
        marker_scale = verify_marker_scale({i: row for i, row in rows.items() if i not in holdout},
                                           cameras, layout, args.marker_baselines)
        openings = find_openings(obs, layout)
        tracks = make_tracks(obs, layout, rows, args, cache / "generation")
        log(f"Room {layout.size.round(3).tolist()} m | {len(openings)} openings | {len(tracks)} furniture tracks")
        free = available_gpu_memory()
        budget = args.atlas_budget_mib or (max(1000, int(free * .62) - 900) if free else 1750)
        people = {cameras[i].identifier: Path(row["masks"]) for i, row in rows.items()
                  if not args.no_vision and Path(row["masks"]).is_file()}
        variants = []
        for index in range(args.attempts):
            conservative = index > 0
            folder = cache / f"variant-{index + 1}"
            scene, selected_openings = make_scene(room, layout, openings, tracks, args, conservative)
            images, report = evaluate_variant(scene, room, layout, selected, cameras, args, folder,
                                              cache, holdout, people, budget)
            report.update(variant=index + 1, conservative=conservative)
            atomic_json(folder / "quality.json", report)
            variants.append((report["score"], scene, images, report, folder, selected_openings))
            metrics = report["metrics"]
            strong_issue = any(item["severity"] >= 3 for row in report["vlm_review"] for item in row["issues"])
            if not strong_issue and metrics["after"]["ssim"] >= metrics["before"]["ssim"] - .035:
                break
        _, scene, images, report, folder, openings = max(variants, key=lambda option: option[0])
        world = {key: value for key, value in room.document["nodes"][0].items()
                 if key in {"translation", "rotation", "scale", "matrix"}}
        write_glb(scene, world, images, args.output / "room_structured.glb", lit=False)
        write_glb(scene, world, images, args.output / "room_structured_pbr.glb", lit=True)
        shutil.copyfile(folder / "comparison.jpg", args.output / "comparison.jpg")
        metadata = dict(layout=layout.diagnostics, marker_scale=marker_scale, openings=openings,
                        objects={key: scene.evidence[key] for key in sorted(set(scene.groups))},
                        furniture_candidates={key: dict(scene.evidence[key], exported=key in scene.groups)
                                              for key, _, _ in tracks},
                        generated_shapes=sum(entry.get("method") == "Hunyuan3D" for entry in scene.evidence.values()),
                        parametric_shapes=sum(entry.get("method") == "fitted_parametric_geometry" for entry in scene.evidence.values()),
                        source_unique_photos=cfg["unique_photos"], calibrated_photos=len(cameras),
                        projected_photos=len(selected), holdout_photos=len(holdout), gpu=gpu, atlas_budget_mib=budget,
                        texture_photo_width=args.photo_width, vision_photo_width=args.vision_width,
                        meshroom_cache=str(args.meshroom_cache), cache_depth_files=cache_files,
                        verified_meshroom_depth_views=len(checks), variant_reports=[option[3] for option in variants],
                        selected_variant=report["variant"], minutes=(time.perf_counter() - start) / 60,
                        material_method="photo_color_with_class_based_roughness",
                        clean_only=args.clean_only,
                        contains_unresolved_scan="Unresolved_scan" in scene.groups)
        atomic_json(args.output / "structured_report.json", metadata)
        metadata["blender_error"] = _blender(args, args.output)
        atomic_json(args.output / "structured_report.json", metadata)
        log(f"Structured scene exported: {args.output / 'room_structured.glb'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=ROOT / "room.glb")
    parser.add_argument("--photos", type=Path, default=ROOT / "photos.zip")
    parser.add_argument("--cameras", type=Path, default=ROOT / "room_cameras.json")
    parser.add_argument("--meshroom-cache", type=Path, default=DEFAULT_MESHROOM)
    parser.add_argument("--work", type=Path, default=ROOT / "work" / "structured")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "structured")
    parser.add_argument("--vision-python", type=Path, default=DEFAULT_VISION)
    parser.add_argument("--hunyuan-python", type=Path, default=DEFAULT_HUNYUAN)
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--no-depth-prior", action="store_true")
    parser.add_argument("--no-generation", action="store_true")
    parser.add_argument("--clean-only", action="store_true",
                        help="Export only the rebuilt shell and validated reconstructed furniture")
    parser.add_argument("--photo-width", type=int, default=4032)
    parser.add_argument("--vision-width", type=int, default=1280)
    parser.add_argument("--shell-texture-size", type=int, default=4096)
    parser.add_argument("--object-texture-size", type=int, default=2048)
    parser.add_argument("--prefetch", type=int, default=3)
    parser.add_argument("--atlas-budget-mib", type=int, default=0)
    parser.add_argument("--attempts", type=int, choices=(1, 2), default=2)
    parser.add_argument("--ollama-model", default=None)
    parser.add_argument("--marker-baselines", nargs=2, type=float, default=(2.94, 2.70), metavar=("AB_M", "AC_M"))
    parser.add_argument("--blender", type=Path, default=None)
    parser.add_argument("--no-blend", action="store_true")
    args = parser.parse_args()
    if (args.vision_width < 640 or args.photo_width < 640 or args.prefetch < 1 or args.atlas_budget_mib < 0
            or min(args.marker_baselines) <= 0
            or not 256 <= args.shell_texture_size <= 8192 or not 256 <= args.object_texture_size <= 4096):
        parser.error("Check dimensions, memory budget and prefetch")
    args.strength = 1.0
    cv2.setNumThreads(max(1, (os.cpu_count() or 8) - 2))
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Structured reconstruction failed: {error}\n")


if __name__ == "__main__":
    main()
