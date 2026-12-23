"""Reproject calibrated photographs into the room mesh's ten texture atlases."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import local
import argparse
import hashlib
import json
import os
import subprocess
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cameras import Camera, fingerprint, read_photo
from gpu import Renderer
from mesh import Room, geometry_cleanup


ROOT = Path(__file__).resolve().parent


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


@contextmanager
def run_lock(cache):
    import msvcrt
    with (cache / "run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise ValueError(f"Another run owns {cache}") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def available_gpu_memory():
    try:
        measured = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        return max(int(line) for line in measured.splitlines() if line.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def view_analysis(render, photo):
    mask = render[:, :, 3] > 128
    old = render[:, :, :3]
    usable = mask & (old.min(2) > 28) & (old.max(2) < 240) & (photo.min(2) > 24) & (photo.max(2) < 244)
    gain = np.ones(3, dtype=np.float32)
    if usable.sum() >= 500:
        y, x = np.nonzero(usable[::3, ::3])
        if len(y) >= 300:
            destination = old[3 * y, 3 * x].astype(np.float32)
            source = photo[3 * y, 3 * x].astype(np.float32)
            gain = np.clip(np.median((destination + 10) / (source + 10), axis=0), 0.78, 1.24)
    adjusted = np.clip(photo.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    blurred_old = cv2.GaussianBlur(old, (9, 9), 2.0)
    blurred_photo = cv2.GaussianBlur(adjusted, (9, 9), 2.0)
    mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if mask.sum() < 2500:
        return dict(gain=gain.tolist(), coverage=float(mask.mean()), median_error=255.0, detail=0.0)
    difference = np.abs(blurred_old.astype(np.float32) - blurred_photo).mean(2)
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    detail = np.abs(cv2.Laplacian(gray, cv2.CV_32F))[mask]
    return dict(gain=gain.tolist(), coverage=float(mask.mean()),
                median_error=float(np.median(difference[mask])), detail=float(np.quantile(detail, 0.85)))


def analyze(renderer, cameras, source, cache, holdout):
    path = cache / "analysis.json"
    if path.is_file():
        data = json.loads(path.read_text())
        if all((cache / f"reference-{index:03d}.png").is_file() for index in holdout):
            return data
    results = []
    maps = {}
    with zipfile.ZipFile(source) as archive:
        for index, original in enumerate(cameras):
            camera = original.scaled(640)
            photo = read_photo(archive, original, camera, maps)
            baseline = renderer.render(camera)
            result = view_analysis(baseline, photo)
            result["index"] = index
            result["photo"] = original.member
            results.append(result)
            if index in holdout:
                Image.fromarray(baseline).save(cache / f"reference-{index:03d}.png")
            if (index + 1) % 40 == 0:
                print(f"Camera checks {index + 1}/{len(cameras)}", flush=True)
    atomic_json(path, results)
    return results


def gpu_batches(renderer, indices, budget_mib):
    batches = []
    batch = []
    used = 0
    budget = budget_mib * (1 << 20)
    for index in indices:
        width, height = renderer.original[index].size
        cost = width * height * 48
        if batch and used + cost > budget:
            batches.append(batch)
            batch, used = [], 0
        batch.append(index)
        used += cost
    if batch:
        batches.append(batch)
    return batches


def save_atlas(path, rendered, dilate=True):
    import gc
    alpha = rendered[:, :, 3]
    surface = alpha != 0
    colors = np.ascontiguousarray(rendered[:, :, :3])
    if not surface.any():
        raise ValueError(f"No UV surface rasterized for {path.name}")
    # Extend the closest surface texels to the immediate padding of each UV
    # island so bilinear filtering and mipmaps do not create dark outlines.
    if dilate:
        distance, labels = cv2.distanceTransformWithLabels(
            np.ascontiguousarray(~surface, dtype=np.uint8), cv2.DIST_L2, 5,
            labelType=cv2.DIST_LABEL_PIXEL)
        pad = (distance > 0) & (distance <= 10)
        lut = np.zeros((int(labels.max()) + 1, 3), np.uint8)
        lut[labels[surface]] = colors[surface]
        colors[pad] = lut[labels[pad]]
    temp = path.with_suffix(".partial")
    Image.fromarray(colors).save(temp, format="JPEG", quality=97, subsampling=0)
    temp.replace(path)
    report = {"surface_texels": int(surface.sum()),
              "reprojected_texels": int((alpha >= 83).sum()),
              "high_confidence_texels": int((alpha >= 192).sum())}
    del colors
    gc.collect()
    return report


def bake(renderer, cameras, observations, args, cache, budget, indices=None, prepare=None, finish=None,
         preserve_padding=()):
    images, reports = {}, {}
    waiting = []
    for index in (range(len(renderer.geometry)) if indices is None else indices):
        path = cache / f"atlas-{index:02d}.jpg"
        metadata = path.with_suffix(".json")
        if path.is_file() and metadata.is_file():
            images[index] = path
            reports[index] = json.loads(metadata.read_text())
        else:
            waiting.append(index)
    if not waiting:
        print("Reusing completed atlases", flush=True)
        return images, reports

    loader = local()
    archives = []
    def load(observation):
        if not hasattr(loader, "archive"):
            loader.archive = zipfile.ZipFile(args.photos)
            loader.maps = {}
            archives.append(loader.archive)
        original = cameras[observation["index"]]
        camera = original.scaled(args.photo_width)
        image = read_photo(loader.archive, original, camera, loader.maps)
        return camera, prepare(camera, image) if prepare else image

    try:
        with ThreadPoolExecutor(max_workers=args.prefetch) as executor:
            for batch in gpu_batches(renderer, waiting, budget):
                print(f"GPU atlases {[index + 1 for index in batch]}", flush=True)
                atlases = {index: renderer.atlas(index) for index in batch}
                try:
                    futures = {i: executor.submit(load, observations[i])
                               for i in range(min(args.prefetch, len(observations)))}
                    for i, observation in enumerate(observations):
                        camera, image = futures.pop(i).result()
                        next_frame = i + args.prefetch
                        if next_frame < len(observations):
                            futures[next_frame] = executor.submit(load, observations[next_frame])
                        renderer.accumulate(camera, image, observation["gain"], observation["weight"], atlases)
                        if (i + 1) % 8 == 0:
                            renderer.ctx.finish()
                        if (i + 1) % 20 == 0 or i + 1 == len(observations):
                            print(f"Photographs projected {i + 1}/{len(observations)}", flush=True)
                    for index, atlas in atlases.items():
                        path = cache / f"atlas-{index:02d}.jpg"
                        pixels = renderer.finish(index, atlas, args.strength)
                        if finish:
                            pixels = finish(index, pixels)
                        report = save_atlas(path, pixels, dilate=index not in preserve_padding)
                        atomic_json(path.with_suffix(".json"), report)
                        images[index], reports[index] = path, report
                        print(f"Atlas {index + 1} saved", flush=True)
                finally:
                    for atlas in atlases.values():
                        atlas.release()
    finally:
        for archive in archives:
            archive.close()
    return images, reports


def photo_metrics(render, photo, mask):
    gray_a = cv2.cvtColor(render[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gray_b = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    mean_a = cv2.GaussianBlur(gray_a, (11, 11), 1.5)
    mean_b = cv2.GaussianBlur(gray_b, (11, 11), 1.5)
    var_a = np.maximum(cv2.GaussianBlur(gray_a * gray_a, (11, 11), 1.5) - mean_a ** 2, 0)
    var_b = np.maximum(cv2.GaussianBlur(gray_b * gray_b, (11, 11), 1.5) - mean_b ** 2, 0)
    cov = cv2.GaussianBlur(gray_a * gray_b, (11, 11), 1.5) - mean_a * mean_b
    luminance = (2 * mean_a * mean_b + 0.0001) / (mean_a ** 2 + mean_b ** 2 + 0.0001)
    structure = (2 * cov + 0.0009) / (var_a + var_b + 0.0009)
    return dict(ssim=float((luminance * structure)[mask].mean()),
                rgb_mae=float(np.abs(render[:, :, :3].astype(np.float32) - photo)[mask].mean()),
                visible_fraction=float(np.mean(render[:, :, 3] > 128)))


def evaluate(renderer, cameras, source, cache, output, images, selection):
    maps, report, frames = {}, [], []
    atlases = []
    for index in range(len(renderer.geometry)):
        with Image.open(images[index]) as texture:
            atlases.append(renderer.texture(texture.convert("RGB")))
    try:
        with zipfile.ZipFile(source) as archive:
            for index in selection:
                original = cameras[index]
                camera = original.scaled(640)
                photo = read_photo(archive, original, camera, maps)
                with Image.open(cache / f"reference-{index:03d}.png") as before:
                    before_pixels = np.asarray(before)
                after = renderer.render(camera, atlases)
                common = (before_pixels[:, :, 3] > 128) & (after[:, :, 3] > 128)
                mask = cv2.erode(common.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
                if mask.sum() < 2500:
                    continue
                report.append(dict(photo=original.member, before=photo_metrics(before_pixels, photo, mask),
                                   after=photo_metrics(after, photo, mask)))
                frames.append((original.member, photo, before_pixels[:, :, :3], after[:, :, :3]))
    finally:
        for texture in atlases:
            texture.release()
    if not report:
        raise ValueError("Insufficient common coverage on validation views")
    chosen = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
    width, height = 416, 312
    contact = Image.new("RGB", (width * 3, 25 + (height + 22) * len(chosen)), (24, 26, 28))
    draw = ImageDraw.Draw(contact)
    for column, name in enumerate(("Source photograph", "Original mesh", "Processed mesh")):
        draw.text((column * width + 10, 5), name, fill="white")
    for row, idx in enumerate(chosen):
        name, *previews = frames[idx]
        origin = 25 + row * (height + 22)
        draw.text((10, origin), Path(name).name, fill="white")
        for column, pixels in enumerate(previews):
            image = Image.fromarray(pixels)
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            contact.paste(image, (column * width, origin + 20))
    contact.save(output / "comparison.jpg", quality=94)
    means = {phase: {metric: float(np.mean([view[phase][metric] for view in report]))
                     for metric in report[0][phase]} for phase in ("before", "after")}
    return means, report


def run(args):
    start = time.perf_counter()
    room = Room(args.mesh)
    manifest = json.loads(args.cameras.read_text(encoding="utf-8"))
    actual_mesh, actual_archive = fingerprint(args.mesh), fingerprint(args.photos)
    if (manifest["schema"] != 1 or (actual_mesh, actual_archive) !=
            (manifest["mesh_sha256"], manifest["archive_sha256"])):
        raise ValueError("Camera manifest does not match this GLB and photo archive")
    cameras = [Camera.from_json(item) for item in manifest["cameras"]]
    if len(cameras) < 12:
        raise ValueError("At least 12 registered photographs are needed")
    holdout_count = min(16, max(3, len(cameras) // 12))
    holdout = np.linspace(2, len(cameras) - 3, holdout_count, dtype=int).tolist()
    signature = dict(mesh=actual_mesh, photos=actual_archive, cameras=fingerprint(args.cameras),
                     code=[fingerprint(ROOT / name) for name in ("pipeline.py", "gpu.py", "mesh.py", "cameras.py")],
                     width=args.photo_width, strength=args.strength, max_views=args.max_views,
                     cleanup=not args.no_cleanup)
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache = args.work / key
    cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output), run_lock(cache):
        renderer = Renderer(room)
        gpu = renderer.ctx.info["GL_RENDERER"]
        free = available_gpu_memory()
        budget = args.atlas_budget_mib or (max(900, int(free * 0.66) - 650) if free else 1600)
        print(f"{gpu} | {free} MiB free | atlas budget {budget} MiB", flush=True)
        results = analyze(renderer, cameras, args.photos, cache, holdout)
        accepted = [item for item in results if item["coverage"] >= 0.35 and item["median_error"] <= 45]
        if len(accepted) < max(8, len(cameras) // 2):
            raise ValueError(f"Only {len(accepted)}/{len(cameras)} poses passed photo/mesh validation")
        print(f"Camera/mesh check {len(accepted)}/{len(cameras)}", flush=True)
        if args.probe:
            atomic_json(args.output / "camera_check.json", results)
            return
        geometry = {}
        if not args.no_cleanup:
            renderer.close()
            geometry = geometry_cleanup(room)
            print("Geometry processed " + json.dumps(geometry), flush=True)
            renderer = Renderer(room)
        observations = [item for item in accepted if item["index"] not in holdout]
        if args.max_views and len(observations) > args.max_views:
            selection = np.linspace(0, len(observations) - 1, args.max_views, dtype=int)
            observations = [observations[index] for index in selection]
        median_detail = max(3, np.median([item["detail"] for item in observations]))
        for item in observations:
            sharpness = np.clip(item["detail"] / median_detail, 0.48, 1.25) ** 0.45
            consistency = np.clip(1.15 - item["median_error"] / 90, 0.59, 1.05)
            item["weight"] = float(sharpness * consistency)
        images, atlases = bake(renderer, cameras, observations, args, cache, budget)
        means, views = evaluate(renderer, cameras, args.photos, cache, args.output, images, holdout)
        renderer.close()
        # Avoid automatically publishing a bake if independent views show a material regression.
        quality_passed = (means["after"]["ssim"] >= means["before"]["ssim"] - 0.015
                          and means["after"]["rgb_mae"] <= means["before"]["rgb_mae"] * 1.07)
        destination = args.output / ("room_photoreal.glb" if quality_passed else "room_candidate.glb")
        room.publish(destination, {room.parts[i].image: path for i, path in images.items()},
                     cleanup=not args.no_cleanup)
        atomic_json(args.output / "report.json",
            dict(gpu=gpu, logical_cpus=os.cpu_count(), atlas_budget_mib=budget,
                 source_unique_photos=manifest["unique_photos"], input_calibrated_poses=len(cameras),
                 passed_camera_check=len(accepted), projected_photos=len(observations),
                 photo_width_limit=args.photo_width,
                 projected_photo_width_range=[min(cameras[row["index"]].scaled(args.photo_width).width
                                                  for row in observations),
                                              max(cameras[row["index"]].scaled(args.photo_width).width
                                                  for row in observations)],
                 geometry=geometry, atlases=atlases,
                 validation=means, validation_views=views, quality_passed=bool(quality_passed),
                 output=destination.name, elapsed_seconds=round(time.perf_counter() - start, 1)))
        print(f"{destination}\nValidation {json.dumps(means)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=ROOT / "room.glb")
    parser.add_argument("--photos", type=Path, default=ROOT / "photos.zip")
    parser.add_argument("--cameras", type=Path, default=ROOT / "room_cameras.json")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--photo-width", type=int, default=4032, help="Configured width is capped at native width")
    parser.add_argument("--max-views", type=int, default=0, help="0 uses all accepted non-validation views")
    parser.add_argument("--prefetch", type=int, default=3)
    parser.add_argument("--atlas-budget-mib", type=int, default=0, help="0 selects a budget based on free VRAM")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--probe", action="store_true", help="Validate cameras without baking")
    parser.add_argument("--no-cleanup", action="store_true")
    args = parser.parse_args()
    if (args.photo_width < 640 or args.prefetch < 1 or args.atlas_budget_mib < 0
            or (args.max_views and args.max_views < 8) or not 0 < args.strength <= 1):
        parser.error("Invalid photo resolution, memory budget, view count, prefetch count or strength")
    cv2.setNumThreads(max(1, (os.cpu_count() or 8) - 2))
    try:
        run(args)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.exit(1, f"Pipeline failed: {error}\n")


if __name__ == "__main__":
    main()
