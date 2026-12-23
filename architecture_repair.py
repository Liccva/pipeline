"""Replace supported architectural surfaces in a calibrated Meshroom scan."""

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from architecture_texture import complete_texture, mask_architecture, recover_floor_targets
from cameras import Camera, fingerprint
from gpu import Renderer
from mesh import Room
from pipeline import ROOT, atomic_json, available_gpu_memory, bake, run_lock
from repair_pipeline import _save_original_atlases
from structure_layout import fit_layout
from structure_quality import evaluate_scene
from structure_scene import _scan_part, build_shell, write_glb
from structure_vision import OPENINGS, box_iou, find_openings, observations, project
from structured_pipeline import photometric_rows


SCANS = ("room-312", "asi")
PITCH = .08
CAMERA_CELL = .40
VIEWS = 3


@dataclass
class SurfaceEvidence:
    name: str
    axis: int
    side: int
    points: np.ndarray
    local: np.ndarray
    shape: tuple
    ballots: dict = field(default_factory=dict)

    def record(self, camera, origin, depth, checked):
        distance = (self.points[0, self.axis] - origin[self.axis]) * self.side
        if distance < .08:
            return
        cosine = distance / np.maximum(np.linalg.norm(self.points - origin, axis=1), 1e-6)
        uv, expected = project(camera, self.local)
        pixels = np.rint(np.clip(uv, -100000, 100000)).astype(np.int32)
        x, y = pixels.T
        inside = ((expected > 0) & (cosine >= .35) & (x >= 4) & (y >= 4)
                  & (x < camera.width - 4) & (y < camera.height - 4))
        ids = np.flatnonzero(inside)
        if not len(ids):
            return
        measured = depth[y[ids], x[ids]]
        gap = (measured / expected[ids] - 1) * distance
        valid = np.isfinite(measured) & (measured > 0)
        cell = tuple(np.floor(origin / CAMERA_CELL).astype(int))
        ballot = self.ballots.setdefault(cell, np.zeros((3, len(self.points)), dtype=bool))
        ballot[0, ids[valid & (np.abs(gap) <= .08)]] = True
        ballot[1, ids[valid & (gap < -.12)]] = True
        if checked:
            ballot[2, ids[valid & (gap >= .24)]] = True

    def measures(self):
        if not self.ballots:
            return np.zeros((3, *self.shape), dtype=np.int32)
        return np.sum(list(self.ballots.values()), axis=0).reshape(3, *self.shape)


def surface_grids(layout):
    surfaces = []
    for plane, (axis, side) in zip(layout.diagnostics["planes"],
                                  ((1, -1), (1, 1), (0, -1), (0, 1), (2, -1), (2, 1))):
        u, v = (0, 2) if axis == 1 else (2 - axis, 1)
        a, b = np.meshgrid(np.arange(layout.low[u] + PITCH / 2, layout.high[u], PITCH),
                           np.arange(layout.low[v] + PITCH / 2, layout.high[v], PITCH))
        points = np.zeros((a.size, 3))
        points[:, u], points[:, v] = a.ravel(), b.ravel()
        points[:, axis] = (layout.low if side < 0 else layout.high)[axis]
        surfaces.append(SurfaceEvidence(plane["surface"], axis, side, points, layout.local(points), a.shape))
    return surfaces


def measure_architecture(layout, cameras, baseline, holdout):
    grids = surface_grids(layout)
    masks = sorted((baseline / "observations").glob("view-*-masks.npz"))
    people, opening_rows, checked_count = {}, [], 0
    for path in masks:
        index = int(path.name.split("-")[1])
        if index in holdout or index >= len(cameras):
            continue
        depth_path = path.with_name(path.name.replace("-masks", "-depth"))
        meta = path.with_name(path.name.replace("-masks.npz", "-meshroom.json"))
        with np.load(depth_path, allow_pickle=False) as data:
            depth = data["depth"].astype("f4")
        camera = cameras[index].scaled(depth.shape[1])
        if depth.shape != (camera.height, camera.width):
            raise ValueError(f"Depth map disagrees with the calibrated image: {depth_path}")
        checked = meta.is_file() and bool(json.loads(meta.read_bytes()))
        checked_count += checked
        origin = layout.points(camera.center)
        for grid in grids:
            grid.record(camera, origin, depth, checked)
        people[camera.identifier] = path
        for row in observations(index, camera, depth, path):
            if row.kind in OPENINGS:
                row.depth = None
                opening_rows.append(row)
    if checked_count < 12:
        raise ValueError("The repair cache has insufficient calibrated Meshroom depth")
    candidates = find_openings(opening_rows, layout)
    openings, stats = [], {}
    for grid in grids:
        support, occluded, rear = grid.measures()
        solid = support >= VIEWS
        free = (rear >= VIEWS) & (rear >= 3 * support)
        stats[grid.name] = dict(area_m2=float(solid.size * PITCH**2),
                                supported_m2=float(solid.sum() * PITCH**2),
                                observed_behind_m2=float(free.sum() * PITCH**2),
                                supported_fraction=float(solid.mean()))
        if grid.axis == 1:
            continue
        uv = grid.points[:, [2 - grid.axis, 1]]
        for row in candidates:
            if (row["axis"], row["sign"]) != (grid.axis, grid.side):
                continue
            start, end = np.asarray(row["rect"]).reshape(2, 2)
            span = end - start
            margin = np.minimum(.10, span * .12)
            region = np.all((uv > start + margin) & (uv < end - margin), axis=1).reshape(grid.shape)
            if not region.any():
                continue
            labels, count = ndimage.label(region & free)
            component = np.bincount(labels.ravel(), minlength=count + 1)[1:]
            consistent = float(component.max(initial=0) / region.sum())
            solid_fraction = float(solid[region].mean())
            views = row["supporting_views"]
            valid_size = (span[0] >= .45 and span[1] >= (1.65 if row["kind"] == "Door" else .48))
            accepted = (valid_size and solid_fraction <= .38 and
                        ((views >= 6 and consistent >= .50) or (views >= 3 and consistent >= .83)))
            openings.append(dict(row, accepted=bool(accepted), supported_wall_fraction=solid_fraction,
                                 occluded_fraction=float((occluded[region] >= VIEWS).mean()),
                                 connected_rear_fraction=consistent))
    openings.sort(key=lambda row: (row["accepted"], row["supporting_views"],
                                   row["connected_rear_fraction"]), reverse=True)
    accepted = []
    for row in openings:
        if row["accepted"] and any(row["axis"] == other["axis"] and row["sign"] == other["sign"] and
                                   overlapping_openings(row["rect"], other["rect"]) for other in accepted):
            row["accepted"] = False
            row["duplicate"] = True
        if row["accepted"]:
            accepted.append(row)
    return dict(surfaces=stats, openings=openings, checked_depth_maps=checked_count), people


def overlapping_openings(first, second):
    a, b = np.asarray(first).reshape(2, 2), np.asarray(second).reshape(2, 2)
    intersection = np.prod(np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])))
    smaller = min(np.prod(a[1] - a[0]), np.prod(b[1] - b[0]))
    return box_iou(first, second) > .25 or intersection > .65 * smaller


def keep_scan(scene, room, layout, apertures):
    atlas_keys = {}
    for image, pixels in room.original.items():
        key = len(scene.original)
        atlas_keys[image] = key
        scene.original[key] = pixels
        scene.roughness[key] = .82
    transform = layout.room_from_local.astype(np.float32)
    shift = layout.translation.astype(np.float32)
    surfaces = {name for name in scene.groups if name in scene.evidence}
    removed = dict.fromkeys(sorted(surfaces), 0)
    grids = [grid for grid in surface_grids(layout) if grid.name in surfaces]
    for part in room.parts:
        points = part.position @ transform.T + shift
        tri = points[part.faces]
        centroid = tri.mean(axis=1)
        directions = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals = np.abs(directions) / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9)
        keep = np.ones(len(tri), dtype=bool)
        for grid in grids:
            axis, side = grid.axis, grid.side
            other = [index for index in range(3) if index != axis]
            boundary = grid.points[0, axis]
            offset = (tri[:, :, axis] - boundary) * side
            inward = offset.min(axis=1)
            outward = offset.max(axis=1)
            tolerance = {"Floor": .045, "Ceiling": .073}.get(grid.name, .065)
            within = np.all((centroid[:, other] >= layout.low[other] - .085) &
                            (centroid[:, other] <= layout.high[other] + .085), axis=1)
            aligned = (normals[:, axis] > .81) & (inward >= -tolerance) & (outward <= .28)
            behind_slab = (inward >= (-.025 if grid.name == "Ceiling" else -.008)) & (outward <= .20)
            replace = within & (aligned | behind_slab)
            for aperture in apertures:
                if aperture["axis"] != axis or aperture["sign"] != side:
                    continue
                start, end = np.asarray(aperture["rect"]).reshape(2, 2)
                # Preserve frame edges and geometry seen through the aperture.
                point = centroid[:, [2 - axis, 1]]
                opens = np.all((point >= start - .055) & (point <= end + .055), axis=1)
                replace &= ~opens
            removed[grid.name] += int(np.count_nonzero(replace & keep))
            keep &= ~replace
        if keep.any():
            _scan_part(scene, part, part.faces[keep], atlas_keys[part.image], "Original_scan_details")
    return atlas_keys, removed


def source_cache(scan, holdout):
    complete = [path for path in (scan / "work").iterdir() if path.is_dir() and
                (path / "analysis.json").is_file() and (path / "observations").is_dir() and
                all((path / f"reference-{index:03d}.png").is_file() for index in holdout)]
    if not complete:
        raise ValueError(f"No completed photo and depth cache found for {scan.name}")
    return max(complete, key=lambda path: (path / "analysis.json").stat().st_mtime_ns)


def rebuild(label, args):
    scan = args.queue / label
    mesh = scan / "input/room.glb"
    args.photos = scan / "input/photos.zip"
    manifest_path = scan / "input/cameras.json"
    manifest = json.loads(manifest_path.read_bytes())
    previous = json.loads((scan / "result/repair_report.json").read_bytes())
    holdout = previous["global_holdout"]
    baseline = source_cache(scan, holdout)
    if (manifest.get("schema") != 1 or fingerprint(mesh) != manifest["mesh_sha256"] or
            fingerprint(args.photos) != manifest["archive_sha256"]):
        raise ValueError(f"Mesh and photos do not match the calibrated cameras for {label}")
    cameras = [Camera.from_json(item) for item in manifest["cameras"]]
    destination = args.output / label
    destination.mkdir(parents=True, exist_ok=True)
    source_code = [Path(__file__), ROOT / "gpu.py", ROOT / "structure_scene.py", ROOT / "structure_quality.py",
                   ROOT / "structure_layout.py", ROOT / "pipeline.py", ROOT / "cameras.py",
                   ROOT / "structure_vision.py", ROOT / "architecture_texture.py"]
    settings = (fingerprint(manifest_path), baseline.name, holdout, args.photo_width, args.texture_size,
                [fingerprint(path) for path in source_code])
    signature = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:16]
    work = destination / "work" / signature
    work.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print(f"{label}: {len(cameras)} calibrated photographs", flush=True)
    with run_lock(destination):
        room = Room(mesh)
        layout = fit_layout(room, cameras)
        evidence_path = work / "geometry-evidence.json"
        if evidence_path.is_file():
            evidence = json.loads(evidence_path.read_bytes())
            people = {cameras[int(path.name.split("-")[1])].identifier: path
                      for path in (baseline / "observations").glob("view-*-masks.npz")}
        else:
            evidence, people = measure_architecture(layout, cameras, baseline, holdout)
            atomic_json(evidence_path, evidence)
        marker_path = work / "floor-markers.json"
        if marker_path.is_file():
            markers = [np.asarray(quad) for quad in json.loads(marker_path.read_bytes())]
        else:
            markers = recover_floor_targets(layout, cameras, people, holdout)
            atomic_json(marker_path, [quad.tolist() for quad in markers])
        planes = layout.diagnostics["planes"]
        for plane in planes:
            surface = plane["surface"]
            support = evidence["surfaces"][surface]["supported_fraction"]
            plane["replace"] = (plane["method"] == "scan_plane" and
                                support >= (.13 if surface.startswith("Wall") else .012))
        layout.diagnostics["planes"] = [plane for plane in planes if plane["replace"]]
        apertures = [row for row in evidence["openings"] if row["accepted"] and
                     any(plane["surface"] == f'Wall_{row["axis"]}_{row["sign"]}'
                         for plane in layout.diagnostics["planes"])]
        scene = build_shell(layout, apertures, room.extent, args.texture_size)
        if not scene.parts or not all(item["watertight"] for item in scene.evidence.values()):
            raise ValueError(f"Invalid architectural panels for {label}")
        bake_indices = list(range(len(scene.parts)))
        for name in scene.groups:
            scene.evidence[name].update(evidence["surfaces"][name])
        atlas_keys, removed = keep_scan(scene, room, layout, apertures)
        scene.evidence["Original_scan_details"] = dict(method="original_photogrammetry")
        print(f"{label}: {len(bake_indices)} panels, {len(apertures)} supported openings, "
              f"{sum(removed.values()):,} replaced triangles, {len(markers)} floor targets", flush=True)
        photo_rows = photometric_rows(json.loads((baseline / "analysis.json").read_bytes()), holdout, cameras)
        photo_rows = [row for row in photo_rows if np.all(layout.points(cameras[row["index"]].center) >= layout.low)
                      and np.all(layout.points(cameras[row["index"]].center) <= layout.high)]
        free_vram = available_gpu_memory()
        budget = max(1000, int(free_vram * .62) - 700) if free_vram else 1600
        local_scale = np.linalg.norm(layout.room_from_local[1])
        renderer = Renderer(scene, reference_parts=room.parts, source_tolerance=.095 / local_scale)
        textures = {}
        try:
            print(f'{renderer.ctx.info["GL_RENDERER"]} | {budget} MiB for architectural atlases', flush=True)
            original = _save_original_atlases(room, work / "scan-atlases")
            paths = {atlas_keys[key]: path for key, path in original.items()}
            images, bake_report = bake(renderer, cameras, photo_rows, args, work, budget,
                indices=bake_indices, prepare=lambda camera, photo: mask_architecture(camera, photo, people, markers),
                finish=lambda index, pixels: complete_texture(pixels, scene.groups[index].split("_")[0],
                                                               layout, scene.parts[index], markers))
            paths.update({scene.parts[index].image: path for index, path in images.items()})
            for key in {part.image for part in scene.parts}:
                with Image.open(paths[key]) as image:
                    textures[key] = renderer.texture(image.convert("RGB"))
            metrics, validation, _ = evaluate_scene(baseline, renderer, cameras, args.photos,
                [textures[part.image] for part in scene.parts], holdout, destination / "comparison.jpg")
        finally:
            for texture in textures.values():
                texture.release()
            renderer.close()
        reference, result = metrics["before"], metrics["after"]
        passed = result["ssim"] >= reference["ssim"] - .015 and result["rgb_mae"] <= reference["rgb_mae"] * 1.08
        output = destination / ("room_architecture.glb" if passed else "room_architecture_candidate.glb")
        transform = {key: value for key, value in room.document["nodes"][0].items()
                     if key in ("translation", "rotation", "scale", "matrix")}
        write_glb(scene, transform, paths, output, lit=False)
        atomic_json(destination / "architecture_report.json", dict(
            source_mesh=str(mesh), output=output.name, passed_photo_check=bool(passed),
            photo_width=args.photo_width, texture_size=args.texture_size, input_photos=len(cameras),
            projected_photos=len(photo_rows), holdout=holdout, checked_depth_maps=evidence["checked_depth_maps"],
            dimensions_m=layout.diagnostics["dimensions_m"], plane_estimates=planes, surfaces=scene.evidence,
            openings=evidence["openings"], exported_openings=apertures, removed_triangles=removed,
            masked_floor_targets=len(markers),
            atlases={scene.groups[index]: record for index, record in bake_report.items()},
            metrics=metrics, validation=validation, seconds=round(time.perf_counter() - start, 1)))
        print(f'{label}: {output.name} | SSIM {reference["ssim"]:.3f} -> {result["ssim"]:.3f} | '
              f'coverage {reference["visible_fraction"]:.3f} -> {result["visible_fraction"]:.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", choices=(*SCANS, "all"), nargs="?", default="all")
    parser.add_argument("--queue", type=Path, default=ROOT / "output/repair-queue")
    parser.add_argument("--output", type=Path, default=ROOT / "output/architecture")
    parser.add_argument("--photo-width", type=int, choices=range(640, 4033), metavar="640–4032", default=4032)
    parser.add_argument("--texture-size", type=int, choices=(1024, 2048, 4096, 8192), default=4096)
    parser.add_argument("--prefetch", type=int, choices=range(1, 17), metavar="1–16",
                        default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    args.strength = 1.
    for label in SCANS if args.scan == "all" else (args.scan,):
        rebuild(label, args)


if __name__ == "__main__":
    main()
