"""Convert a published Meshroom scan into camera-bound VLM repair inputs."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import hashlib
import json
import re
import zipfile

import cv2
import numpy as np

from cameras import Camera, alicevision_camera, camera_record, fingerprint
from mesh import Room
from pipeline import ROOT, atomic_json
from structure_layout import world_transform


GLTF_FROM_BLENDER = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
MARKERS = (0, 1, 2)


def load_cameras(sfm):
    document = json.loads(sfm.read_text(encoding="utf-8"))
    poses = {row["poseId"]: row["pose"]["transform"] for row in document["poses"]}
    intrinsics = {row["intrinsicId"]: row for row in document["intrinsics"]}
    rows = []
    names = set()
    for view in sorted(document["views"], key=lambda row: Path(row["path"]).name.casefold()):
        if view["poseId"] not in poses:
            continue
        image = Path(view["path"]).resolve(strict=True)
        member = f"photos/{image.name}"
        if member.casefold() in names:
            raise ValueError(f"The solved project uses duplicate image names: {image.name}")
        names.add(member.casefold())
        rows.append((alicevision_camera(view, intrinsics[view["intrinsicId"]], poses[view["poseId"]], member), image))
    if len(rows) < 12:
        raise ValueError(f"Only {len(rows)} usable camera poses in {sfm}")
    return rows


def _similarity_fit(source, target):
    x, y = (data - data.mean(axis=0) for data in (source, target))
    u, sigma, vt = np.linalg.svd(y.T @ x)
    orient = np.ones(3)
    orient[-1] = np.sign(np.linalg.det(u @ vt))
    rotation = (u * orient) @ vt
    scale = float(sigma @ orient / max(np.sum(x * x), 1e-12))
    origin = target.mean(axis=0) - scale * (rotation @ source.mean(axis=0))
    return scale, rotation, origin


def consistent_similarity(source, target, source_rotation, target_rotation):
    """Register cameras without allowing a few mislocalized views to distort the scale."""
    source, target = np.asarray(source), np.asarray(target)
    if len(source) < 8:
        raise ValueError("Too few shared cameras to transfer the reference scale")

    def inliers(fit):
        scale, rotation, origin = fit
        geom = np.linalg.norm(source @ rotation.T * scale + origin - target, axis=1)
        relative = target_rotation @ rotation @ source_rotation.transpose(0, 2, 1)
        angles = np.rad2deg(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        return (geom < .155) & (angles < 9), geom, angles

    rng = np.random.default_rng(22152)
    selected, best = None, (-1, -np.inf)
    for _ in range(190):
        i = rng.choice(len(source), 4, replace=False)
        candidate = _similarity_fit(source[i], target[i])
        valid, residual, _ = inliers(candidate)
        score = (int(valid.sum()), -float(np.median(residual[valid])) if valid.any() else -np.inf)
        if score > best:
            selected, best = valid, score
    if selected.sum() < max(8, round(.58 * len(source))):
        raise ValueError("The room reconstructions could not be aligned reliably by shared cameras")
    fit = _similarity_fit(source[selected], target[selected])
    valid, error, angle = inliers(fit)
    if valid.sum() < max(8, round(.58 * len(source))) or fit[0] <= 0:
        raise ValueError("Reference alignment failed validation after refinement")
    return fit, dict(shared_cameras=len(source), inlier_cameras=int(valid.sum()),
                     median_center_error_m=float(np.median(error[valid])),
                     median_orientation_error_deg=float(np.median(angle[valid])))


def reference_alignment(rows, reference, reference_photos, mesh):
    world, translation = world_transform(mesh)
    world_rotation = world / np.linalg.norm(world, axis=0)
    pairs = []
    with zipfile.ZipFile(reference_photos) as archive:
        lookup = {Path(camera.member).stem.casefold(): camera for camera in reference}
        for camera, image in rows:
            saved = lookup.get(image.stem.casefold())
            if saved is not None and hashlib.sha256(archive.read(saved.member)).hexdigest() == fingerprint(image):
                pairs.append((camera, saved))
    x = np.array([new.center for new, _ in pairs])
    y = np.array([saved.center @ world.T + translation for _, saved in pairs])
    r1 = np.array([new.rotation for new, _ in pairs])
    r2 = np.array([saved.rotation @ world_rotation.T for _, saved in pairs])
    (scale, rotation, origin), quality = consistent_similarity(x, y, r1, r2)
    return scale * rotation, origin, dict(method="shared_photo_camera_alignment", **quality)


def _detect_markers(camera, encoded):
    image = cv2.imdecode(np.frombuffer(encoded, "u1"), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if image is None:
        raise ValueError(f"Cannot decode {camera.member} for scale calibration")
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), parameters)
    corners, ids, _ = detector.detectMarkers(image)
    scale = np.array([camera.width / image.shape[1], camera.height / image.shape[0]])
    if ids is None:
        return []
    return [(camera, int(i), (p[0].astype("f8") + .5) * scale - .5)
            for p, i in zip(corners, ids.ravel()) if i in MARKERS]


def _triangulate(rows, corner):
    if len(rows) < 6:
        return None
    equations, matrices, observed, focal = [], [], [], []
    for cam, _, pixels in rows:
        image_point = cv2.undistortPoints(pixels[corner].reshape(1, 1, 2),
                                         cam.intrinsics, cam.distortion).ravel()
        projection = cam.view[:3]
        equations.append(projection[:2] - image_point[:, None] * projection[2])
        matrices.append(projection)
        observed.append(image_point)
        focal.append(cam.intrinsics[0, 0])
    equations, matrices, observed = map(np.asarray, (equations, matrices, observed))

    def fit(index):
        _, _, v = np.linalg.svd(equations[index].reshape(-1, 4), full_matrices=False)
        return v[-1, :3] / v[-1, 3] if abs(v[-1, 3]) > 1e-10 else None

    def check(point):
        predicted = matrices[:, :, :3] @ point + matrices[:, :, 3]
        z = predicted[:, 2]
        xy = predicted[:, :2] / np.maximum(z[:, None], 1e-10)
        error = np.linalg.norm(xy - observed, axis=1) * focal
        return (z > 0) & (error < 4.2)

    best = np.zeros(len(rows), dtype=bool)
    for indices in combinations(np.linspace(0, len(rows) - 1, min(22, len(rows)), dtype=int), 2):
        point = fit(list(indices))
        if point is None:
            continue
        valid = check(point)
        if valid.sum() > best.sum():
            best = valid
    if best.sum() >= max(6, len(rows) * .38):
        return fit(best)
    return None


def _squares(rows, get_encoded):
    detected = {marker: [] for marker in MARKERS}
    with ThreadPoolExecutor(max_workers=4) as workers:
        def examine(row):
            return _detect_markers(row[0], get_encoded(row))
        for found in workers.map(examine, rows):
            for item in found:
                detected[item[1]].append(item)
    squares = {}
    for marker, views in detected.items():
        points = [_triangulate(views, i) for i in range(4)]
        if any(point is None for point in points):
            continue
        points = np.asarray(points)
        side = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        if side.min() > 0 and side.max() / side.min() < 1.19:
            squares[marker] = points
    return squares


def _side_length(square):
    return float(np.median(np.linalg.norm(square - np.roll(square, -1, axis=0), axis=1)))


def marker_alignment(rows, reference, reference_photos, mesh, known_side):
    squares = _squares(rows, lambda row: row[1].read_bytes())
    if len(squares) < 2:
        raise ValueError("Could not recover at least two ASI floor markers for a reliable floor plane")
    sizes = {tag: _side_length(points) for tag, points in squares.items()}
    if known_side is not None:
        ratios = [known_side / value for value in sizes.values()]
        method = "measured_marker_side"
    else:
        with zipfile.ZipFile(reference_photos) as archive:
            anchors = _squares([(camera,) for camera in reference], lambda row: archive.read(row[0].member))
        world, _ = world_transform(mesh)
        sides = {tag: _side_length(square @ world.T) for tag, square in anchors.items()}
        ratios = [sides[tag] / sizes[tag] for tag in sorted(squares) if tag in sides]
        method = "shared_printed_marker_size"
    if len(ratios) < 2 or np.ptp(ratios) > .20 * np.median(ratios):
        raise ValueError("Marker sizes disagree. Supply the measured black-square side with --asi-marker-side-m.")
    scale = float(np.median(ratios))
    stack = np.vstack(list(squares.values()))
    _, values, basis = np.linalg.svd(stack - stack.mean(0), full_matrices=False)
    floor_error = values[-1] * scale / np.sqrt(len(stack))
    if floor_error > .035:
        raise ValueError(f"ASI floor markers do not form a stable floor plane ({floor_error:.3f} m)")
    up = basis[-1]
    bottom = stack.mean(0)
    center = np.median([camera.center for camera, _ in rows], axis=0)
    if (center - bottom) @ up < 0:
        up = -up
    zero = squares[min(squares)]
    right = zero[1] - zero[0]
    right -= up * (right @ up)
    right /= np.linalg.norm(right)
    rotation = np.stack((right, up, np.cross(right, up)))
    origin = -scale * rotation @ bottom
    return scale * rotation, origin, dict(method=method, marker_ids=sorted(squares),
                                          floor_error_m=float(floor_error), scale_m_per_unit=scale)


def mesh_sources(obj):
    """Check the Wavefront dependencies without loading the full mesh into memory."""
    with obj.open("rb") as stream:
        header = stream.read(65536)
    match = re.search(rb"(?m)^mtllib[ \t]+([^\r\n]+)", header)
    if not match:
        raise ValueError(f"Material library is missing from {obj}")
    material = obj.with_name(match.group(1).decode("utf-8").strip())
    diffuse_textures = []
    for line in material.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("map_Kd "):
            image = Path(line.removeprefix("map_Kd ").strip())
            diffuse_textures.append((material.parent / image).resolve())
    if not diffuse_textures or any(not p.is_file() or p.stat().st_size == 0 for p in diffuse_textures):
        raise ValueError(f"Published color textures are incomplete: {material}")
    return [obj, material, *dict.fromkeys(diffuse_textures)]


def import_project(obj, sfm, folder, blender, reference_mesh, reference_manifest, reference_photos,
                   alignment_method, measured_side, invoke):
    inputs = mesh_sources(obj)
    rows = load_cameras(sfm)
    exporter = ROOT / "blender_meshroom_export.py"
    basis_key = dict(converter=fingerprint(Path(__file__)), exporter=fingerprint(exporter),
                     blender=str(blender), mode=alignment_method, measured_marker_side=measured_side,
                     cameras=fingerprint(sfm), reference_cameras=fingerprint(reference_manifest),
                     reference_mesh=fingerprint(reference_mesh),
                     assets=[(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in inputs],
                     photos=[(str(p), p.stat().st_size, p.stat().st_mtime_ns) for _, p in rows])
    folder.mkdir(parents=True, exist_ok=True)
    glb, archive, manifest = (folder / value for value in ("room.glb", "photos.zip", "cameras.json"))
    recorded = folder / "import.json"
    if recorded.is_file() and all(p.is_file() for p in (glb, archive, manifest)):
        metadata = json.loads(recorded.read_text(encoding="utf-8"))
        if (metadata.get("signature") == json.loads(json.dumps(basis_key)) and
                fingerprint(glb) == metadata.get("mesh_sha256") and fingerprint(archive) == metadata.get("archive_sha256")
                and fingerprint(manifest) == metadata.get("manifest_sha256")):
            return glb, archive, manifest, metadata
    reference_data = json.loads(reference_manifest.read_text(encoding="utf-8"))
    if basis_key["reference_mesh"] != reference_data["mesh_sha256"]:
        raise ValueError("Reference GLB and calibrated reference manifest do not match")
    if fingerprint(reference_photos) != reference_data["archive_sha256"]:
        raise ValueError("Reference photos and calibrated reference manifest do not match")
    reference = [Camera.from_json(data) for data in reference_data["cameras"]]
    room = Room(reference_mesh)
    if alignment_method == "shared_cameras":
        world, origin, audit = reference_alignment(rows, reference, reference_photos, room)
    else:
        world, origin, audit = marker_alignment(rows, reference, reference_photos, room, measured_side)
    del room
    # Blender's exporter converts object-local coordinates from Z-up to glTF Y-up.
    blender_from_obj = np.eye(4)
    blender_from_obj[:3, :3] = GLTF_FROM_BLENDER.T @ world @ GLTF_FROM_BLENDER
    blender_from_obj[:3, 3] = GLTF_FROM_BLENDER.T @ origin
    calibration = folder / "blender-transform.json"
    atomic_json(calibration, dict(obj_to_blender_m=blender_from_obj.tolist()))
    temporary = folder / "room.partial.glb"
    invoke([str(blender), "--background", "--factory-startup", "--python-exit-code", "11",
            "--python", str(exporter), "--", str(obj), str(calibration), str(temporary)])
    converted = Room(temporary)
    imported_world, imported_origin = world_transform(converted)
    if not np.allclose(imported_world, world, atol=2e-4, rtol=2e-4) or not np.allclose(imported_origin, origin, atol=2e-4):
        raise ValueError("GLB export changed the calibrated coordinate system")
    del converted
    temporary.replace(glb)
    photo_partial = archive.with_suffix(".partial")
    with zipfile.ZipFile(photo_partial, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as output:
        for camera, photo in rows:
            output.write(photo, camera.member)
    photo_partial.replace(archive)
    mesh_sha, archive_sha = fingerprint(glb), fingerprint(archive)
    atomic_json(manifest, dict(schema=1, mesh_sha256=mesh_sha, archive_sha256=archive_sha,
                               unique_photos=len(rows), excluded_by_calibration=0,
                               cameras=[camera_record(camera) for camera, _ in rows]))
    data = dict(signature=basis_key, mesh_sha256=mesh_sha, archive_sha256=archive_sha,
                manifest_sha256=fingerprint(manifest), calibration=audit, registered_photos=len(rows))
    atomic_json(recorded, data)
    return glb, archive, manifest, data
