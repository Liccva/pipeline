"""Orient a scan, derive metric scale and constrain its principal room faces."""

from copy import deepcopy
import json

import numpy as np

from meshroom_repair_input import _side_length, _squares
from structure_layout import fit_layout, plane_candidates, surface_evidence


FIELDS = ("width_m", "length_m", "height_m", "marker_side_m", "ab_m", "ac_m")


def read_measurements(path):
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Measurements must be a JSON object")
    extra = set(payload) - set(FIELDS)
    if extra:
        raise ValueError("Unknown measurements: " + ", ".join(sorted(extra)))
    result = {}
    for key, value in payload.items():
        if value is None:
            continue
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive measurement in metres")
        result[key] = float(value)
    if not result:
        raise ValueError("Set at least one physical room or ArUco measurement in metres")
    if "width_m" in result and "length_m" in result and result["width_m"] > result["length_m"]:
        raise ValueError("Use width_m for the shorter room side and length_m for the longer one")
    return result


def set_world(room, linear, offset):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = linear, offset
    node = room.document["nodes"][0]
    for key in ("translation", "rotation", "scale"):
        node.pop(key, None)
    node["matrix"] = matrix.T.ravel().tolist()


def _axes(up, reference):
    across = reference - up * (reference @ up)
    across /= np.linalg.norm(across)
    return np.stack((across, up, np.cross(across, up)))


def marker_alignment(rows, measurements):
    squares = _squares(rows, lambda row: row[1].read_bytes())
    centers = {tag: quad.mean(axis=0) for tag, quad in squares.items()}
    scales = []
    if "marker_side_m" in measurements:
        scales.extend(measurements["marker_side_m"] / _side_length(quad) for quad in squares.values())
    for key, tags in (("ab_m", (0, 1)), ("ac_m", (0, 2))):
        if key in measurements and all(tag in centers for tag in tags):
            distance = np.linalg.norm(centers[tags[0]] - centers[tags[1]])
            if distance > 1e-9:
                scales.append(measurements[key] / distance)
    if not squares or not scales:
        raise ValueError("The measured floor markers could not be triangulated in at least six calibrated views")
    scale = float(np.median(scales))
    if np.ptp(scales) > .14 * scale:
        raise ValueError("Marker sizes and distances disagree by more than 14 percent")
    positions = np.vstack(list(squares.values()))
    origin = positions.mean(axis=0)
    _, singular, basis = np.linalg.svd(positions - origin, full_matrices=False)
    error = float(singular[-1] * scale / np.sqrt(len(positions)))
    if error > .035:
        raise ValueError("The marked points do not form a stable floor plane")
    up = basis[-1]
    camera_center = np.median([camera.center for camera, _ in rows], axis=0)
    if (camera_center - origin) @ up < 0:
        up = -up
    anchor = squares[min(squares)]
    axes = _axes(up, anchor[1] - anchor[0])
    return scale * axes, -scale * axes @ origin, dict(method="measured_aruco", scale_m_per_unit=scale,
        marker_ids=sorted(squares), floor_residual_m=error)


def scan_alignment(room, cameras, measurements):
    points, normals, weights = surface_evidence(room, count=85_000)
    centers = np.asarray([camera.center for camera in cameras])
    camera_up = -np.asarray([camera.rotation[1] for camera in cameras]).mean(axis=0)
    if np.linalg.norm(camera_up) > 1e-9:
        camera_up /= np.linalg.norm(camera_up)
    values, vectors = np.linalg.eigh(np.cov(centers, rowvar=False))
    camera_plane = vectors[:, values.argmin()]
    if camera_plane @ camera_up < 0:
        camera_plane = -camera_plane
    toward = np.where((normals @ camera_plane)[:, None] >= 0, normals, -normals)
    # Compare broad wall/floor normal clusters. Camera heights favour the floor normal.
    cells = np.rint(toward * 6.).astype(np.int32)
    _, code = np.unique(cells, axis=0, return_inverse=True)
    top = np.argsort(np.bincount(code, weights=weights))[-14:]
    hypotheses = []
    for cluster in top:
        selection = code == cluster
        up = np.average(toward[selection], weights=weights[selection], axis=0)
        up /= np.linalg.norm(up)
        normal_points = np.abs(normals @ up) >= .965
        aligned_normals = np.where((normals[normal_points] @ up)[:, None] > 0, normals[normal_points],
                                   -normals[normal_points])
        up = np.average(aligned_normals, weights=weights[normal_points], axis=0)
        up /= np.linalg.norm(up)
        if np.linalg.norm(camera_up) > .20 and up @ camera_up < 0:
            up = -up
        anchor = np.eye(3)[np.abs(up).argmin()]
        axes = _axes(up, anchor)
        local = points @ axes.T
        heights = centers @ up
        cam_min, cam_max = np.quantile(heights, [.05, .95])
        total_span = np.ptp(np.quantile(local[:, 1], [.01, .99]))
        if total_span <= 1e-8:
            continue
        bottom = plane_candidates(local, weights, 1, normal_points & (local[:, 1] < cam_min - .07 * total_span),
                                  .010 * total_span)
        top_rows = plane_candidates(local, weights, 1, normal_points & (local[:, 1] > cam_max + .045 * total_span),
                                    .012 * total_span)
        if not bottom or not top_rows:
            continue
        floor, ground_area, _, _ = max(bottom, key=lambda row: row[1])
        ceiling, roof_area, _, _ = max(top_rows, key=lambda row: row[1])
        height = ceiling - floor
        if height < .36 * total_span or (cam_max - cam_min) > .62 * height:
            continue
        verticality = abs(up @ camera_plane)
        visual_up = max(.04, float(up @ camera_up))
        confidence = (ground_area + roof_area) / max(weights.sum(), 1e-12)
        score = confidence * (1 + verticality**3) * (.6 + .5 * visual_up)
        hypotheses.append((score, axes, floor, ceiling, verticality))
    if not hypotheses:
        raise ValueError("The scan did not support a floor and a ceiling. Use measured floor ArUco targets or wider photos.")
    _, axes, floor, ceiling, upright = max(hypotheses, key=lambda row: row[0])
    temporary_scale = measurements.get("height_m", 2.70) / (ceiling - floor)
    linear, offset = axes * temporary_scale, np.array([0., -floor * temporary_scale, 0.])
    set_world(room, linear, offset)
    nominal = fit_layout(room, cameras)
    horizontal = np.sort(nominal.size[[0, 2]])
    nominal_extents = dict(width_m=horizontal[0], length_m=horizontal[1], height_m=nominal.size[1])
    ratios = [measurements[key] / nominal_extents[key] for key in ("width_m", "length_m", "height_m")
              if key in measurements]
    if not ratios:
        raise ValueError("Room dimensions are required when the scale cannot be recovered from ArUco")
    multiplier = float(np.median(ratios))
    if np.ptp(ratios) > .21 * multiplier:
        raise ValueError("The supplied room dimensions disagree with the measured aspect ratio of the scan")
    return linear * multiplier, offset * multiplier, dict(method="scan_planes_and_room_measurements",
        scale_m_per_unit=float(temporary_scale * multiplier), camera_plane_alignment=float(upright))


def calibrate(room, rows, measurements):
    cameras = [camera for camera, _ in rows]
    marker_error = None
    if any(key in measurements for key in ("marker_side_m", "ab_m", "ac_m")):
        try:
            linear, offset, audit = marker_alignment(rows, measurements)
        except ValueError as error:
            if not any(key in measurements for key in ("width_m", "length_m", "height_m")):
                raise
            marker_error = str(error)
            linear, offset, audit = scan_alignment(room, cameras, measurements)
    else:
        linear, offset, audit = scan_alignment(room, cameras, measurements)
    set_world(room, linear, offset)
    if marker_error:
        audit["marker_calibration_error"] = marker_error
    return audit


def constrain_room(layout, cameras, measurements):
    result = deepcopy(layout)
    span = layout.size
    width_axis, length_axis = sorted((0, 2), key=lambda axis: span[axis])
    requested = [(width_axis, "width_m"), (length_axis, "length_m"), (1, "height_m")]
    changes = {}
    for axis, key in requested:
        if key not in measurements:
            continue
        target = measurements[key]
        delta = target - span[axis]
        if abs(delta) > max(.32, .12 * span[axis]):
            raise ValueError(f"{key} differs from the scan by {abs(delta):.2f} m; verify the measurement")
        if axis == 1:
            result.high[axis] += delta
        else:
            result.low[axis] -= delta / 2
            result.high[axis] += delta / 2
        changes[key] = dict(scan_m=float(span[axis]), entered_m=target)
        for plane in result.diagnostics["planes"]:
            name = plane["surface"]
            if axis == 1 and name == "Ceiling":
                plane.update(offset_m=float(result.high[axis]), measurement_used=True)
            elif name.startswith(f"Wall_{axis}_"):
                boundary = result.low if name.endswith("_-1") else result.high
                plane.update(offset_m=float(boundary[axis]), measurement_used=True)
    centers = result.points(np.asarray([camera.center for camera in cameras]))
    coverage = np.mean(np.all((centers >= result.low - .03) & (centers <= result.high + .03), axis=1))
    if coverage < .92:
        raise ValueError("The measured dimensions would place too many cameras outside the room")
    result.diagnostics.update(dimensions_m=result.size.tolist(), applied_measurements=changes,
                              camera_inside_fraction=float(coverage))
    return result
