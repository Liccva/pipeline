"""Metric Manhattan reconstruction from area-weighted scan evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation


@dataclass
class Layout:
    room_from_local: np.ndarray
    translation: np.ndarray
    low: np.ndarray
    high: np.ndarray
    diagnostics: dict

    def points(self, local):
        return local @ self.room_from_local.T + self.translation

    def local(self, points):
        return (points - self.translation) @ np.linalg.inv(self.room_from_local).T

    def normal_to_local(self, normals):
        unit = normals @ self.room_from_local
        return unit / np.maximum(np.linalg.norm(unit, axis=-1, keepdims=True), 1e-9)

    @property
    def size(self):
        return self.high - self.low


def world_transform(room):
    node = room.document["nodes"][0]
    if "matrix" in node:
        matrix = np.asarray(node["matrix"]).reshape(4, 4).T
        return matrix[:3, :3], matrix[:3, 3]
    rotation = Rotation.from_quat(node.get("rotation", (0, 0, 0, 1))).as_matrix()
    return rotation @ np.diag(node.get("scale", (1, 1, 1))), np.asarray(node.get("translation", (0, 0, 0)))


def surface_evidence(room, count=140_000):
    rng = np.random.default_rng(22051)
    samples, normals, weights = [], [], []
    face_count = sum(len(part.faces) for part in room.parts)
    for part in room.parts:
        tri = part.position[part.faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cross, axis=1) * 0.5
        if area.sum() <= 0:
            continue
        n = max(1, round(count * len(tri) / face_count))
        cumulative = np.cumsum(area, dtype=np.float64)
        choice = np.searchsorted(cumulative, (np.arange(n) + rng.random(n)) * cumulative[-1] / n)
        chosen = tri[choice]
        uv = rng.random((n, 2))
        uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
        samples.append(chosen[:, 0] + ((chosen[:, 1:] - chosen[:, :1]) * uv[:, :, None]).sum(axis=1))
        normals.append(cross[choice] / (2 * area[choice, None]))
        weights.append(np.full(n, cumulative[-1] / n))
    if not samples:
        raise ValueError("The scan has no finite surface evidence")
    return np.concatenate(samples), np.concatenate(normals), np.concatenate(weights)


def plane_candidates(points, weights, coordinate, mask, pitch):
    values, picked = points[mask], weights[mask]
    if len(values) < 25:
        return []
    coord = values[:, coordinate]
    lower = np.floor(coord.min() / pitch) * pitch
    bins = np.floor((coord - lower) / pitch).astype(int)
    hist = gaussian_filter1d(np.bincount(bins, weights=picked).astype(float), 0.85)
    peak_ids = list(find_peaks(np.r_[0, hist, 0], distance=3)[0] - 1)
    if not peak_ids:
        peak_ids = [int(hist.argmax())]
    results = []
    for peak in sorted(peak_ids, key=lambda i: hist[i], reverse=True)[:16]:
        close = np.abs(coord - (lower + (peak + 0.5) * pitch)) < 1.65 * pitch
        nearby = values[close]
        if len(nearby) < 25:
            continue
        score = float(picked[close].sum())
        off = float(np.average(nearby[:, coordinate], weights=picked[close]))
        spread = np.quantile(nearby, 0.9, axis=0) - np.quantile(nearby, 0.1, axis=0)
        median = float(np.median(np.abs(nearby[:, coordinate] - off)))
        results.append((off, score, spread, median))
    return results


def _choose_wall(points, normals, weights, centers, axis, sign, floor, ceiling):
    side = points[:, axis] * sign
    camera_edge = np.quantile(centers[:, axis] * sign, 0.985)
    lower = max(camera_edge + 0.12, np.quantile(side, 0.53))
    vertical = ((np.abs(normals[:, axis]) > 0.94) & (side >= lower)
                & (points[:, 1] > floor + 0.24) & (points[:, 1] < ceiling + 0.1))
    tracks = plane_candidates(points, weights, axis, vertical, 0.034)
    tangential = 2 - axis
    admissible = [(offset, support, span, residual) for offset, support, span, residual in tracks
                  if offset * sign >= lower and span[tangential] >= 0.75 and span[1] >= 0.45]
    if admissible:
        offset, support, span, residual = max(
            admissible, key=lambda p: p[1] * min(p[2][tangential], 4) * min(p[2][1], 2)
            * np.exp(-max(p[0] * sign - camera_edge - 1.9, 0) * 0.42))
        return offset, dict(method="scan_plane", weighted_support=support, median_residual_m=residual,
                            vertical_span_m=float(span[1]), horizontal_span_m=float(span[tangential]))
    offset = sign * max(camera_edge + 0.42, float(np.quantile(side, 0.985)))
    return offset, dict(method="inferred_enclosure", weighted_support=0.0, median_residual_m=None)


def fit_layout(room, cameras, prior=None, margin=0.0):
    positions, normals, weights = surface_evidence(room)
    transform, offset = world_transform(room)
    points = positions @ transform.T + offset
    normals = normals @ np.linalg.inv(transform)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    centers = np.asarray([camera.center for camera in cameras]) @ transform.T + offset
    wall = ((np.abs(normals[:, 1]) < 0.18) & (points[:, 1] > 0.30) & (points[:, 1] < 3.5))
    rays = np.arctan2(normals[wall, 2], normals[wall, 0])
    angle_grid = np.linspace(0, np.pi / 2, 451, endpoint=False)
    bins = np.rint(rays % (np.pi / 2) * len(angle_grid) / (np.pi / 2)).astype(int) % len(angle_grid)
    preference = gaussian_filter1d(np.bincount(bins, weights=weights[wall], minlength=len(angle_grid)),
                                   8, mode="wrap")
    yaw = angle_grid[int(preference.argmax())]
    if yaw >= np.pi / 4:
        yaw -= np.pi / 2
    c, s = np.cos(yaw), np.sin(yaw)
    basis = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    aligned, directions, cameras_aligned = points @ basis.T, normals @ basis.T, centers @ basis.T
    horizontal = np.abs(directions[:, 1]) > 0.975
    camera_y = np.quantile(centers[:, 1], [0.05, 0.95])
    floor_rows = plane_candidates(aligned, weights, 1, horizontal & (aligned[:, 1] < camera_y[0] - 0.55), 0.017)
    if not floor_rows:
        raise ValueError("A supported floor plane could not be recovered")
    floor, floor_area, _, floor_residual = max(floor_rows, key=lambda item: item[1])
    roof_rows = plane_candidates(aligned, weights, 1, horizontal & (aligned[:, 1] > camera_y[1] + 0.30), 0.032)
    roof_rows = [item for item in roof_rows if min(item[2][[0, 2]]) >= 1.3 and item[0] - floor >= 2.0]
    if roof_rows:
        ceiling, roof_area, span, ceiling_residual = max(
            roof_rows, key=lambda item: item[1] * np.prod(item[2][[0, 2]]))
        ceiling_method = "scan_plane"
    else:
        ceiling = max(floor + 2.45, float(np.quantile(aligned[:, 1], 0.997)))
        roof_area, ceiling_residual, ceiling_method = 0.0, None, "inferred_enclosure"
    if prior is not None and len(prior):
        # Monocular predictions complement the scan only after aligning to metric multiview depth.
        predicted = (prior[:, :3] @ transform.T + offset) @ basis.T
        predicted_norm = prior[:, 3:] @ np.linalg.inv(transform) @ basis.T
        predicted_norm /= np.maximum(np.linalg.norm(predicted_norm, axis=1, keepdims=True), 1e-12)
        eligible = ((predicted[:, 1] >= floor - .14) & (predicted[:, 1] <= ceiling + .16))
        aligned = np.vstack((aligned, predicted[eligible]))
        directions = np.vstack((directions, predicted_norm[eligible]))
        low_weight = weights.sum() * 0.12 / max(1, eligible.sum())
        weights = np.concatenate((weights, np.full(int(eligible.sum()), low_weight)))
    low, high = np.array([0.0, floor, 0.0]), np.array([0.0, ceiling, 0.0])
    diagnostics = dict(manhattan_yaw_deg=float(np.degrees(yaw)), planes=[
        dict(surface="Floor", method="scan_plane", offset_m=floor, weighted_support=floor_area,
             median_residual_m=floor_residual),
        dict(surface="Ceiling", method=ceiling_method, offset_m=ceiling, weighted_support=roof_area,
             median_residual_m=ceiling_residual)])
    for axis in (0, 2):
        for sign in (-1, 1):
            plane, evidence = _choose_wall(aligned, directions, weights, cameras_aligned, axis, sign, floor, ceiling)
            plane += margin * sign
            (low if sign < 0 else high)[axis] = plane
            diagnostics["planes"].append(dict(surface=f"Wall_{axis}_{sign}", offset_m=plane, **evidence))
    if np.any(high - low < (1.5, 2.0, 1.5)) or np.any(high - low > (35, 8, 35)):
        raise ValueError("The fitted room enclosure is outside plausible physical dimensions")
    camera_inside = np.all((cameras_aligned >= low - 0.015) & (cameras_aligned <= high + 0.015), axis=1)
    diagnostics.update(dimensions_m=(high - low).tolist(), room_area_m2=float(np.prod((high - low)[[0, 2]])),
                       camera_inside_fraction=float(camera_inside.mean()), wall_angle_deg=90.0,
                       prior_points=0 if prior is None else len(prior))
    if camera_inside.mean() < 0.92:
        raise ValueError("The estimated shell would occlude more than 8% of calibrated cameras")
    return Layout(basis @ transform, basis @ offset, low, high, diagnostics)
