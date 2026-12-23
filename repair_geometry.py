"""Evidence-limited surface regularization and component completion."""

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse

from pipeline import photo_metrics
from structure_scene import fit_furniture, normalized_template, place
from structure_vision import Track, project


COMPONENT_MAP = {
    "Chair": {"seat": (0,), "backrest": (1,), "base": (2, 3, 4), "leg": (2, 3, 4), "armrest": (5, 6)},
    "Desk": {"tabletop": (0,), "leg": (1, 2, 3, 4)},
    "Divider": {"divider_panel": (0,)},
    "Monitor": {"monitor_screen": (0,), "monitor_stand": (1, 2), "base": (1, 2)},
    "Cabinet": {"cabinet_panel": ()},
}


@dataclass
class Change:
    indices: np.ndarray
    before: np.ndarray
    after: np.ndarray


class WeldedScan:
    """A shared adjacency map for smoothing across UV splits without changing topology."""

    def __init__(self, parts):
        counts = np.cumsum([len(part.position) for part in parts])
        positions, inverse = np.unique(np.concatenate([part.position for part in parts]),
                                       axis=0, return_inverse=True)
        self.positions = positions
        self.mapping = np.split(inverse.astype("i4"), counts[:-1])
        size = len(positions)
        self.normals = np.zeros_like(positions)
        mass = np.zeros(size, "f4")
        face_sets = []
        for part, mapping in zip(parts, self.mapping):
            face = mapping[part.faces]
            keep = (face[:, 0] != face[:, 1]) & (face[:, 1] != face[:, 2]) & (face[:, 2] != face[:, 0])
            face = face[keep]
            xyz = positions[face]
            normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            area = np.linalg.norm(normal, axis=1)
            for column in range(3):
                np.add.at(self.normals, face[:, column], normal)
                np.add.at(mass, face[:, column], area)
            face_sets.append(face)
        faces = np.concatenate(face_sets)
        graph = sparse.coo_matrix((np.ones(faces.size, bool), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
                                 shape=(size, size)).tocsr()
        self.neighbors = graph.maximum(graph.T).astype("f4")
        self.degree = np.diff(self.neighbors.indptr)
        norm = np.linalg.norm(self.normals, axis=1)
        self.normals /= np.maximum(norm[:, None], 1e-20)
        self.coherence = norm / np.maximum(mass, 1e-20)

    def supported(self, points, rows, units_per_meter):
        low, high = np.quantile(points, [.015, .985], axis=0)
        margin = .045 * units_per_meter
        box = np.all((self.positions >= low - margin) & (self.positions <= high + margin), axis=1)
        ids = np.flatnonzero(box & (self.degree >= 5) & (self.coherence >= .87))
        votes, opposed = np.zeros(len(ids), "i2"), np.zeros(len(ids), "i2")
        for row in rows:
            xy, z = project(row.camera, self.positions[ids])
            w, h = row.camera.width, row.camera.height
            valid = (z > .03) & (xy[:, 0] >= 2) & (xy[:, 0] < w - 2) & (xy[:, 1] >= 2) & (xy[:, 1] < h - 2)
            visible = np.flatnonzero(valid)
            x, y = np.rint(xy[visible]).astype(int).T
            depth = row.depth[y, x]
            near = (depth > 0) & (np.abs(depth - z[visible]) < .052 * units_per_meter)
            visible, x, y = visible[near], x[near], y[near]
            safe = cv2.erode(row.mask.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
            outside = ~cv2.dilate(row.mask.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
            votes[visible] += safe[y, x]
            opposed[visible] += outside[y, x]
        return ids[(votes >= 2) & (votes > opposed * 2)]

    def proposals(self, points, rows, units_per_meter, excluded):
        ids = self.supported(points, rows, units_per_meter)
        ids = ids[~excluded[ids]]
        if len(ids) < 24:
            return []
        graph = self.neighbors[ids]
        mean = (graph @ self.positions) / self.degree[ids, None]
        positions, normals = self.positions[ids], self.normals[ids]
        residual = np.einsum("ij,ij->i", mean - positions, normals)
        creases = np.clip((self.coherence[ids] - .87) / .13, 0, 1)
        proposals = []
        for strength, cap in ((.37, .005), (.63, .011)):
            delta = (np.clip(residual * strength, -cap * units_per_meter, cap * units_per_meter)
                     * creases)[:, None] * normals
            active = np.linalg.norm(delta, axis=1) > .00015 * units_per_meter
            if active.sum() < 24:
                continue
            temporary = sparse.coo_matrix((delta[active].ravel(),
                (np.repeat(ids[active], 3), np.tile(np.arange(3), active.sum()))),
                shape=(len(self.positions), 3)).tocsr()
            neighbor_delta = (graph @ temporary).toarray() / self.degree[ids, None]
            after_residual = residual + np.einsum("ij,ij->i", neighbor_delta - delta, normals)
            gain = 1 - np.mean(np.abs(after_residual)) / max(np.mean(np.abs(residual)), 1e-12)
            if gain > .035:
                proposals.append((Change(ids[active], positions[active].copy(),
                                         (positions[active] + delta[active]).astype("f4")), float(gain)))
        return proposals

    def update(self, change, parts, renderer, reverse=False):
        self.positions[change.indices] = change.before if reverse else change.after
        touched = {}
        affected_positions = np.zeros(len(self.positions), bool)
        affected_positions[change.indices] = True
        for number, (part, mapping) in enumerate(zip(parts, self.mapping)):
            affected = affected_positions[mapping]
            if not np.any(affected):
                continue
            if not part.position.flags.writeable:
                part.position = part.position.copy()
            part.position[affected] = self.positions[mapping[affected]]
            renderer.refresh_geometry(number, part)
            touched[number] = np.flatnonzero(np.any(affected[part.faces], axis=1))
        return touched


def capture_views(renderer, rows, photos):
    samples = []
    for row in rows:
        data = cv2.imdecode(np.fromfile(photos[row.frame], "u1"), cv2.IMREAD_COLOR)
        if data is None:
            continue
        photo = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
        before = renderer.render(row.camera)
        depth = renderer.read_depth(row.camera)
        mask = cv2.dilate(row.mask.astype("u1"), np.ones((7, 7), "u1")).astype(bool)
        if mask.sum() >= 140:
            samples.append((row, photo, before, depth, mask))
    return samples


def test_smoothing(renderer, samples, units_per_meter):
    findings = []
    for row, photo, before, depth_before, region in samples:
        after = renderer.render(row.camera)
        depth_after = renderer.read_depth(row.camera)
        clear = region & (depth_before > 0) & (depth_after > 0) & (row.depth > 0)
        if clear.sum() < 120:
            continue
        old_metric = photo_metrics(before, photo, region)
        new_metric = photo_metrics(after, photo, region)
        depth_old = np.mean(np.minimum(abs(depth_before[clear] - row.depth[clear]), .12 * units_per_meter))
        depth_new = np.mean(np.minimum(abs(depth_after[clear] - row.depth[clear]), .12 * units_per_meter))
        findings.append(dict(frame=row.frame, ssim_delta=new_metric["ssim"] - old_metric["ssim"],
                             depth_error_delta_m=float((depth_new - depth_old) / units_per_meter),
                             visibility_delta=new_metric["visible_fraction"] - old_metric["visible_fraction"]))
    accepted = bool(len(findings) >= 2 and
                    np.mean([f["ssim_delta"] for f in findings]) >= -.004 and
                    min(f["ssim_delta"] for f in findings) >= -.024 and
                    max(f["depth_error_delta_m"] for f in findings) <= .004 and
                    min(f["visibility_delta"] for f in findings) >= -.009)
    return accepted, findings


def _geometry_parts(kind, pose, component, layout):
    components = COMPONENT_MAP.get(kind, {}).get(component, ())
    positions, normals, uv, faces = place(normalized_template(kind), *pose)
    for index in components:
        begin = index * 24
        selection = slice(begin, begin + 24)
        triangle_faces = faces[index * 12:(index + 1) * 12] - begin
        subset_uv = uv[selection].copy()
        uv_low, uv_high = subset_uv.min(axis=0), subset_uv.max(axis=0)
        subset_uv = .035 + .93 * (subset_uv - uv_low) / np.maximum(uv_high - uv_low, .001)
        vertices = positions[selection]
        yield index, vertices, (layout.local(vertices).astype("f4"),
                               layout.normal_to_local(normals[selection]).astype("f4"),
                               subset_uv.astype("f4"), triangle_faces.astype("u4"))


def complete_component(renderer, rows, checks, kind, layout, component, existing_parts):
    """Admit a template component only where the scan has a measured visibility gap."""
    if component not in COMPONENT_MAP.get(kind, {}) or len(rows) < 3 or len(checks) < 2:
        return [], []
    fit = fit_furniture(Track(kind, rows), layout)
    if fit is None or fit["training_iou"] < .40 or fit["heldout_iou"] < .29:
        return [], []
    units_per_meter = 1. / np.linalg.norm(layout.room_from_local[1])
    data = {}
    accepted, failures = [], []
    for index, vertices, geom in _geometry_parts(kind, fit["pose"], component, layout):
        if np.any(vertices < layout.low - .045) or np.any(vertices > layout.high + .045):
            failures.append(dict(component=index, decision="outside_envelope"))
            continue
        lower, upper = vertices.min(0), vertices.max(0)
        collision = False
        for lo, hi in existing_parts:
            size = np.prod(upper - lower)
            overlap = np.prod(np.maximum(0, np.minimum(hi, upper) - np.maximum(lo, lower)))
            collision |= overlap > .30 * max(size, 1e-8)
        if collision:
            failures.append(dict(component=index, decision="overlaps_accepted_geometry"))
            continue
        evidence = defaultdict(list)
        for name, observations in (("proposal", rows), ("validation", checks)):
            for row in observations:
                if row.frame not in data:
                    data[row.frame] = renderer.read_depth(row.camera)
                scene = data[row.frame]
                candidate = renderer.part_depth(row.camera, geom[0], geom[3])
                visible = (candidate > 0) & ((scene <= 0) | (candidate < scene - .022 * units_per_meter))
                area = int(visible.sum())
                if area < 32:
                    continue
                mask = cv2.dilate(row.mask.astype("u1"), np.ones((3, 3), "u1")).astype(bool)
                close_depth = (row.depth > 0) & (abs(candidate - row.depth) <= .082 * units_per_meter)
                support = int((visible & row.mask & close_depth).sum())
                precision = float((visible & mask).sum() / area)
                evidence[name].append(dict(frame=row.frame, added_pixels=area, mask_precision=precision,
                                           corroborated_depth_pixels=support))
        passed = {}
        for name in ("proposal", "validation"):
            passed[name] = [row for row in evidence[name] if row["mask_precision"] >= .84
                            and row["corroborated_depth_pixels"] >= max(14, .18 * row["added_pixels"])]
        record = dict(component=index, candidate_fit_iou=fit["heldout_iou"], evidence=dict(evidence))
        if len(passed["proposal"]) >= 2 and len(passed["validation"]) >= 2 and all(
                row["mask_precision"] >= .66 for row in evidence["validation"]):
            accepted.append(dict(geometry=geom, source_frames=[row["frame"] for row in passed["proposal"]],
                                 qc=record))
            existing_parts.append((lower, upper))
        else:
            failures.append(dict(record, decision="insufficient_multiview_support"))
    return accepted, failures
