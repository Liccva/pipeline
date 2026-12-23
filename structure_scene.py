"""Build, fit and export editable structural parts and furniture."""

from dataclasses import dataclass, field
from itertools import product
import json
import shutil
import struct

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from mesh import Primitive
from structure_vision import MINIMUM, MAXIMUM, project


COLORS = {"Floor": (178, 171, 153), "Ceiling": (64, 65, 66), "Wall": (181, 179, 172),
          "Desk": (131, 105, 78), "Chair": (58, 56, 54), "Sofa": (145, 130, 111),
          "Cabinet": (124, 101, 78), "Monitor": (44, 45, 47), "Divider": (136, 129, 117)}
ROUGHNESS = {"Floor": .72, "Ceiling": .90, "Wall": .94, "Desk": .57, "Chair": .65,
             "Sofa": .87, "Cabinet": .62, "Monitor": .38, "Divider": .89}


@dataclass
class Scene:
    extent: float
    parts: list = field(default_factory=list)
    original: dict = field(default_factory=dict)
    trusted_colors: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    roughness: dict = field(default_factory=dict)

    def add(self, part, name, trusted):
        self.parts.append(part)
        self.groups.append(name)
        self.trusted_colors.append(trusted)

    def add_surface(self, name, kind, geom, layout, texture_size, evidence):
        vertices, normals, uv, triangles = geom
        key = len(self.original)
        self.original[key] = Image.new("RGB", (texture_size, texture_size), COLORS[kind])
        self.roughness[key] = ROUGHNESS[kind]
        self.add(Primitive(layout.local(vertices).astype("f4"), layout.normal_to_local(normals).astype("f4"),
                           uv.astype("f4"), triangles.astype("u4"), key, ()), name, False)
        self.evidence[name] = evidence


class Quads:
    def __init__(self):
        self.vertices, self.uv, self.normals, self.faces = [], [], [], []

    def quad(self, vertices, uv, normal):
        vertices, uv, normal = map(np.asarray, (vertices, uv, normal))
        winding = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]) @ normal
        if winding < 0:
            vertices, uv = vertices[::-1], uv[::-1]
        start = len(self.vertices)
        self.vertices.extend(vertices)
        self.normals.extend([normal] * 4)
        self.uv.extend(uv)
        self.faces.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))

    def arrays(self):
        return tuple(np.asarray(item) for item in (self.vertices, self.normals, self.uv, self.faces))


def panel(low, high, axis, face_sign, openings=()):
    """Closed slab whose rectangular openings have explicit jamb geometry."""
    cross, vertical = [i for i in range(3) if i != axis]
    if axis == 0:
        cross, vertical = 2, 1
    u, v = [low[cross], high[cross]], [low[vertical], high[vertical]]
    holes = []
    for xmin, ymin, xmax, ymax in openings:
        rect = np.clip([xmin, ymin, xmax, ymax], [u[0], v[0], u[0], v[0]], [u[-1], v[-1], u[-1], v[-1]])
        if min(rect[2:] - rect[:2]) > .10:
            holes.append(rect)
    u = np.unique(np.r_[u, np.asarray(holes).reshape(-1, 4)[:, [0, 2]].ravel()])
    v = np.unique(np.r_[v, np.asarray(holes).reshape(-1, 4)[:, [1, 3]].ravel()])
    face = high[axis] if face_sign > 0 else low[axis]
    back = low[axis] if face_sign > 0 else high[axis]
    normal = np.eye(3)[axis] * face_sign
    mesh = Quads()

    def pt(a, b, depth):
        p = np.zeros(3)
        p[cross], p[vertical], p[axis] = a, b, depth
        return p

    def chart(corners, layer):
        uv = (np.asarray(corners) - (u[0], v[0])) / (u[-1] - u[0], v[-1] - v[0])
        return uv * ((.95, .80) if layer == 0 else (.95, .125)) + ((.025, .02) if layer == 0 else (.025, .853))

    alive = np.ones((len(u) - 1, len(v) - 1), dtype=bool)
    for lo_x, lo_y, hi_x, hi_y in holes:
        x, y = (u[:-1] + u[1:]) * .5, (v[:-1] + v[1:]) * .5
        alive &= ~((x[:, None] > lo_x) & (x[:, None] < hi_x) & (y[None, :] > lo_y) & (y[None, :] < hi_y))
    for i, j in zip(*np.nonzero(alive)):
        corners = [(u[i], v[j]), (u[i + 1], v[j]), (u[i + 1], v[j + 1]), (u[i], v[j + 1])]
        mesh.quad([pt(a, b, face) for a, b in corners], chart(corners, 0), normal)
        mesh.quad([pt(a, b, back) for a, b in corners], chart(corners, 1), -normal)
        for step, (di, dj, tangential) in enumerate([
                (0, -1, -np.eye(3)[vertical]), (1, 0, np.eye(3)[cross]),
                (0, 1, np.eye(3)[vertical]), (-1, 0, -np.eye(3)[cross])]):
            if 0 <= i + di < alive.shape[0] and 0 <= j + dj < alive.shape[1] and alive[i + di, j + dj]:
                continue
            a, b = corners[step], corners[(step + 1) % 4]
            if step % 2 == 0:
                band = [(chart([p], 0)[0][0], t) for p, t in ((a, .827), (b, .827), (b, .846), (a, .846))]
            else:
                band = [(chart([p], 0)[0][1], t) for p, t in ((a, .983), (b, .983), (b, .998), (a, .998))]
            mesh.quad([pt(*a, face), pt(*b, face), pt(*b, back), pt(*a, back)], band, tangential)
    if not mesh.faces:
        raise ValueError("Opening geometry consumed a whole wall")
    return mesh.arrays()


def closed_mesh(positions, faces, precision=6):
    if not len(faces):
        return False
    _, mapping = np.unique(np.round(positions, precision), axis=0, return_inverse=True)
    f = mapping[faces]
    edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    counts = np.unique(edges, axis=0, return_counts=True)[1]
    return bool(np.all(counts == 2))


def build_shell(layout, openings, extent, texture_size):
    scene = Scene(extent)
    thickness = .105
    for plane in layout.diagnostics["planes"]:
        name = plane["surface"]
        is_wall = name.startswith("Wall")
        if is_wall:
            _, coordinate, sign_str = name.split("_")
            axis, side = int(coordinate), int(sign_str)
        else:
            axis, side = 1, (-1 if name == "Floor" else 1)
        lower, upper = layout.low.copy(), layout.high.copy()
        if side < 0:
            upper[axis] = lower[axis]
            lower[axis] -= thickness
        else:
            lower[axis] = upper[axis]
            upper[axis] += thickness
        relevant = [row["rect"] for row in openings if row["axis"] == axis and row["sign"] == side]
        geom = panel(lower, upper, axis, -side, relevant)
        info = dict(plane, openings=len(relevant), watertight=closed_mesh(geom[0], geom[3]),
                    thickness_m=thickness, completion="planar_extrapolation")
        scene.add_surface(name, "Wall" if is_wall else name, geom, layout, texture_size, info)
    return scene


def _box(x0, y0, z0, x1, y1, z1):
    return np.array([[x0, y0, z0], [x1, y1, z1]], dtype=float)


def template(kind):
    base = [_box(0, 0, 0, 1, 1, 1)]
    if kind == "Cabinet" or kind == "Divider":
        return base
    if kind == "Desk":
        return [_box(0, .93, 0, 1, 1, 1)] + [
            _box(x, 0, z, x + .055, .94, z + .065) for x, z in product((.055, .89), (.08, .855))]
    if kind == "Monitor":
        return [_box(.025, .22, .24, .975, 1, .43), _box(.46, .06, .30, .54, .40, .61),
                _box(.27, 0, .04, .73, .075, .99)]
    if kind == "Chair":
        arms = [_box(x, .49, .29, x + .10, .65, .84) for x in (.008, .892)]
        return [_box(.115, .44, .15, .885, .55, .91), _box(.13, .54, .09, .87, 1., .23),
                _box(.46, .07, .43, .54, .49, .55), _box(.075, .03, .46, .925, .10, .54),
                _box(.46, .03, .08, .54, .10, .915), *arms]
    return [_box(.02, .13, .06, .98, .48, .98), _box(.085, .43, .25, .915, .60, .94),
            _box(.03, .44, .04, .97, 1, .28), _box(0, .36, .18, .15, .76, .93),
            _box(.85, .36, .18, 1, .76, .93)]


def normalized_template(kind):
    boxes = template(kind)
    geom = Quads()
    n = int(np.ceil(np.sqrt(len(boxes) * 6)))
    for box_idx, box in enumerate(boxes):
        for axis, sign in product(range(3), (-1, 1)):
            a, b = [j for j in range(3) if j != axis]
            number = box_idx * 6 + axis * 2 + int(sign > 0)
            corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
            p = np.zeros((4, 3))
            p[:, axis] = box[int(sign > 0), axis]
            p[:, [a, b]] = box[0, [a, b]] + corners * (box[1, [a, b]] - box[0, [a, b]])
            uv = (corners * .92 + .04 + [number % n, number // n]) / n
            geom.quad(p, uv, np.eye(3)[axis] * sign)
    return geom.arrays()


def place(geom, center, size, yaw):
    vertices, normals, uv, faces = geom
    c, s = np.cos(yaw), np.sin(yaw)
    basis = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    unit = normals / size
    unit /= np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-10)
    return (vertices - .5) * size @ basis.T + center, unit @ basis.T, uv, faces


def silhouette(camera, vertices, faces, size):
    points, depth = project(camera, vertices)
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    points = np.clip(np.rint(points), -8192, 8192).astype(np.int32)
    for ids in faces:
        if np.all(depth[ids] > .001):
            cv2.fillConvexPoly(mask, points[ids], 1)
    return mask != 0


def _samples_for_mask(row):
    width = min(224, row.camera.width)
    camera = row.camera.scaled(width)
    mask = cv2.resize(row.mask.astype("u1"), (camera.width, camera.height), interpolation=cv2.INTER_AREA) != 0
    return camera, mask


def fit_furniture(track, layout):
    rows = sorted(track.rows, key=lambda item: -item.score)[:14]
    if len(rows) < 3:
        return None
    training_rows = [row for i, row in enumerate(rows) if i % 3 != 2][:7]
    training = [_samples_for_mask(row) for row in training_rows]
    checks = [_samples_for_mask(row) for i, row in enumerate(rows) if i % 3 == 2]
    points = layout.points(np.concatenate([row.points for row in training_rows]))
    pmin, pmax = np.quantile(points, [.035, .965], axis=0)
    if np.any(pmax - pmin > np.array(MAXIMUM[track.kind]) * 1.4):
        return None
    center = (pmin + pmax) / 2
    values, vectors = np.linalg.eigh(np.cov(points[:, [0, 2]], rowvar=False))
    axis = vectors[:, int(values.argmax())]
    yaw0 = -np.arctan2(axis[1], axis[0])
    geom = normalized_template(track.kind)
    min_size, max_size = np.array(MINIMUM[track.kind]), np.array(MAXIMUM[track.kind])
    ground_contact = track.kind not in {"Monitor", "Divider"} and pmin[1] - layout.low[1] < .62

    def score(candidate, observations):
        xyz, size, yaw = candidate
        placed = place(geom, xyz, size, yaw)
        xyz_local = layout.local(placed[0])
        scores = []
        for camera, mask in observations:
            predicted = silhouette(camera, xyz_local, geom[3], (camera.width, camera.height))
            scores.append(np.count_nonzero(predicted & mask) / max(1, np.count_nonzero(predicted | mask)))
        return float(np.median(scores))

    options = []
    for yaw in (0, np.pi / 2, np.pi, 3 * np.pi / 2, yaw0, yaw0 + np.pi / 2, yaw0 + np.pi):
        c, s = np.cos(yaw), np.sin(yaw)
        mat = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        a, b = np.quantile((points - center) @ mat, [.025, .975], axis=0)
        size = np.clip((b - a) * 1.12, min_size, max_size)
        origin = center + mat @ ((a + b) * .5)
        if ground_contact:
            size[1] = np.clip(pmax[1] - layout.low[1] + .018, min_size[1], max_size[1])
            origin[1] = layout.low[1] + size[1] / 2
        options.append((origin, size, yaw))
    best = max(options, key=lambda pose: score(pose, training))
    best_score = score(best, training)
    for step in (.12, .060, .030):
        for j in range(7):
            for sign in (-1, 1):
                p, size, yaw = best
                p, size = p.copy(), size.copy()
                if j < 3:
                    if j == 1 and ground_contact:
                        continue
                    p[j] += step * sign
                elif j < 6:
                    size[j - 3] = np.clip(size[j - 3] * (1 + step * sign), min_size[j - 3], max_size[j - 3])
                    if j == 4 and ground_contact:
                        p[1] = layout.low[1] + size[1] / 2
                else:
                    yaw += sign * step * 1.65
                if np.linalg.norm(p - center) > .60:
                    continue
                value = score((p, size, yaw), training)
                if value > best_score:
                    best, best_score = (p, size, yaw), value
    validated = score(best, checks)
    placed = place(geom, *best)
    in_room = np.all((placed[0] >= layout.low - .11) & (placed[0] <= layout.high + .11))
    # The 3D sample constraint helps prevent oversized masks from rewarding
    # geometry that reaches far outside the photographed object.
    nearest = float(np.median(cKDTree(points).query(placed[0])[0]))
    return dict(geom=placed, pose=best, training_iou=best_score, heldout_iou=validated,
                observed_views=len(track.rows), geometry_gap_m=nearest, in_room=bool(in_room),
                accepted=bool(validated >= .40 and best_score >= .44 and in_room and nearest <= .27))


def attach_scan(scene, room, layout, tracks, openings, clearance):
    """Discard only established architectural surfaces and verified replacements."""
    keys = {}
    for old, image in room.original.items():
        keys[old] = len(scene.original)
        scene.original[keys[old]] = image
        scene.roughness[keys[old]] = .82
    prepared = []
    for name, track, fit in tracks:
        points = layout.points(track.points())
        lower, upper = np.quantile(points, [.015, .985], axis=0)
        prepared.append((name, fit, lower - .15, upper + .15, cKDTree(points)))
    for part in room.parts:
        centroid = layout.points(part.position[part.faces].mean(axis=1))
        tri = part.position[part.faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ np.linalg.inv(layout.room_from_local)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
        used = np.any((centroid < layout.low - .27) | (centroid > layout.high + .27), axis=1)
        for axis in range(3):
            for side, bounds in ((-1, layout.low), (1, layout.high)):
                proximity = np.abs(centroid[:, axis] - bounds[axis]) < clearance
                surface = proximity & (np.abs(normal[:, axis]) > (.78 if axis == 1 else .84))
                used |= surface
                if axis == 1:
                    used |= (centroid[:, axis] - bounds[axis]) * side > .04
        # Depth holes at apertures often contain points from outside the room.
        for opening in openings:
            axis, side = opening["axis"], opening["sign"]
            edge = (layout.low if side < 0 else layout.high)[axis]
            cross = 2 - axis
            low, high = np.asarray(opening["rect"]).reshape(2, 2)
            hit = np.all((centroid[:, [cross, 1]] > low) & (centroid[:, [cross, 1]] < high), axis=1)
            used |= hit & (np.abs(centroid[:, axis] - edge) < .16)
        for name, fit, lower, upper, tree in prepared:
            ids = np.flatnonzero((~used) & np.all((centroid >= lower) & (centroid <= upper), axis=1))
            if not len(ids):
                continue
            near = tree.query(centroid[ids], workers=-1)[0]
            matched = ids[near < (.135 if fit and fit.get("accepted") else .11)]
            used[matched] = True
            if not (fit and fit.get("accepted")) and len(matched):
                _scan_part(scene, part, part.faces[matched], keys[part.image], name)
        if np.any(~used):
            _scan_part(scene, part, part.faces[~used], keys[part.image], "Unresolved_scan")
    if "Unresolved_scan" in scene.groups:
        scene.evidence["Unresolved_scan"] = dict(method="photogrammetry", status="unclassified_geometry")


def _scan_part(scene, part, faces, key, name):
    vertices, idx = np.unique(faces, return_inverse=True)
    scene.add(Primitive(part.position[vertices], part.normal[vertices], part.uv[vertices],
                        idx.reshape(-1, 3).astype("u4"), key, ()), name, True)


def write_glb(scene, world_node, images, output, lit):
    document = dict(asset=dict(version="2.0", generator="Room structure pipeline"), scene=0,
                    scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[],
                    samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
                    buffers=[], bufferViews=[], accessors=[])
    if not lit:
        document["extensionsUsed"] = ["KHR_materials_unlit"]
    ordered = {}
    for index, part in enumerate(scene.parts):
        ordered.setdefault(scene.groups[index], []).append((index, part))
    used_images = {}
    temp_bin = output.with_suffix(".binary.partial")
    temp_glb = output.with_suffix(".glb.partial")
    try:
        with temp_bin.open("wb") as stream:
            def section(data, target=None):
                size = len(data)
                info = dict(buffer=0, byteOffset=stream.tell(), byteLength=size)
                if target:
                    info["target"] = target
                document["bufferViews"].append(info)
                stream.write(data)
                stream.write(bytes((-size) % 4))
                return len(document["bufferViews"]) - 1

            def attribute(data, kind, components, target, bounds=False):
                data = np.ascontiguousarray(data, dtype="<f4" if kind == 5126 else "<u4")
                view = section(memoryview(data).cast("B"), target)
                record = dict(bufferView=view, componentType=kind, count=len(data), type=components)
                if bounds:
                    record.update(min=data.min(0).tolist(), max=data.max(0).tolist())
                document["accessors"].append(record)
                return len(document["accessors"]) - 1

            for name, parts in ordered.items():
                primitives = []
                for index, part in parts:
                    if part.image not in used_images:
                        path = images[part.image]
                        tex_id = len(document["images"])
                        used_images[part.image] = tex_id
                        document["images"].append(dict(bufferView=section(path.read_bytes()), mimeType="image/jpeg"))
                        document["textures"].append(dict(source=tex_id, sampler=0))
                        material = dict(name=f"Atlas_{part.image:02d}", doubleSided=True,
                                        pbrMetallicRoughness=dict(baseColorTexture=dict(index=tex_id),
                                            metallicFactor=0.0, roughnessFactor=scene.roughness[part.image]))
                        if not lit:
                            material["extensions"] = {"KHR_materials_unlit": {}}
                        document["materials"].append(material)
                    item = dict(attributes={
                        "POSITION": attribute(part.position, 5126, "VEC3", 34962, bounds=True),
                        "NORMAL": attribute(part.normal, 5126, "VEC3", 34962),
                        "TEXCOORD_0": attribute(part.uv, 5126, "VEC2", 34962)},
                        indices=attribute(part.faces.ravel(), 5125, "SCALAR", 34963),
                        material=used_images[part.image])
                    primitives.append(item)
                node_id = len(document["nodes"])
                document["scenes"][0]["nodes"].append(node_id)
                document["nodes"].append(dict(name=name, mesh=node_id, **world_node,
                                              extras=scene.evidence.get(name, {})))
                document["meshes"].append(dict(name=name, primitives=primitives))
            binary_size = stream.tell()
        document["buffers"] = [dict(byteLength=binary_size)]
        header = json.dumps(document, ensure_ascii=True, separators=(",", ":")).encode()
        header += b" " * ((-len(header)) % 4)
        with temp_glb.open("wb") as stream, temp_bin.open("rb") as binary:
            stream.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + binary_size, len(header), 0x4E4F534A))
            stream.write(header)
            stream.write(struct.pack("<II", binary_size, 0x004E4942))
            shutil.copyfileobj(binary, stream, 8 << 20)
        temp_glb.replace(output)
    finally:
        temp_bin.unlink(missing_ok=True)
        temp_glb.unlink(missing_ok=True)
