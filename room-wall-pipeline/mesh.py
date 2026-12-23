"""Load and publish a textured GLB without a Blender round trip."""

from dataclasses import dataclass
from pathlib import Path
import copy
import io
import json
import mmap
import struct

from PIL import Image
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation


@dataclass
class Primitive:
    position: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    image: int
    accessors: tuple


class Room:
    def __init__(self, path, grouped=False):
        self.path = path
        with path.open("rb") as stream:
            magic, version, length, json_length, chunk = struct.unpack("<4sIIII", stream.read(20))
            if (magic, version, length, chunk) != (b"glTF", 2, path.stat().st_size, 0x4E4F534A):
                raise ValueError("Expected a complete glTF 2.0 binary file")
            self.document = json.loads(stream.read(json_length))
            _, binary_chunk = struct.unpack("<II", stream.read(8))
            if binary_chunk != 0x004E4942:
                raise ValueError("Missing GLB binary chunk")
            self.offset = stream.tell()
            self.binary = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.parts = []
        self.groups = []
        self.original = {}
        doc = self.document
        if len(doc["buffers"]) != 1 or doc.get("extensionsRequired"):
            raise ValueError("Expected uncompressed GLB geometry with embedded textures")
        nodes = doc["nodes"]
        if grouped:
            if not nodes:
                raise ValueError("Expected at least one calibrated mesh group")
            transforms = ("translation", "rotation", "scale", "matrix")
            shared = tuple(nodes[0].get(key) for key in transforms)
            roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
            if (sorted(roots) != list(range(len(nodes))) or
                    any("mesh" not in node or node.get("children") or
                        tuple(node.get(key) for key in transforms) != shared for node in nodes)):
                raise ValueError("Expected flat mesh groups with a common calibrated transform")
        elif len(doc["meshes"]) != 1 or len(nodes) != 1:
            raise ValueError("Expected the room's single-mesh GLB with embedded textures")
        for node in nodes:
            for spec in doc["meshes"][node["mesh"]]["primitives"]:
                self._load_primitive(spec, grouped)
                self.groups.append(node.get("name", "Scan"))
        self.extent = np.linalg.norm(np.ptp(np.array([
            row for part in self.parts for row in [part.position.min(0), part.position.max(0)]
        ]), axis=0))

    def _load_primitive(self, spec, shared_atlases):
        doc = self.document
        if spec.get("mode", 4) != 4 or spec.get("extensions"):
            raise ValueError("Expected uncompressed indexed triangles")
        indices = tuple(spec["attributes"][key] for key in ("POSITION", "NORMAL", "TEXCOORD_0"))
        ia = spec["indices"]
        material = doc["materials"][spec["material"]]["pbrMetallicRoughness"]
        color = material["baseColorTexture"]
        if color.get("texCoord", 0) or color.get("extensions"):
            raise ValueError("Expected standard base color TEXCOORD_0")
        image_index = doc["textures"][color["index"]]["source"]
        if image_index in self.original and not shared_atlases:
            raise ValueError("Expected independent UV atlas images")
        if image_index not in self.original:
            image = doc["images"][image_index]
            with Image.open(io.BytesIO(self.view(image["bufferView"]))) as texture:
                self.original[image_index] = texture.convert("RGB")
        position, normal, uv = (self.accessor(index) for index in indices)
        # Blender's scan atlases can have repeating UDIM coordinates.
        tile = np.floor((uv.min(0) + uv.max(0)) * 0.5)
        uv = uv - tile
        if np.any(uv.min(0) < -1e-5) or np.any(uv.max(0) > 1.00001):
            raise ValueError(f"UVs span multiple tiles for image {image_index}")
        self.parts.append(Primitive(position, normal, uv, self.accessor(ia).reshape(-1, 3).astype(np.uint32),
                                    image_index, (*indices, ia)))

    def view(self, index):
        layout = self.document["bufferViews"][index]
        start = self.offset + layout.get("byteOffset", 0)
        return self.binary[start:start + layout["byteLength"]]

    def accessor(self, index):
        accessor = self.document["accessors"][index]
        layout = self.document["bufferViews"][accessor["bufferView"]]
        start = self.offset + layout.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        dtype = np.dtype({5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]])
        count = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[accessor["type"]]
        return np.ndarray((accessor["count"], count), dtype, buffer=self.binary, offset=start,
                          strides=(layout.get("byteStride", count * dtype.itemsize), dtype.itemsize))

    def world_height(self):
        node = self.document["nodes"][0]
        if "matrix" in node:
            return np.array(node["matrix"]).reshape(4, 4).T[1, :3]
        rotate = Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix()
        return rotate[1] * node.get("scale", [1, 1, 1])

    def publish(self, path, textures, cleanup=True):
        doc = copy.deepcopy(self.document)
        replacements = {}
        for part in self.parts:
            updated = (part.position, None, part.uv, part.faces) if cleanup else (None, None, part.uv, None)
            for index, values in zip(part.accessors, updated):
                if values is None:
                    continue
                accessor = doc["accessors"][index]
                view = accessor["bufferView"]
                if accessor.get("byteOffset") or "byteStride" in doc["bufferViews"][view]:
                    raise ValueError("Expected separate, tightly packed geometry buffers")
                if accessor["type"] == "SCALAR":
                    values = values.ravel().astype("<u2" if accessor["componentType"] == 5123 else "<u4")
                accessor["count"] = len(values)
                for field, reduction in [("min", np.min), ("max", np.max)]:
                    if field in accessor:
                        accessor[field] = np.atleast_1d(reduction(values, axis=0)).tolist()
                replacements[view] = memoryview(np.ascontiguousarray(values)).cast("B")
        for index, texture in textures.items():
            image = doc["images"][index]
            image["mimeType"] = "image/jpeg"
            replacements[image["bufferView"]] = texture
        for material in doc["materials"]:
            extensions = material.setdefault("extensions", {})
            extensions.pop("KHR_materials_specular", None)
            extensions["KHR_materials_unlit"] = {}
        used = set(doc.get("extensionsUsed", []))
        used.discard("KHR_materials_specular")
        used.add("KHR_materials_unlit")
        doc["extensionsUsed"] = sorted(used)
        offset = 0
        sources = []
        for index, view in enumerate(doc["bufferViews"]):
            source = replacements.get(index)
            if source is None:
                start = self.offset + view.get("byteOffset", 0)
                source = memoryview(self.binary)[start:start + view["byteLength"]]
            size = source.stat().st_size if isinstance(source, Path) else len(source)
            sources.append((source, (-size) % 4))
            view.update(byteOffset=offset, byteLength=size)
            offset += (size + 3) // 4 * 4
        doc["buffers"][0]["byteLength"] = offset
        header = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        header += b" " * ((-len(header)) % 4)
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            stream.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + offset,
                                     len(header), 0x4E4F534A))
            stream.write(header)
            stream.write(struct.pack("<II", offset, 0x004E4942))
            for source, pad in sources:
                if isinstance(source, Path):
                    stream.write(source.read_bytes())
                else:
                    stream.write(source)
                stream.write(bytes(pad))
        temporary.replace(path)


def geometry_cleanup(room):
    """Use welded topology for analysis while keeping all UV chart boundaries intact."""
    sizes = [len(part.position) for part in room.parts]
    positions, inverse = np.unique(np.concatenate([part.position for part in room.parts]),
                                   axis=0, return_inverse=True)
    mappings = np.split(inverse.astype(np.int32), np.cumsum(sizes)[:-1])
    welded = np.concatenate([mapping[part.faces] for part, mapping in zip(room.parts, mappings)])
    tri = positions[welded]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    del tri
    area2 = np.linalg.norm(face_normal, axis=1)
    good = area2 > (room.extent ** 2 * 1e-12)
    edges = welded[good]
    graph = sparse.coo_matrix(
        (np.ones(3 * len(edges), dtype=bool), (edges.ravel(), edges[:, [1, 2, 0]].ravel())),
        shape=(len(positions), len(positions))).tocsr()
    graph = graph.maximum(graph.T)
    n_components, component = sparse.csgraph.connected_components(graph, directed=False)
    face_component = component[welded[:, 0]]
    component_area = np.bincount(face_component, weights=area2 * 0.5, minlength=n_components)
    component_faces = np.bincount(face_component, weights=good, minlength=n_components)
    keep = good & ((component_faces[face_component] >= 24)
                   | (component_area[face_component] >= room.extent ** 2 * 3e-5))
    if np.count_nonzero(keep) < len(keep) * 0.98:
        keep = good
    # Estimate an area-weighted tangent plane per vertex. High normal variance
    # protects sharp features, and a displacement limit protects thin objects.
    normals = np.zeros_like(positions)
    mass = np.zeros(len(positions), dtype=np.float32)
    edges = welded[keep]
    for i in range(3):
        np.add.at(normals, edges[:, i], face_normal[keep])
        np.add.at(mass, edges[:, i], area2[keep])
    normal_length = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(normal_length[:, None], 1e-20)
    coherence = normal_length / np.maximum(mass, 1e-20)
    degree = np.diff(graph.indptr)
    adjacency = graph.astype(np.float32)
    average = (adjacency @ positions) / np.maximum(degree[:, None], 1)
    signed = np.einsum("ij,ij->i", average - positions, normals)
    cutoff = room.extent * 0.00035
    reliability = np.clip((coherence - 0.95) * 20, 0, 1) * (degree >= 5)
    delta = (np.clip(signed, -cutoff, cutoff) * 0.42 * reliability)[:, None] * normals
    fixed = positions + delta
    # Fit the lowest substantial horizontal surface supported by the mesh.
    axis = room.world_height()
    scale = np.linalg.norm(axis)
    up = axis / scale
    height = positions @ up
    centers = height[welded].mean(axis=1)
    horizontal = np.abs(face_normal @ up) > area2 * 0.985
    candidates = keep & horizontal & (centers < np.quantile(height, 0.50))
    span = room.extent * 0.001
    floor_support, floor_vertices = 0.0, 0
    if np.any(candidates):
        values = centers[candidates]
        lower = values.min()
        bins = np.floor((values - lower) / span).astype(int)
        peak = np.bincount(bins, weights=area2[candidates]).argmax()
        floor = lower + (peak + 0.5) * span
        support = candidates & (np.abs(centers - floor) < 1.5 * span)
        floor_support = float(area2[support].sum() / area2[keep].sum())
        support_area = float(area2[support].sum() * 0.5 * scale ** 2)
        if floor_support >= 0.05 and support_area >= 2.0:
            centroids = positions[welded[support]].mean(axis=1)
            weight = area2[support]
            origin = np.average(centroids, weights=weight, axis=0)
            centered = centroids - origin
            eigenvalues, axes = np.linalg.eigh((centered.T * weight) @ centered / weight.sum())
            fitted_up = axes[:, 0]
            if fitted_up @ up < 0:
                fitted_up = -fitted_up
            # Require support over a broad surface and a normal consistent with the calibrated floor.
            if eigenvalues[1] * scale ** 2 >= 0.20 and fitted_up @ up >= 0.999:
                distance = (fixed - origin) @ fitted_up
                band = np.clip(1.0 - np.abs(distance) / (1.75 * span), 0, 1)
                blend = band * np.clip((np.abs(normals @ fitted_up) - 0.975) / 0.02, 0, 1)
                fixed -= (distance * blend * 0.85)[:, None] * fitted_up
                floor_vertices = int((blend > 0.1).sum())
    fixed = fixed.astype(np.float32)
    # Keep existing split normals and UV islands. Update only geometry and indices.
    face_counts = np.cumsum([len(part.faces) for part in room.parts])[:-1]
    for part, mapping, mask in zip(room.parts, mappings, np.split(keep, face_counts)):
        part.position = fixed[mapping]
        part.faces = part.faces[mask]
    movement = np.linalg.norm(fixed - positions, axis=1) * scale
    return dict(vertices_welded_for_analysis=len(positions), triangles_before=len(keep),
                triangles_after=int(keep.sum()), floor_support_fraction=floor_support,
                floor_vertices_adjusted=floor_vertices,
                max_vertex_displacement_m=float(movement.max()))
