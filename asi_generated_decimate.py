"""Simplify a generated surface with Blender's mesh decimator."""

from pathlib import Path
import sys

import bpy
import numpy as np


def decimate(source, destination, face_budget):
    with np.load(source, allow_pickle=False) as data:
        vertices, faces = data["vertices"], data["faces"]
    if len(faces) <= face_budget:
        raise ValueError("The input mesh is already within the face budget")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("GeneratedChair")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    item = bpy.data.objects.new("GeneratedChair", mesh)
    bpy.context.collection.objects.link(item)
    bpy.context.view_layer.objects.active = item
    item.select_set(True)
    modifier = item.modifiers.new("Decimate", "DECIMATE")
    modifier.ratio = face_budget / len(faces)
    modifier.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    mesh = item.data
    mesh.calc_loop_triangles()
    positions = np.empty(len(mesh.vertices) * 3, dtype="f4")
    indices = np.empty(len(mesh.loop_triangles) * 3, dtype="i4")
    mesh.vertices.foreach_get("co", positions)
    mesh.loop_triangles.foreach_get("vertices", indices)
    partial = destination.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, vertices=positions.reshape(-1, 3), faces=indices.reshape(-1, 3).astype("u4"))
    partial.replace(destination)
    print(f"Generated mesh simplified from {len(faces):,} to {len(indices) // 3:,} faces", flush=True)


if __name__ == "__main__":
    source, destination, limit = sys.argv[sys.argv.index("--") + 1:]
    decimate(Path(source), Path(destination), int(limit))
