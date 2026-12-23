"""Export the published AliceVision OBJ in the metric frame used by its cameras."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix


def main():
    obj, calibration, destination = map(Path, sys.argv[sys.argv.index("--") + 1:])
    transform = Matrix(json.loads(calibration.read_text(encoding="utf-8"))["obj_to_blender_m"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    result = bpy.ops.wm.obj_import(filepath=str(obj), forward_axis="Y", up_axis="Z", use_split_objects=False)
    if "FINISHED" not in result:
        raise RuntimeError(f"OBJ import failed: {obj}")
    meshes = [part for part in bpy.context.scene.objects if part.type == "MESH" and part.data.polygons]
    if not meshes:
        raise ValueError("The OBJ has no faces")
    if len(meshes) > 1:
        for part in bpy.context.selected_objects:
            part.select_set(False)
        for part in meshes:
            part.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    model = meshes[0]
    model.name = "Room_scan"
    model.matrix_world = transform @ model.matrix_world
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    result = bpy.ops.export_scene.gltf(filepath=str(destination), export_format="GLB", export_yup=True,
                                      export_image_format="JPEG", export_jpeg_quality=96, export_animations=False)
    if "FINISHED" not in result or not destination.is_file():
        raise RuntimeError(f"GLB export failed: {destination}")


if __name__ == "__main__":
    main()
