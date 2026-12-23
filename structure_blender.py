"""Prepare a relightable Blender project from the structured PBR GLB."""

from pathlib import Path
import sys

import bpy
from mathutils import Vector


def main(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(folder / "room_structured_pbr.glb"))
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    try:
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = "OPTIX"
        preferences.refresh_devices()
        for device in preferences.devices:
            device.use = device.type == "OPTIX"
        if any(device.use for device in preferences.devices):
            scene.cycles.device = "GPU"
    except (AttributeError, KeyError, TypeError, RuntimeError):
        pass
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Neutral ambient light")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (.73, .78, .88, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .25
    groups = {}
    for name in ("Room envelope", "Furniture", "Unresolved scan", "Preview lighting"):
        groups[name] = bpy.data.collections.new(name)
        scene.collection.children.link(groups[name])

    floor = next((obj for obj in scene.objects if obj.type == "MESH" and obj.name == "Floor"), None)
    ceiling = next((obj for obj in scene.objects if obj.type == "MESH" and obj.name == "Ceiling"), None)
    for obj in tuple(scene.objects):
        if obj.type != "MESH":
            continue
        group = ("Room envelope" if obj.name.startswith(("Floor", "Ceiling", "Wall_"))
                 else "Unresolved scan" if obj.name.startswith("Unresolved_scan") else "Furniture")
        for current in list(obj.users_collection):
            current.objects.unlink(obj)
        groups[group].objects.link(obj)

    if floor is not None and ceiling is not None:
        bbox = [floor.matrix_world @ Vector(corner) for corner in floor.bound_box]
        minimum = Vector([min(p[i] for p in bbox) for i in range(3)])
        maximum = Vector([max(p[i] for p in bbox) for i in range(3)])
        width, length = maximum.x - minimum.x, maximum.y - minimum.y
        ceiling_z = min((ceiling.matrix_world @ Vector(corner)).z for corner in ceiling.bound_box)
        for number, (u, v) in enumerate(((.22, .24), (.72, .25), (.26, .74), (.73, .73)), 1):
            source = bpy.data.lights.new(f"Preview area {number}", "AREA")
            source.energy = (width * length) * 13
            source.shape = "RECTANGLE"
            source.size, source.size_y = max(.5, width * .21), max(.38, length * .10)
            lamp = bpy.data.objects.new(source.name, source)
            groups["Preview lighting"].objects.link(lamp)
            lamp.location = (minimum.x + width * u, minimum.y + length * v, ceiling_z - .06)
        camera_data = bpy.data.cameras.new("Room overview")
        camera_data.lens = 23
        camera = bpy.data.objects.new(camera_data.name, camera_data)
        groups["Preview lighting"].objects.link(camera)
        camera.location = (minimum.x + .16 * width, minimum.y + .18 * length, maximum.z + 1.61)
        aim = Vector((minimum.x + .69 * width, minimum.y + .66 * length, maximum.z + 1.28))
        camera.rotation_euler = (aim - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.camera = camera
    scene["lighting"] = "Neutral preview lighting; measured HDR and intrinsic materials were not reconstructed."
    bpy.ops.file.pack_all()
    output = folder / "room_structured.blend"
    temporary = folder / "room_structured.partial.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(temporary))
    temporary.replace(output)


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))
