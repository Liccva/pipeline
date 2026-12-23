"""OpenGL rasterization and view selection on the RTX GPU."""

from dataclasses import dataclass

import moderngl as gl
import numpy as np


CAMERA_VERT = """#version 430
uniform mat4 view;
uniform vec4 intrinsics;
uniform vec2 size;
uniform vec2 clip_range;
in vec3 position;
in vec2 uv;
out vec2 coords;
out float depth;
void main() {
    vec3 p = (view * vec4(position, 1)).xyz;
    vec2 xy = 2.0 * (intrinsics.xy * p.xy + (intrinsics.zw + 0.5) * p.z) / size - p.z;
    float near = clip_range.x, far = clip_range.y;
    gl_Position = vec4(xy, ((far + near) * p.z - 2.0 * far * near) / (far - near), p.z);
    depth = p.z;
    coords = uv;
}
"""

PREVIEW_FRAG = """#version 430
uniform sampler2D albedo;
in vec2 coords;
out vec4 pixel;
void main() { pixel = vec4(texture(albedo, coords).rgb, 1.0); }
"""

DEPTH_FRAG = """#version 430
in float depth;
out float pixel;
void main() { pixel = depth; }
"""

ATLAS_VERT = """#version 430
in vec3 position;
in vec3 normal;
in vec2 uv;
out vec3 pos;
out vec3 nrm;
void main() {
    gl_Position = vec4(2.0 * uv - 1.0, 0, 1);
    pos = position;
    nrm = normal;
}
"""

ATLAS_FRAG = """#version 430
in vec3 pos;
in vec3 nrm;
layout(location=0) out vec4 xyz;
layout(location=1) out vec4 normal;
void main() {
    xyz = vec4(pos, 1);
    vec3 geometric = cross(dFdx(pos), dFdy(pos));
    float length2 = dot(geometric, geometric);
    normal = vec4(length2 > 1e-22 ? geometric * inversesqrt(length2) : normalize(nrm), 1);
}
"""

PROJECT = """#version 430
layout(local_size_x=16, local_size_y=16) in;
layout(rgba32f, binding=0) readonly uniform image2D position;
layout(rgba16f, binding=1) readonly uniform image2D normals;
layout(rgba32f, binding=2) uniform image2D sum_color;
layout(rgba16f, binding=3) uniform image2D best_detail;
uniform sampler2D original;
uniform sampler2D photo;
uniform sampler2D mesh_depth;
uniform sampler2D source_depth;
uniform float source_tolerance;
uniform bool symmetric_source_depth;
uniform bool use_reference_color;
uniform mat4 view;
uniform vec3 camera;
uniform vec4 intrinsics;
uniform vec2 size;
uniform vec3 gain;
uniform float quality;
uniform float extent;

vec3 linear_color(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(texel, imageSize(position)))) return;
    vec4 p = imageLoad(position, texel);
    if (p.w < 0.5) return;
    vec3 v = (view * vec4(p.xyz, 1)).xyz;
    if (v.z <= 0.0) return;
    vec2 pixel = intrinsics.xy * v.xy / v.z + intrinsics.zw + 0.5;
    vec2 border = min(pixel, size - pixel);
    if (min(border.x, border.y) < 5.0) return;
    vec3 normal = imageLoad(normals, texel).xyz;
    float cosine = abs(dot(normal, normalize(camera - p.xyz)));
    if (cosine < 0.30) return;
    vec2 uv = pixel / size;
    float surface = textureLod(mesh_depth, uv, 0).r;
    float tolerance = max(extent * 0.00014, v.z * 0.0018);
    if (surface <= 0.0 || abs(surface - v.z) > tolerance) return;
    float reference_depth = textureLod(mesh_depth, (pixel + vec2(1, 1)) / size, 0).r;
    if (reference_depth > 0.0 && v.z - reference_depth > tolerance * 2.2) return;
    if (source_tolerance > 0.0) {
        float captured = textureLod(source_depth, uv, 0).r;
        float difference = v.z - captured;
        if (captured > 0.0 && (difference > source_tolerance ||
                (symmetric_source_depth && difference < -source_tolerance))) return;
    }
    vec4 image_sample = textureLod(photo, uv, 0.25);
    vec4 image_blur = textureLod(photo, uv, 1.75);
    if (min(image_sample.a, image_blur.a) < 0.995) return;
    vec3 sampled = image_sample.rgb;
    vec3 blurred = image_blur.rgb;
    if (dot(sampled, vec3(1)) < 0.006) return;
    vec3 old = texelFetch(original, texel, 0).rgb;
    vec3 color = linear_color(clamp(sampled * gain, 0, 1));
    vec3 low = linear_color(clamp(blurred * gain, 0, 1));
    float disagreement = length(clamp(blurred * gain, 0, 1) - old) * 0.57735;
    float agreement = mix(1.0, 0.035, smoothstep(0.045, 0.25, disagreement));
    if (max(old.r, max(old.g, old.b)) < 0.055) agreement = max(agreement, 0.68);
    if (!use_reference_color) agreement = 1.0;
    float density = clamp(extent / (2.7 * v.z), 0.5, 2.8);
    float frame = smoothstep(4.0, min(size.x, size.y) * 0.12, min(border.x, border.y));
    float score = quality * frame * pow(cosine, 3.2) * density * agreement;
    if (score < 0.008) return;
    float weight = score * score * score;
    vec4 total = imageLoad(sum_color, texel);
    imageStore(sum_color, texel, total + vec4(low * weight, weight));
    vec4 best = imageLoad(best_detail, texel);
    if (score > best.a) imageStore(best_detail, texel, vec4(color - low, score));
}
"""

RESOLVE = """#version 430
layout(local_size_x=16, local_size_y=16) in;
layout(rgba32f, binding=0) readonly uniform image2D position;
layout(rgba32f, binding=2) readonly uniform image2D sum_color;
layout(rgba16f, binding=3) readonly uniform image2D best_detail;
layout(rgba8, binding=4) writeonly uniform image2D result;
uniform sampler2D original;
uniform float strength;

vec3 srgb(vec3 c) {
    c = clamp(c, 0, 1);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, imageSize(position)))) return;
    vec3 old = texelFetch(original, p, 0).rgb;
    if (imageLoad(position, p).a < 0.5) {
        imageStore(result, p, vec4(old, 0));
        return;
    }
    vec4 best = imageLoad(best_detail, p);
    vec4 total = imageLoad(sum_color, p);
    vec3 color = srgb(total.rgb / max(total.a, 1e-10) + best.rgb * 0.9);
    float confidence = smoothstep(0.025, 0.32, best.a) * smoothstep(0.00002, 0.014, total.a);
    imageStore(result, p, vec4(mix(old, color, confidence * strength), 0.25 + 0.75 * confidence));
}
"""


@dataclass
class Atlas:
    position: object
    normals: object
    total: object
    detail: object

    def release(self):
        for item in (self.position, self.normals, self.total, self.detail):
            item.release()


class Renderer:
    def __init__(self, room, reference_parts=(), source_tolerance=0.0, atlas_faces=None):
        self.ctx = gl.create_standalone_context(require=430)
        self.extent = room.extent
        self.preview_program = self.ctx.program(vertex_shader=CAMERA_VERT, fragment_shader=PREVIEW_FRAG)
        self.depth_program = self.ctx.program(vertex_shader=CAMERA_VERT, fragment_shader=DEPTH_FRAG)
        self.atlas_program = self.ctx.program(vertex_shader=ATLAS_VERT, fragment_shader=ATLAS_FRAG)
        self.project = self.ctx.compute_shader(PROJECT)
        self.resolve = self.ctx.compute_shader(RESOLVE)
        self.geometry = []
        self.buffers = []
        self.vertex_buffers = []
        self.original = []
        self.reference = []
        self.trusted_colors = getattr(room, "trusted_colors", [True] * len(room.parts))
        self.source_tolerance = source_tolerance
        texture_cache = {}
        for number, part in enumerate(room.parts):
            vertex = self.ctx.buffer(self.vertex_data(part))
            self.vertex_buffers.append(vertex)
            index = self.ctx.buffer(np.ascontiguousarray(part.faces, dtype=np.uint32).tobytes())
            self.buffers.extend((vertex, index))
            preview = self.ctx.vertex_array(self.preview_program,
                [(vertex, "3f 12x 2f", "position", "uv")], index)
            depth = self.ctx.vertex_array(self.depth_program,
                [(vertex, "3f 20x", "position")], index)
            atlas_indices = index
            if atlas_faces is not None and number in atlas_faces:
                faces = np.ascontiguousarray(part.faces[atlas_faces[number]], dtype=np.uint32)
                if not len(faces):
                    raise ValueError("A restricted texture atlas needs at least one triangle")
                atlas_indices = self.ctx.buffer(faces.tobytes())
                self.buffers.append(atlas_indices)
            atlas = self.ctx.vertex_array(self.atlas_program,
                [(vertex, "3f 3f 2f", "position", "normal", "uv")], atlas_indices)
            self.geometry.append((preview, depth, atlas))
            if part.image not in texture_cache:
                texture_cache[part.image] = self.texture(room.original[part.image])
            self.original.append(texture_cache[part.image])
        for part in reference_parts:
            vertex = self.ctx.buffer(np.ascontiguousarray(part.position, dtype="f4").tobytes())
            index = self.ctx.buffer(np.ascontiguousarray(part.faces, dtype="u4").tobytes())
            self.buffers.extend((vertex, index))
            self.reference.append(self.ctx.vertex_array(self.depth_program, [(vertex, "3f", "position")], index))
        self.targets = {}
        self.project["photo"] = 1
        self.project["mesh_depth"] = 2
        self.project["source_depth"] = 3
        self.project["source_tolerance"] = self.source_tolerance if self.reference else 0.0
        self.project["symmetric_source_depth"] = False
        self.project["extent"] = self.extent

    def texture(self, image):
        size = (image.shape[1], image.shape[0]) if isinstance(image, np.ndarray) else image.size
        components = image.shape[2] if isinstance(image, np.ndarray) else len(image.getbands())
        texture = self.ctx.texture(size, components, image.tobytes(), alignment=1)
        texture.build_mipmaps()
        texture.repeat_x = texture.repeat_y = False
        return texture

    @staticmethod
    def vertex_data(part):
        return np.ascontiguousarray(np.column_stack((part.position, part.normal, part.uv)),
                                    dtype=np.float32).tobytes()

    def refresh_geometry(self, index, part):
        self.vertex_buffers[index].write(self.vertex_data(part))

    @staticmethod
    def set_camera(program, camera):
        k = camera.intrinsics
        program["intrinsics"] = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        program["view"].write(np.asarray(camera.view.T, dtype="f4").tobytes())
        program["size"] = (camera.width, camera.height)

    def render(self, camera, textures=None, depth=False, reference=False, only=None):
        size = (camera.width, camera.height)
        key = (size, depth, reference)
        if key not in self.targets:
            color = self.ctx.texture(size, 1 if depth else 4, dtype="f4" if depth else "f1")
            color.filter = (gl.NEAREST, gl.NEAREST)
            color.repeat_x = color.repeat_y = False
            z_buffer = self.ctx.depth_renderbuffer(size)
            self.targets[key] = (color, self.ctx.framebuffer(color, z_buffer))
        color, target = self.targets[key]
        target.use()
        target.clear(0, 0, 0, 0)
        self.ctx.enable_only(gl.DEPTH_TEST)
        program = self.depth_program if depth else self.preview_program
        self.set_camera(program, camera)
        program["clip_range"] = (self.extent * 0.0004, self.extent * 8.0)
        if reference:
            for instance in self.reference:
                instance.render(gl.TRIANGLES)
            return color
        materials = textures if textures is not None else self.original
        for number in (range(len(self.geometry)) if only is None else only):
            instances = self.geometry[number]
            if not depth:
                materials[number].use(0)
            instances[int(depth)].render(gl.TRIANGLES)
        if depth:
            return color
        return np.frombuffer(color.read(), np.uint8).reshape(camera.height, camera.width, 4)

    def read_depth(self, camera, only=None):
        result = self.render(camera, depth=True, only=only)
        return np.frombuffer(result.read(), np.float32).reshape(camera.height, camera.width)

    def part_depth(self, camera, positions, faces):
        """Render a proposed part in isolation, using the same calibrated projection."""
        color = self.render(camera, depth=True, only=())
        buffer = self.ctx.buffer(np.ascontiguousarray(positions, dtype="f4").tobytes())
        indices = self.ctx.buffer(np.ascontiguousarray(faces, dtype="u4").tobytes())
        vao = self.ctx.vertex_array(self.depth_program, [(buffer, "3f", "position")], indices)
        try:
            vao.render(gl.TRIANGLES)
            return np.frombuffer(color.read(), np.float32).reshape(camera.height, camera.width)
        finally:
            vao.release()
            buffer.release()
            indices.release()

    def atlas(self, index):
        size = self.original[index].size
        pos = self.ctx.texture(size, 4, dtype="f4")
        normals = self.ctx.texture(size, 4, dtype="f2")
        total = self.ctx.texture(size, 4, dtype="f4")
        detail = self.ctx.texture(size, 4, dtype="f2")
        for attachments in ((pos, normals), (total, detail)):
            target = self.ctx.framebuffer(attachments)
            target.use()
            target.clear()
            self.ctx.enable_only(0)
            if attachments[0] is pos:
                self.geometry[index][2].render(gl.TRIANGLES)
            target.release()
        return Atlas(pos, normals, total, detail)

    def accumulate(self, camera, image, gain, quality, atlases):
        if self.reference:
            self.render(camera, depth=True, reference=True).use(3)
        depth = self.render(camera, depth=True)
        depth.use(2)
        if not self.reference:
            depth.use(3)
        photo = self.texture(image)
        photo.use(1)
        self.set_camera(self.project, camera)
        self.project["camera"] = tuple(camera.center)
        self.project["gain"] = gain
        self.project["quality"] = quality
        for index, atlas in atlases.items():
            self.project["use_reference_color"] = bool(self.trusted_colors[index])
            self.original[index].use(0)
            atlas.position.bind_to_image(0, read=True, write=False)
            atlas.normals.bind_to_image(1, read=True, write=False)
            atlas.total.bind_to_image(2)
            atlas.detail.bind_to_image(3)
            width, height = atlas.position.size
            self.project.run((width + 15) // 16, (height + 15) // 16, 1)
        self.ctx.memory_barrier()
        photo.release()

    def finish(self, index, atlas, strength):
        width, height = atlas.position.size
        output = self.ctx.texture((width, height), 4)
        self.original[index].use(0)
        atlas.position.bind_to_image(0, read=True, write=False)
        atlas.total.bind_to_image(2, read=True, write=False)
        atlas.detail.bind_to_image(3, read=True, write=False)
        output.bind_to_image(4, read=False, write=True)
        self.resolve["strength"] = strength
        self.resolve.run((width + 15) // 16, (height + 15) // 16, 1)
        self.ctx.memory_barrier()
        data = np.frombuffer(output.read(), np.uint8).reshape(height, width, 4).copy()
        output.release()
        return data

    def close(self):
        self.ctx.release()
