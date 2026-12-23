"""Procedural alternatives for the ASI auditorium's armless seating."""

from itertools import product

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull

from structure_scene import place
from structure_vision import project


STYLES = ("sled", "four_legs", "cantilever")


def rounded_pad(center, axes, size, radius):
    u, v, normal = np.eye(3)[list(axes)]
    sections = []
    for height, taper in ((-.5, .93), (-.27, 1.), (.28, 1.), (.5, .93)):
        ring = []
        for corner in range(4):
            angles = np.linspace(corner * np.pi / 2, (corner + 1) * np.pi / 2, 5)
            direction = np.array([np.cos(np.mean(angles)), np.sin(np.mean(angles))])
            offset = np.sign(direction) * (np.asarray(size[:2]) / 2 - radius)
            outline = (offset + radius * np.column_stack((np.cos(angles), np.sin(angles)))) * taper
            ring.append(outline[:, :1] * u + outline[:, 1:] * v)
        sections.append(np.concatenate(ring) + size[2] * height * normal)
    return np.concatenate(sections) + center


def tube(first, last, radius=.015):
    first, last = np.asarray(first), np.asarray(last)
    span = last - first
    direction = span / np.linalg.norm(span)
    side = np.cross(direction, np.eye(3)[np.abs(direction).argmin()])
    side /= np.linalg.norm(side)
    other = np.cross(direction, side)
    angle = np.arange(10) * (2 * np.pi / 10)
    ring = radius * (np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * other)
    return np.concatenate((ring + first, ring + last))


def chair_components(style):
    seat = rounded_pad((.5, .52, .54), (0, 2, 1), (.90, .82, .085), .11)
    back = rounded_pad((.5, .767, .155), (0, 1, 2), (.89, .455, .064), .10)
    back[:, 2] -= (back[:, 1] - .64) * .24
    parts = [(seat, "seat"), (back, "back")]
    for x in (.14, .86):
        front = (x, .484, .82)
        rear = (x, .48, .23)
        if style == "sled":
            rail = [(x, .025, .94), (x, .024, .16)]
            pairs = ((front, rail[0]), (rail[0], rail[1]), (rail[1], rear), (rear, front))
        elif style == "cantilever":
            spine = [(x, .024, .90), (x, .024, .105)]
            pairs = ((rear, front), (front, spine[0]), (spine[0], spine[1]))
        else:
            pairs = ((front, (x, .02, .92)), (rear, (x, .02, .14)), (rear, front))
        parts.extend((tube(a, b), "frame") for a, b in pairs)
        parts.append((tube(rear, (x, .68, .173), .024), "rim"))
    return parts


def prepare_asset(components, back, frame, texture_size):
    import xatlas

    vertices, normals, faces, colors = [], [], [], []
    palette = dict(seat=(42, 40, 39), back=(39, 37, 36) if back == "mesh" else (47, 45, 43),
                   rim=(33, 32, 31), frame=(143, 142, 137) if frame == "silver" else (51, 49, 47))
    offset = 0
    for points, role in components:
        hull = ConvexHull(points)
        tri = hull.simplices.copy()
        a, b, c = points[tri].transpose(1, 0, 2)
        wrong = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
        tri[wrong] = tri[wrong][:, ::-1]
        corners, mapping = np.unique(tri, return_inverse=True)
        tri = mapping.reshape(-1, 3)
        positions = points[corners]
        normal = np.zeros_like(positions)
        for column, other, last in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            u = positions[tri[:, other]] - positions[tri[:, column]]
            v = positions[tri[:, last]] - positions[tri[:, column]]
            cosine = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
            angle = np.arccos(np.clip(cosine, -1, 1))
            np.add.at(normal, tri[:, column], hull.equations[:, :3] * angle[:, None])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        vertices.append(positions)
        normals.append(normal)
        faces.append(tri + offset)
        colors.extend([palette[role]] * len(positions))
        offset += len(positions)
    vertices, normals, faces = np.vstack(vertices), np.vstack(normals), np.vstack(faces)
    mapping, triangles, uv = xatlas.parametrize(vertices.astype("f4"), faces.astype("u4"))
    image = np.full((texture_size, texture_size, 3), 41, dtype="u1")
    pixel = np.rint(uv * (texture_size - 1)).astype("i4")
    color = np.asarray(colors)[mapping].tolist()
    for tri in triangles:
        cv2.fillConvexPoly(image, pixel[tri], color[tri[0]])
    return (vertices[mapping], normals[mapping], uv, triangles), Image.fromarray(image)


def fit_row(components, chairs, layout):
    points = np.vstack([vertices for vertices, _ in components])
    splits = np.split(np.arange(len(points)), np.cumsum([len(vertices) for vertices, _ in components])[:-1])
    dummy = (points, np.ones_like(points), np.zeros((len(points), 2)), np.empty((0, 3), "u4"))
    width_limit = min(.51, min(np.diff([item["center"][0] for item in chairs]), default=.54) - .013)
    minimum = np.array([.36, .73, .43])
    maximum = np.array([width_limit, .99, .68])
    size_start = np.clip([.46, .86, .53], minimum, maximum)

    def score(pose, frames):
        vertices = layout.local(place(dummy, *pose)[0])
        scores = []
        for camera, mask in frames:
            uv, depth = project(camera, vertices)
            pixel = np.rint(np.clip(uv, -12000, 12000)).astype("i4")
            test = np.zeros(mask.shape, "u1")
            for subset in splits:
                if np.all(depth[subset] > 0):
                    cv2.fillConvexPoly(test, cv2.convexHull(pixel[subset]), 1)
            scores.append(np.count_nonzero(mask & test) / max(1, np.count_nonzero(mask | test)))
        return float(np.median(scores))

    def fit(item, initial_size, shared_dimensions=False):
        width, height, depth = initial_size
        wall = layout.high[2]
        pose = (np.array([item["center"][0], layout.low[1] + height / 2, wall - depth * .53]),
                initial_size.copy(), np.pi)
        best = score(pose, item["fit_views"])
        axes = range(6) if shared_dimensions else (0, 1, 2)
        for step, turn in ((.055, .12), (.027, .06), (.013, .035)):
            for axis, direction in product(axes, (-1, 1)):
                center, size, yaw = pose[0].copy(), pose[1].copy(), pose[2]
                if axis == 2:
                    yaw += direction * turn
                elif axis < 2:
                    center[(0, 2)[axis]] += direction * step
                else:
                    size[axis - 3] = np.clip(size[axis - 3] + direction * step, minimum[axis - 3], maximum[axis - 3])
                center[1] = layout.low[1] + size[1] / 2
                if abs(center[0] - item["center"][0]) > .12 or abs(yaw - np.pi) > .20:
                    continue
                if center[2] + size[2] * .48 > wall + .025 or center[2] < wall - .52:
                    continue
                candidate = (center, size, yaw)
                value = score(candidate, item["fit_views"])
                if value > best:
                    pose, best = candidate, value
        return pose, best

    exemplar = max(chairs, key=lambda item: len(item["fit_views"]))
    pose, _ = fit(exemplar, size_start, shared_dimensions=True)
    fitted = []
    for chair in chairs:
        pose_i, train = fit(chair, pose[1])
        fitted.append(dict(pose=pose_i, training_iou=train, check_iou=score(pose_i, chair["check_views"])))
    return fitted
