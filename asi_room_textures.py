"""Masks and UV completion for photographs projected onto newly created geometry."""

import cv2
import numpy as np

from structure_scene import panel
from structure_vision import project


def object_photo(camera, rgb, observations):
    row = observations[camera.identifier]
    silhouette = row.mask.astype("u1")
    inside = cv2.erode(silhouette, np.ones((3, 3), "u1"))
    if inside.sum() < .76 * silhouette.sum():
        inside = silhouette
    high_resolution = cv2.resize(inside, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)
    return np.dstack((rgb, 255 * high_resolution))


def fill_object_charts(pixels):
    """Fill only within an individual UV chart, with observed colors as seeds."""
    alpha = pixels[:, :, 3]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(alpha > 0, dtype="u1"),
                                                               connectivity=4)
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        region = np.s_[y:y + height, x:x + width]
        patch = pixels[region]
        chart = labels[region] == label
        seed = chart & (patch[:, :, 3] >= 130)
        missing = chart & (patch[:, :, 3] < 130)
        if seed.sum() < 4 or not missing.any():
            continue
        _, nearest = cv2.distanceTransformWithLabels(np.ascontiguousarray(~seed, dtype="u1"),
                                                     cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        rgb = patch[:, :, :3]
        palette = np.zeros((int(nearest.max()) + 1, 3), "u1")
        palette[nearest[seed]] = rgb[seed]
        inferred = palette[nearest[missing]].astype("f4")
        blend = np.clip((patch[:, :, 3][missing].astype("f4") - 64) / 66., 0., 1.)[:, None]
        rgb[missing] = np.rint(rgb[missing] * blend + inferred * (1. - blend)).astype("u1")
    return pixels


def add_photo_backdrops(scene, layout, apertures, cameras, photo_rows, texture_size):
    """Recessed surfaces for the appearance through photographed glazed apertures."""
    jobs = []
    for opening in apertures:
        if opening["kind"] not in ("Glass", "Window"):
            continue
        axis, side = opening["axis"], opening["sign"]
        cross = 2 - axis
        low, high = layout.low.copy(), layout.high.copy()
        lo_u, lo_y, hi_u, hi_y = opening["rect"]
        frame = np.clip([lo_u, lo_y, hi_u, hi_y],
                        [low[cross], low[1], low[cross], low[1]],
                        [high[cross], high[1], high[cross], high[1]])
        if min(frame[2:] - frame[:2]) < .28:
            continue
        low[cross], low[1], high[cross], high[1] = frame
        face = (low[axis] if side < 0 else high[axis]) + .135 * side
        low[axis], high[axis] = sorted((face, face + side * .012))
        vertices, normals, uv, triangles = panel(low, high, axis, -side)
        corners = layout.local(vertices[:4])
        choices = []
        for record in photo_rows:
            camera = cameras[record["index"]].scaled(640)
            screen, depth = project(camera, corners)
            if np.any(depth <= 0):
                continue
            begin, end = screen.min(axis=0), screen.max(axis=0)
            span = end - begin
            if span.min() < 16:
                continue
            clipping = np.minimum(end, [camera.width, camera.height]) - np.maximum(begin, 0)
            coverage = float(np.prod(np.maximum(clipping, 0)) / np.prod(span))
            center = layout.points(camera.center)
            ray = vertices[:4].mean(0) - center
            facing = side * ray[axis] / max(np.linalg.norm(ray), .001)
            rank = coverage**3 * max(0., facing)**2 * min(1., np.prod(span) / 42_000)
            if coverage >= .80 and facing >= .32:
                choices.append((rank, record))
        if not choices:
            continue
        name = f"View_through_glazing_{len(jobs) + 1:02d}"
        geom = vertices, normals, uv, triangles
        primary = max(choices, key=lambda choice: choice[0])[1]
        scene.add_surface(name, "Wall", geom, layout, texture_size, dict(method="photographic_glazing_backdrop",
                          source_frame=primary["index"], opening=opening["rect"], depth_offset_m=.135))
        jobs.append((len(scene.parts) - 1, [primary]))
    return jobs
