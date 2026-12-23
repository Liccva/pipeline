"""Exclude temporary targets and foreground objects from architectural textures."""

from collections import defaultdict

import cv2
import numpy as np

from structure_quality import fill_unseen
from structure_vision import project, unproject, unpack_masks


FOREGROUND = ("Chair", "Desk", "Sofa", "Cabinet", "Divider", "Monitor", "Person")


def marker_quads(detector, rgb):
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return []
    return [(int(marker), quad.reshape(4, 2)) for marker, quad in zip(ids.ravel(), corners)
            if marker in (0, 1, 2)]


def marker_detector():
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.ArucoDetector(dictionary, parameters)


def recover_floor_targets(layout, cameras, people, holdout):
    detector = marker_detector()
    groups = defaultdict(list)
    for index, original in enumerate(cameras):
        masks = people.get(original.identifier)
        if index in holdout or masks is None:
            continue
        photo_path = masks.with_name(masks.name.replace("-masks.npz", ".png"))
        if not photo_path.is_file():
            continue
        photo = cv2.imdecode(np.fromfile(photo_path, "u1"), cv2.IMREAD_COLOR)
        if photo is None:
            continue
        camera = original.scaled(photo.shape[1])
        origin = layout.points(camera.center)
        rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
        for marker, corners in marker_quads(detector, rgb):
            direction = layout.points(unproject(camera, *corners.T, np.ones(4))) - origin
            if np.any(direction[:, 1] >= -.10 * np.linalg.norm(direction, axis=1)):
                continue
            quad = origin + direction * ((layout.low[1] - origin[1]) / direction[:, 1])[:, None]
            side = np.linalg.norm(np.roll(quad, 1, axis=0) - quad, axis=1)
            if side.min() < .055 or side.max() > .26 or side.max() / side.min() > 1.6:
                continue
            center = quad.mean(axis=0)
            matching = next((group for group in groups[marker]
                             if np.linalg.norm(center - group[0].mean(axis=0)) < .13), None)
            if matching is None:
                groups[marker].append([quad])
            else:
                matching.append(quad)
    return [layout.local(np.median(group, axis=0)) for instances in groups.values()
            for group in instances if len(group) >= 3]


def mask_architecture(camera, photo, people, markers, foreground=FOREGROUND):
    mask = np.zeros(photo.shape[:2], dtype="u1")
    path = people.get(camera.identifier)
    if path is not None:
        labels, scores, masks = unpack_masks(path)
        selected = np.isin(labels, foreground) & (scores >= .24)
        if selected.any():
            blocked = np.any(masks[selected], axis=0).astype("u1")
            blocked = cv2.dilate(blocked, np.ones((11, 11), "u1"))
            mask |= cv2.resize(blocked, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)

    def cover(quad):
        center = quad.mean(axis=0)
        paper = center + (quad - center) * 2.6
        cv2.fillConvexPoly(mask, np.rint(paper).astype("i4"), 1)

    for marker in markers:
        corners, depth = project(camera, marker)
        if (depth > .01).all() and np.ptp(corners, axis=0).max() < max(camera.width, camera.height) * .36:
            cover(corners)
    ratio = min(1., 1280 / camera.width)
    preview = cv2.resize(photo, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA) if ratio < 1 else photo
    for _, corners in marker_quads(marker_detector(), preview):
        cover(corners / ratio)
    return np.dstack((photo, 255 * (1 - mask)))


def complete_texture(pixels, kind, layout, part, markers):
    pixels = fill_unseen(pixels, kind)
    if kind != "Floor" or not markers:
        return pixels
    points = layout.points(part.position)
    directions = part.normal @ np.linalg.inv(layout.room_from_local)
    inside = np.isclose(points[:, 1], layout.low[1], atol=.001) & (directions[:, 1] > 0)
    chart = np.column_stack((points[inside][:, [0, 2]], np.ones(inside.sum())))
    transform = np.linalg.lstsq(chart, part.uv[inside], rcond=None)[0]
    height, width = pixels.shape[:2]
    targets = np.zeros((height, width), dtype="u1")
    for quad in markers:
        world = layout.points(quad)[:, [0, 2]]
        uv = np.column_stack((world, np.ones(len(world)))) @ transform
        center = uv.mean(axis=0)
        paper = (center + (uv - center) * 3.15) * [width, height]
        cv2.fillConvexPoly(targets, np.rint(paper).astype("i4"), 1)
    count, regions, stats, _ = cv2.connectedComponentsWithStats(targets, connectivity=8)
    padding = max(10, round(width * .006))
    for label in range(1, count):
        x, y, span_x, span_y, _ = stats[label]
        x0, y0 = max(0, x - 3 * padding), max(0, y - 3 * padding)
        x1, y1 = min(width, x + span_x + 3 * padding), min(height, y + span_y + 3 * padding)
        zone = np.s_[y0:y1, x0:x1]
        mask = regions[zone] == label
        distance = cv2.distanceTransform((~mask).astype("u1"), cv2.DIST_L2, 5)
        crop = pixels[zone]
        support = ((distance >= padding) & (distance < 2.8 * padding) &
                   (crop[:, :, 3] >= 145) & (targets[zone] == 0))
        if support.sum() < 100:
            continue
        rgb = crop[:, :, :3].astype(np.float32)
        row, col = np.indices(mask.shape, dtype=np.float32)
        features = np.stack((col / max(1, span_x), row / max(1, span_y), np.ones_like(row)), axis=-1)
        design = features[support][::4]
        observed = rgb[support][::4]
        center = np.median(observed, axis=0)
        deviation = np.linalg.norm(observed - center, axis=1)
        stable = deviation <= max(9., np.quantile(deviation, .80))
        trend = np.linalg.lstsq(design[stable], observed[stable], rcond=None)[0]
        repair = np.clip(features @ trend, center - 22, center + 22)
        blend = np.clip(1. - distance / padding, 0, 1) * (crop[:, :, 3] > 0)
        crop[:, :, :3] = np.rint(rgb * (1 - blend[:, :, None]) + repair * blend[:, :, None]).astype("u1")
    return pixels
