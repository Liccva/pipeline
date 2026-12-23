"""Import camera calibration and read the original archive without extracting it."""

from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import zipfile
import zlib

import cv2
import numpy as np


LOCAL_FROM_SFM = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def photos(archive):
    unique = {}
    for entry in archive.infolist():
        if Path(entry.filename).suffix.lower() in {".jpeg", ".jpg", ".png"}:
            unique.setdefault((entry.CRC, entry.file_size), entry)
    return unique


@dataclass
class Camera:
    member: str
    identifier: str
    width: int
    height: int
    intrinsics: np.ndarray
    distortion: np.ndarray
    rotation: np.ndarray
    center: np.ndarray

    @classmethod
    def from_json(cls, item):
        return cls(item["member"], item["identifier"], item["width"], item["height"],
                   *(np.array(item[key], dtype=np.float64) for key in
                     ("intrinsics", "distortion", "rotation", "center")))

    def scaled(self, width):
        width = min(width, self.width)
        height = round(self.height * width / self.width)
        scale = np.array((width / self.width, height / self.height))
        k = np.array(self.intrinsics, dtype=np.float64, copy=True)
        k[:2, :2] *= scale[:, None]
        k[:2, 2] = (k[:2, 2] + 0.5) * scale - 0.5
        return Camera(self.member, self.identifier, width, height, k,
                      self.distortion, self.rotation, self.center)

    @property
    def view(self):
        transform = np.eye(4)
        transform[:3, :3] = self.rotation
        transform[:3, 3] = -self.rotation @ self.center
        return transform


def alicevision_camera(view, intrinsic, pose, member):
    """AliceVision SfM to the local coordinates of the Blender Y-up GLB."""
    if intrinsic["type"] not in ("pinhole", "radial1", "radial3"):
        raise ValueError(f"Unsupported AliceVision lens: {intrinsic['type']}")
    width, height = int(view["width"]), int(view["height"])
    fx = float(intrinsic["focalLength"]) * width / float(intrinsic["sensorWidth"])
    fy = fx / float(intrinsic.get("pixelRatio", 1))
    cx, cy = np.array(intrinsic["principalPoint"], dtype=float) + (width / 2, height / 2)
    radial = [float(x) for x in intrinsic.get("distortionParams", [])]
    k1, k2, k3 = (radial + [0, 0, 0])[:3]
    rotation = np.array(pose["rotation"], dtype=float).reshape(3, 3).T
    center = np.array(pose["center"], dtype=float)
    return Camera(member, str(view["viewId"]), width, height,
                  np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array([k1, k2, 0, 0, k3]),
                  rotation @ LOCAL_FROM_SFM.T, LOCAL_FROM_SFM @ center)


def camera_record(camera):
    return dict(member=camera.member, identifier=camera.identifier, width=camera.width, height=camera.height,
                intrinsics=camera.intrinsics.tolist(), distortion=camera.distortion.tolist(),
                rotation=camera.rotation.tolist(), center=camera.center.tolist())


def import_alicevision(sfm, frames, mesh, source, output, calibration_report):
    data = json.loads(sfm.read_text(encoding="utf-8"))
    excluded = set()
    if calibration_report:
        excluded = set(json.loads(calibration_report.read_text(encoding="utf-8")).get("excluded_cameras", []))
    poses = {item["poseId"]: item["pose"]["transform"] for item in data["poses"]}
    intrinsics = {item["intrinsicId"]: item for item in data["intrinsics"]}
    cameras = {}
    with zipfile.ZipFile(source) as archive:
        unique = photos(archive)
        for view in data["views"]:
            identifier = view["viewId"]
            if view["poseId"] not in poses or identifier in excluded:
                continue
            path = frames / Path(view["path"]).name
            if not path.is_file():
                continue
            raw = path.read_bytes()
            entry = unique.get((zlib.crc32(raw), len(raw)))
            if entry is None or raw != archive.read(entry):
                continue
            camera = alicevision_camera(view, intrinsics[view["intrinsicId"]], poses[view["poseId"]], entry.filename)
            cameras[entry.filename] = camera_record(camera)
    if len(cameras) < 8:
        raise ValueError(f"Only {len(cameras)} byte-verified photo/pose pairs")
    manifest = dict(schema=1, mesh_sha256=fingerprint(mesh), archive_sha256=fingerprint(source),
                    unique_photos=len(unique), excluded_by_calibration=len(excluded),
                    cameras=[cameras[key] for key in sorted(cameras, key=lambda name: Path(name).stem)])
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(cameras)}/{len(unique)} camera/photo pairs -> {output}", flush=True)


def read_photo(archive, original, camera, maps):
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    pixels = cv2.imdecode(np.frombuffer(archive.read(original.member), np.uint8), flags)
    if pixels is None or pixels.shape[:2] != (original.height, original.width):
        raise ValueError(f"Invalid size in {original.member}")
    if pixels.shape[:2] != (camera.height, camera.width):
        pixels = cv2.resize(pixels, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
    key = (camera.width, camera.height, camera.intrinsics.tobytes(), camera.distortion.tobytes())
    if key not in maps:
        maps[key] = cv2.initUndistortRectifyMap(camera.intrinsics, camera.distortion, None,
                     camera.intrinsics, (camera.width, camera.height), cv2.CV_16SC2)
    rectified = cv2.remap(pixels, *maps[key], cv2.INTER_LINEAR)
    return cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sfm", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--calibration-report", type=Path)
    parser.add_argument("--mesh", type=Path, default=Path("room.glb"))
    parser.add_argument("--photos", type=Path, default=Path("photos.zip"))
    parser.add_argument("--out", type=Path, default=Path("room_cameras.json"))
    args = parser.parse_args()
    import_alicevision(args.sfm, args.frames, args.mesh, args.photos, args.out, args.calibration_report)
