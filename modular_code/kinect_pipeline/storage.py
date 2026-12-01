"""Strict native frame bundles with backend provenance, units, and hashes."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

CAMERA_FRAME = "kinect_v1_sdk_skeleton"
FREENECT_CAMERA_FRAME = "kinect_v1_freenect_depth"
V2_CAMERA_FRAME = "kinect_v2_depth_xright_yup_zforward"
CAMERA_FRAMES = frozenset((CAMERA_FRAME, FREENECT_CAMERA_FRAME, V2_CAMERA_FRAME))
FREENECT_MAPPING = "libfreenect_factory_per_frame_v1"
V2_MAPPINGS = {
    "libfreenect2": "libfreenect2_factory_rectified_v1",
    "windows-sdk2": "SDK_2.0_per_frame",
}


@dataclass
class Frame:
    rgb: np.ndarray
    depth_mm: np.ndarray
    xyz_m: np.ndarray
    color_uv: np.ndarray
    metadata: dict
    native_depth_mm: np.ndarray | None = None

    def validate(self):
        h, w = self.depth_mm.shape
        m = self.metadata
        is_v2 = (
            m.get("camera_frame") == V2_CAMERA_FRAME
            and m.get("backend") in V2_MAPPINGS
            and m.get("sensor_type") == "kinect_v2"
            and m.get("mapping") == V2_MAPPINGS.get(m.get("backend"))
        )
        v2_linux = is_v2 and m["backend"] == "libfreenect2"
        if is_v2:
            dtype = np.float32 if v2_linux else np.uint16
            if self.depth_mm.dtype != dtype or (h, w) != (424, 512):
                raise ValueError("Expected native-size 512x424 Kinect v2 millimeter depth")
            if self.rgb.shape != (1080, 1920, 3) or self.rgb.dtype != np.uint8:
                raise ValueError("Expected native 1920x1080 Kinect v2 RGB; no resizing")
            if m.get("depth_units") != "mm" or m.get("depth_format") != (
                "float32_mm_rectified" if v2_linux else "uint16_mm"
            ):
                raise ValueError("Invalid Kinect v2 depth format or units")
            if v2_linux and (
                self.native_depth_mm is None
                or self.native_depth_mm.shape != (h, w)
                or self.native_depth_mm.dtype != np.float32
            ):
                raise ValueError(
                    "Preserve the original Kinect v2 float depth alongside rectified depth"
                )
        elif self.depth_mm.dtype != np.uint16 or (h, w) != (480, 640):
            raise ValueError("Expected native 640x480 uint16 millimeter depth")
        if not is_v2 and (self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8):
            raise ValueError("Expected native uint8 RGB; no resizing is permitted")
        if self.xyz_m.shape != (h, w, 3) or self.color_uv.shape != (h, w, 2):
            raise ValueError("SDK maps must belong to the same native depth grid")
        if not np.issubdtype(self.color_uv.dtype, np.integer):
            raise ValueError("Expected integer SDK color coordinates")
        is_windows = (
            m.get("camera_frame") == CAMERA_FRAME and m.get("mapping") == "SDK_1.8_per_frame"
        )
        is_linux = (
            m.get("camera_frame") == FREENECT_CAMERA_FRAME
            and m.get("mapping") == FREENECT_MAPPING
            and m.get("backend") == "libfreenect"
        )
        if not (is_windows or is_linux or is_v2):
            raise ValueError("Unsupported frame convention or mapping provenance")
        if is_linux and (
            m.get("depth_format") != "FREENECT_DEPTH_MM" or m.get("depth_units") != "mm"
        ):
            raise ValueError("Linux capture requires native FREENECT_DEPTH_MM millimeters")
        # Linux exports fractional milliseconds; allow only floating-point
        # roundoff at the 20 ms boundary, not an additional timing budget.
        if (
            not np.isfinite([m["color_timestamp_ms"], m["depth_timestamp_ms"]]).all()
            or abs(m["color_timestamp_ms"] - m["depth_timestamp_ms"]) > 20 + 1e-6
        ):
            raise ValueError("RGB/depth timestamp difference exceeds 20 ms")
        valid = (
            (self.depth_mm >= 500) & (self.depth_mm < 10000)
            if is_v2
            else (self.depth_mm >= 800) & (self.depth_mm <= 4000)
        )
        if not valid.any():
            raise ValueError("No usable default-mode depth")
        if not np.isfinite(self.xyz_m[valid]).all():
            raise ValueError("SDK XYZ contains nonfinite measurements")
        if np.max(np.abs(self.xyz_m[..., 2][valid] - self.depth_mm[valid] / 1000)) > 0.002:
            raise ValueError("XYZ Z and millimeter depth disagree: packed data or mismatched files")
        if m.get("near_mode"):
            raise ValueError("This version only supports default depth mode")
        # Verify against the producing backend's model, including raster Y sign.
        y, x = np.indices((h, w))
        ray_x = self.xyz_m[..., 0][valid] / self.xyz_m[..., 2][valid]
        ray_y = self.xyz_m[..., 1][valid] / self.xyz_m[..., 2][valid]
        if is_linux or v2_linux:
            intrinsics = m.get("depth_intrinsics", {})
            if not isinstance(intrinsics, dict):
                raise ValueError("Invalid factory depth intrinsics")
            parameters = np.array(
                [intrinsics.get(k, np.nan) for k in ("fx", "fy", "cx", "cy")], dtype=float
            )
            if (
                not np.isfinite(parameters).all()
                or np.any((parameters[:2] < 100) | (parameters[:2] > 2000))
                or (not v2_linux and not np.array_equal(parameters[2:], [320, 240]))
                or (v2_linux and not (0 <= parameters[2] < w and 0 <= parameters[3] < h))
            ):
                raise ValueError("Invalid factory depth intrinsics")
            fx, fy, cx, cy = parameters
            offset = 0.5 if v2_linux else 0
            nominal_x = (x[valid] + offset - cx) / fx
            nominal_y = -(y[valid] + offset - cy) / fy
            tolerance = 1e-5
        elif not is_v2:
            nominal_x = (x[valid] - 320) * 0.003501 / 2
            nominal_y = -(y[valid] - 240) * 0.003501 / 2
            tolerance = 0.02
        else:
            # SDK 2 maps include lens distortion. Validate raster signs without
            # imposing an inaccurate pinhole model on factory-calibrated rays.
            for raster, ray, sign in ((x[valid], ray_x, 1), (y[valid], ray_y, -1)):
                if np.ptp(raster) > 20 and np.corrcoef(raster, ray)[0, 1] * sign < 0.9:
                    raise ValueError("XYZ ray convention disagrees with native depth grid")
            return
        if (
            np.percentile(np.abs(ray_x - nominal_x), 99) > tolerance
            or np.percentile(np.abs(ray_y - nominal_y), 99) > tolerance
        ):
            raise ValueError("XYZ ray convention disagrees with native depth grid")


def hashes(frame):
    return {
        name: hashlib.sha256(np.ascontiguousarray(getattr(frame, name)).tobytes()).hexdigest()
        for name in ("rgb", "depth_mm", "xyz_m", "color_uv", "native_depth_mm")
        if getattr(frame, name) is not None
    }


def save_frame(path, frame):
    if frame.metadata.get("geometry_is_derived"):
        raise ValueError("Preserve native frame bundles; save calibrated geometry as a derived cloud")
    frame.validate()
    meta = dict(frame.metadata, array_sha256=hashes(frame))
    extra = {"native_depth_mm": frame.native_depth_mm} if frame.native_depth_mm is not None else {}
    np.savez_compressed(
        path,
        rgb=frame.rgb,
        depth_mm=frame.depth_mm,
        xyz_m=frame.xyz_m,
        color_uv=frame.color_uv,
        metadata=json.dumps(meta),
        **extra,
    )


def load_frame(path):
    with np.load(path, allow_pickle=False) as f:
        frame = Frame(
            *(f[k].copy() for k in ("rgb", "depth_mm", "xyz_m", "color_uv")),
            json.loads(str(f["metadata"])),
            f["native_depth_mm"].copy() if "native_depth_mm" in f else None,
        )
    frame.validate()
    if frame.metadata.get("array_sha256") != hashes(frame):
        raise ValueError("Frame integrity check failed")
    return frame


def import_capture(directory, pose_id=None):
    directory = Path(directory)
    m = json.loads((directory / "capture.json").read_text())
    m["pose_id"] = pose_id or m.get("pose_id", directory.name)
    windows = (
        m.get("schema_version") == 2
        and m.get("camera_frame") == CAMERA_FRAME
        and m.get("mapping") == "SDK_1.8_per_frame"
    )
    linux = (
        m.get("schema_version") == 3
        and m.get("backend") == "libfreenect"
        and m.get("camera_frame") == FREENECT_CAMERA_FRAME
        and m.get("mapping") == FREENECT_MAPPING
    )
    v2 = (
        m.get("schema_version") == 4
        and m.get("sensor_type") == "kinect_v2"
        and m.get("camera_frame") == V2_CAMERA_FRAME
        and m.get("backend") in V2_MAPPINGS
        and m.get("mapping") == V2_MAPPINGS[m["backend"]]
    )
    w, h = m["width"], m["height"]
    cw, ch = (m.get("color_width"), m.get("color_height")) if v2 else (640, 480)
    if (
        not (windows or linux or v2)
        or (w, h) != ((512, 424) if v2 else (640, 480))
        or (cw, ch) != ((1920, 1080) if v2 else (640, 480))
    ):
        raise ValueError("Unsupported capture schema")
    times = [p["depth_timestamp_ms"] for p in m["pairs"]]
    if len(times) < 3 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Need at least three distinct, ordered depth frames")
    frames = []
    for pair in m["pairs"]:
        folder = directory / pair["directory"]
        if folder.resolve().parent != directory.resolve():
            raise ValueError("Pair directory escapes capture")

        def read(name, dtype, shape):
            a = np.fromfile(folder / name, dtype=dtype)
            if a.size != np.prod(shape):
                raise ValueError(f"{folder / name}: incorrect byte count")
            return a.reshape(shape)

        bgra = read("color_bgra.raw", np.uint8, (ch, cw, 4))
        frame = Frame(
            bgra[..., [2, 1, 0]].copy(),
            read("depth_mm.raw", "<f4" if v2 and m["backend"] == "libfreenect2" else "<u2", (h, w)),
            read("xyz_m.raw", "<f4", (h, w, 3)),
            read("depth_to_color.raw", "<i4", (h, w, 2)),
            {
                **{k: v for k, v in m.items() if k != "pairs"},
                **pair,
                "capture_id": directory.name,
                "frame_id": pair["directory"],
            },
            (
                read("native_depth_mm.raw", "<f4", (h, w))
                if v2 and m["backend"] == "libfreenect2"
                else None
            ),
        )
        frame.validate()
        destination = folder / "frame.npz"
        if destination.exists():
            # Repeated import is allowed only when arrays are identical.
            previous = load_frame(destination)
            if (
                hashes(previous) != hashes(frame)
                or previous.metadata.get("pose_id") != m["pose_id"]
            ):
                raise ValueError("Existing frame differs from raw capture")
        else:
            save_frame(destination, frame)
        cv2.imwrite(str(folder / "rgb.png"), bgra[..., :3])
        # PNG cannot preserve fractional/NaN v2 depth. NPZ and .raw are canonical.
        png_depth = (
            np.nan_to_num(frame.depth_mm, nan=0, posinf=0, neginf=0)
            .clip(0, 65535)
            .round()
            .astype(np.uint16)
            if frame.depth_mm.dtype == np.float32
            else frame.depth_mm
        )
        cv2.imwrite(str(folder / "depth_mm.png"), png_depth)
        if not np.array_equal(cv2.imread(str(folder / "depth_mm.png"), -1), png_depth):
            raise ValueError("Depth PNG round trip failed")
        frames.append(destination)
    return frames


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_ply(path, points, colors):
    vertices = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    for i, k in enumerate(("x", "y", "z")):
        vertices[k] = points[:, i]
    for i, k in enumerate(("red", "green", "blue")):
        vertices[k] = colors[:, i]
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment units meters\n"
        f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with Path(path).open("wb") as f:
        f.write(header.encode())
        f.write(vertices.tobytes())
