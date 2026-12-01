"""Export a portable, offline WebGL viewer without optional Python GUI packages."""
from pathlib import Path
import base64
import html
import json
import webbrowser
import numpy as np
from .storage import CAMERA_FRAMES

def create_viewer(cloud_path, output=None, open_browser=True):
    cloud_path = Path(cloud_path).resolve()
    with np.load(cloud_path, allow_pickle=False) as bundle:
        points = np.asarray(bundle["points"])
        colors = np.asarray(bundle["colors"])
        metadata = json.loads(str(bundle["metadata"])) if "metadata" in bundle else {}
        generated = int(np.count_nonzero(bundle["is_generated"])) if "is_generated" in bundle else 0
        temporal = int(np.count_nonzero(bundle["is_temporal"])) if "is_temporal" in bundle else 0
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError('Viewer expects nonempty Nx3 points')
    if not np.isfinite(points).all() or colors.shape != points.shape or colors.dtype != np.uint8:
        raise ValueError('Viewer expects finite XYZ and matching uint8 RGB colors')
    output = Path(output).resolve() if output else cloud_path.with_suffix('.viewer.html')
    if output == cloud_path or output.suffix.lower() != '.html':
        raise ValueError('Viewer output must be a separate .html file')
    output.parent.mkdir(parents=True, exist_ok=True)
    def encode(array):
        return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    label = f"{cloud_path.name} · {len(points):,} points · {metadata.get('frame', 'unspecified frame')} · {metadata.get('units', 'unspecified units')}"
    if metadata.get('frame_kind') == 'shared':
        label += f" · {metadata.get('shared_frame_handedness', 'right')}-handed"
    if metadata.get("raw_schema_version") == 1:
        label += (
            f" · {temporal:,} temporal estimates · {generated:,} interpolated"
            if temporal
            else (f" · {generated:,} interpolated" if generated else " · measured points")
        )
    replacements = {'__POINTS__': encode(points.astype('<f4')), '__COLORS__': encode(colors),
                    '__LABEL__': html.escape(label),
                    '__UP_AXIS__': 'y' if metadata.get('frame') in CAMERA_FRAMES else 'z'}
    for token, value in replacements.items():
        template = template.replace(token, value)
    output.write_text(template, encoding='utf-8')
    if open_browser:
        webbrowser.open(output.as_uri())
    return output
