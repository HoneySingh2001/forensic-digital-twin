"""Module G: write the investigator viewer as ONE offline HTML file.

The page contains the scene package (points, cameras, evidence, photo thumbnails) and the
three.js library itself, so it opens with a double-click, without internet and without any
installation - suitable for a case file or a laptop at the scene.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..utils import LOG, PROJECT_ROOT
from .build import build_package


def write_viewer(scene, variant=None, source=None, with_scan=True) -> Path:
    pkg = build_package(scene, variant, source, with_scan)
    vdir = PROJECT_ROOT / "viewer"
    html = (vdir / "viewer_template.html").read_text(encoding="utf-8")
    three = (vdir / "vendor" / "three.min.js").read_text(encoding="utf-8")
    orbit = (vdir / "vendor" / "OrbitControls.js").read_text(encoding="utf-8")
    payload = json.dumps(pkg, separators=(",", ":")).replace("</", "<\\/")
    title = f"Scene {scene.scene_id} - forensic 3D viewer"
    html = (html.replace("__TITLE__", title).replace("__THREE__", three)
                .replace("__ORBIT__", orbit).replace("__PAYLOAD__", payload))
    out = scene.out("viewer", f"{scene.scene_id}_viewer.html")
    out.write_text(html, encoding="utf-8")
    LOG.info("Viewer written: %s (%.1f MB) - open it in a web browser", out, out.stat().st_size / 1e6)
    return out
