"""Shared helpers used by every module: config, paths, logging, hashing, JSON."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

LOG = logging.getLogger("fdt")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def setup_logging(log_file: Path | None = None, level=logging.INFO) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=handlers, force=True)


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass
class Scene:
    """Everything a module needs to know about one scene."""
    scene_id: str
    cfg: dict            # default.yaml
    scene_cfg: dict      # this scene's entry in scenes.yaml
    data_dir: Path       # data/<scene_id>
    out_dir: Path        # outputs/<scene_id>

    def data(self, rel: str | None) -> Path | None:
        """Path inside data/<scene_id>/, or None if not configured."""
        return None if not rel else self.data_dir / rel

    def out(self, *parts: str) -> Path:
        """Path inside outputs/<scene_id>/ (parent folders are created)."""
        p = self.out_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def load_scene(scene_id: str, root: Path = PROJECT_ROOT) -> Scene:
    cfg = load_yaml(root / "config" / "default.yaml")
    scenes = load_yaml(root / "config" / "scenes.yaml")
    if scene_id not in scenes:
        raise KeyError(f"Scene '{scene_id}' is not listed in config/scenes.yaml")
    data_dir = root / cfg["paths"]["data_root"] / scene_id
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data folder not found: {data_dir}")
    out_dir = root / cfg["paths"]["output_root"] / scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return Scene(scene_id, cfg, scenes[scene_id] or {}, data_dir, out_dir)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Fingerprint of a file. Any change to the file changes the hash (chain of custody)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, tuple)):
            return list(o)
        if isinstance(o, Path):
            return o.as_posix()
        return super().default(o)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, cls=_Encoder)


def load_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
