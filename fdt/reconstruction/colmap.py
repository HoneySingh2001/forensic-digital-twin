"""Thin wrapper around the COLMAP command-line program.

COLMAP renamed some options between versions (e.g. 'SiftExtraction.use_gpu' became
'FeatureExtraction.use_gpu' in newer releases). Instead of hard-coding one version,
we read each command's help text once and pick the option name that exists.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from ..utils import LOG


class ColmapError(RuntimeError):
    pass


class Colmap:
    def __init__(self, binary: str, log_file: Path):
        self.bin = self._find(binary)
        self.log_file = log_file
        self.version, self.has_cuda = self._version()
        LOG.info("COLMAP: %s (%s)", self.version, "CUDA" if self.has_cuda else "no CUDA")

    @staticmethod
    def _find(binary: str) -> str:
        p = Path(binary)
        if p.is_file():
            return str(p)
        found = shutil.which(binary)
        if found:
            return found
        raise ColmapError(
            f"COLMAP not found at '{binary}'. Set reconstruction.colmap_bin in config/default.yaml "
            "to the full path, e.g. C:/Tools/COLMAP/COLMAP.bat")

    def _version(self) -> tuple[str, bool]:
        out = self._capture(["help"])
        first = next((l.strip() for l in out.splitlines() if "COLMAP" in l), "COLMAP (unknown version)")
        has_cuda = bool(re.search(r"with CUDA", out)) and not re.search(r"without CUDA", out)
        return first, has_cuda

    def _capture(self, args: list[str]) -> str:
        try:
            r = subprocess.run([self.bin, *args], capture_output=True, text=True, timeout=120,
                               encoding="utf-8", errors="replace",
                               env={**os.environ, "QT_QPA_PLATFORM": os.environ.get("QT_QPA_PLATFORM", "offscreen")}
                               if os.name != "nt" else None)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ColmapError(f"Could not start COLMAP ({self.bin}): {exc}") from exc
        return (r.stdout or "") + (r.stderr or "")

    @lru_cache(maxsize=None)
    def _help(self, command: str) -> str:
        return self._capture([command, "-h"])

    def option(self, command: str, *candidates: str) -> str | None:
        """First option name from candidates that this COLMAP version accepts."""
        text = self._help(command)
        for c in candidates:
            if f"--{c} " in text or f"--{c}\n" in text:
                return c
        return None

    def run(self, command: str, args: dict, step: str | None = None) -> None:
        cmd = [self.bin, command]
        for k, v in args.items():
            if k is None or v is None:
                continue
            cmd += [f"--{k}", str(v)]
        LOG.info("COLMAP %s ...", step or command)
        with open(self.log_file, "a", encoding="utf-8") as lf:
            lf.write("\n$ " + " ".join(cmd) + "\n")
            lf.flush()
            env = None if os.name == "nt" else {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
            p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        if p.returncode != 0:
            raise ColmapError(f"COLMAP '{command}' failed (exit code {p.returncode}). "
                              f"See the end of {self.log_file}")
