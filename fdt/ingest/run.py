"""Module A entry point: ingest one scene and write outputs/<scene>/ingest/scene.json."""
from __future__ import annotations

from datetime import datetime, timezone

from ..utils import LOG, save_json
from .inventory import ingest_inventory
from .photos import ingest_photos
from .scan import ScanError, ingest_scan


def ingest_scene(scene, with_scan: bool = True) -> dict:
    photos = ingest_photos(scene)
    inventory = ingest_inventory(scene)
    scan, scan_error = None, None
    if with_scan:
        try:
            scan = ingest_scan(scene)
        except ScanError as exc:
            scan_error = str(exc)
            LOG.warning("Scan not ingested: %s", exc)

    pano_dir = scene.data(scene.scene_cfg.get("panoramas"))
    panoramas = sorted(p.name for p in pano_dir.iterdir()) if pano_dir and pano_dir.is_dir() else []

    warnings = photos["warnings"] + inventory["warnings"] + ([f"Scan: {scan_error}"] if scan_error else [])
    record = dict(
        scene_id=scene.scene_id,
        description=scene.scene_cfg.get("description"),
        split=scene.scene_cfg.get("split"),
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        photos=photos["photos"],
        cameras=photos["cameras"],
        inventory=inventory["items"],
        scan=scan,
        panoramas=panoramas,
        warnings=warnings,
    )
    out = scene.out("ingest", "scene.json")
    save_json(record, out)
    for w in warnings:
        LOG.warning(w)
    LOG.info("Ingest finished: %s", out)
    return record
