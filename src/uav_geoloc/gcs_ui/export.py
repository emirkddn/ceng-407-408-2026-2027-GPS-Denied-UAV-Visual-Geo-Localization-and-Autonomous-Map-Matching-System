"""Static bundle exporter for hosting the GCS web viewer on static CDNs / GitHub Pages / Vercel."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from uav_geoloc.datasets.swissimage import render_georeferenced_frame
from uav_geoloc.gcs_ui.engine import GCSSceneEngine
from uav_geoloc.gcs_ui.schema import encode_jpeg_data_url
from uav_geoloc.gcs_ui.server import load_index_html
from uav_geoloc.synthetic import align_north

DEFAULT_HEADING_ERRORS_DEG: tuple[float, ...] = (0.0, 10.0, 30.0)
DEFAULT_SEARCH_RADII_M: tuple[float | None, ...] = (None, 250.0, 100.0)


def _sample_flight_waypoints(
    engine: GCSSceneEngine,
    num_points: int,
    seed: int,
) -> list[tuple[float, float, float]]:
    """Generate a smooth sequential UAV flight trajectory ``(col, row, heading_deg)``."""
    if num_points < 1:
        raise ValueError("num_points must be at least 1")

    min_col, max_col, min_row, max_row = engine._safe_bounds_px()
    if num_points == 1:
        return [((min_col + max_col) / 2.0, (min_row + max_row) / 2.0, 45.0)]

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, num_points)
    # Smooth S-curve crossing from lower-left campus corridor to upper-right terrain.
    span_c = max_col - min_col
    span_r = max_row - min_row
    cols = min_col + span_c * (0.08 + 0.84 * t) + 0.08 * span_c * np.sin(2.0 * math.pi * t)
    rows = max_row - span_r * (0.10 + 0.80 * t) + 0.14 * span_r * np.sin(1.5 * math.pi * t)
    # Subtle deterministic jitter while staying strictly inside safe interior bounds.
    cols = np.clip(cols + rng.uniform(-0.02 * span_c, 0.02 * span_c, num_points), min_col, max_col)
    rows = np.clip(rows + rng.uniform(-0.02 * span_r, 0.02 * span_r, num_points), min_row, max_row)

    a, _b, _c, _d, e, _f = engine.transform
    points: list[tuple[float, float, float]] = []
    for i in range(num_points):
        j = min(i + 1, num_points - 1)
        k = max(i - 1, 0)
        de = (cols[j] - cols[k]) * a
        dn = (rows[j] - rows[k]) * e
        heading = math.degrees(math.atan2(de, dn)) % 360.0
        points.append((float(cols[i]), float(rows[i]), float(heading)))
    return points


def export_static_bundle(
    engine: GCSSceneEngine,
    output_dir: Path,
    *,
    num_points: int = 8,
    descriptors: Sequence[str] | None = None,
    heading_errors_deg: Sequence[float] = DEFAULT_HEADING_ERRORS_DEG,
    search_radii_m: Sequence[float | None] = DEFAULT_SEARCH_RADII_M,
    top_k: int = 3,
    seed: int = 0,
    map_max_side: int = 900,
    thumb_max_side: int = 160,
    display_name: str | None = None,
) -> Path:
    """Export ``index.html`` and deduplicated ``demo_data.json`` to ``output_dir``.

    PyTorch feature extraction runs offline during export so the resulting bundle is
    100% static and deployable directly on GitHub Pages or Vercel.
    """
    desc_list = (
        tuple(descriptors) if descriptors is not None else tuple(engine.map_metadata.descriptors)
    )
    if not desc_list:
        raise ValueError("At least one descriptor must be selected for static export")

    points = _sample_flight_waypoints(engine, num_points=num_points, seed=seed)

    # Deduplicated image pools keep the static JSON compact for fast CDN loads.
    tile_images: dict[str, str] = {}
    query_images: dict[str, dict[str, str]] = {}
    sample_points: list[dict[str, Any]] = []
    scenarios: dict[str, dict[str, Any]] = {}

    # Cache descriptor extraction per (point, heading_error) so PyTorch runs once per query.
    base_extractor = engine.extractor
    feat_cache: dict[str, dict[str, np.ndarray]] = {}
    active_cache_key: list[str] = [""]

    def _cached_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        key = active_cache_key[0]
        if key not in feat_cache:
            feat_cache[key] = base_extractor(images)
        return feat_cache[key]

    engine.extractor = _cached_extractor
    try:
        a, _b, c, _d, e, f = engine.transform
        for pt_idx, (col, row, heading_deg) in enumerate(points):
            sample_points.append(
                {
                    "id": pt_idx,
                    "label": f"WP-{pt_idx + 1}",
                    "col": round(col, 2),
                    "row": round(row, 2),
                    "x": round(a * col + c, 2),
                    "y": round(e * row + f, 2),
                    "heading_deg": round(heading_deg, 1),
                }
            )

            for herr in heading_errors_deg:
                herr_key = str(round(herr))
                q_img_key = f"{pt_idx}:{herr_key}"
                active_cache_key[0] = q_img_key

                for desc in desc_list:
                    for rad in search_radii_m:
                        rad_key = "full" if rad is None else str(round(rad))
                        scen_seed = seed * 10000 + pt_idx * 100 + round(herr)
                        loc = engine.localize_at(
                            map_col=col,
                            map_row=row,
                            heading_deg=heading_deg,
                            heading_error_deg=float(herr),
                            descriptor=desc,
                            search_radius_m=rad,
                            top_k=top_k,
                            confidence_threshold=0.0,
                            seed=scen_seed,
                        )

                        if q_img_key not in query_images:
                            raw_q = render_georeferenced_frame(
                                engine.map_image,
                                engine.transform,
                                a * col + c,
                                e * row + f,
                                heading_deg,
                                engine.footprint_m,
                                size=224,
                            )
                            tel_h = (
                                heading_deg if loc.heading_deg is None else float(loc.heading_deg)
                            )
                            aligned_q = align_north(raw_q, tel_h)
                            query_images[q_img_key] = {
                                "query": encode_jpeg_data_url(raw_q, max_side=thumb_max_side),
                                "north_aligned": encode_jpeg_data_url(
                                    aligned_q, max_side=thumb_max_side
                                ),
                            }

                        compact_tiles: list[dict[str, Any]] = []
                        for tile in loc.top_k_tiles:
                            t_key = str(tile.tile_index)
                            if t_key not in tile_images:
                                raw_t = engine.tiles[tile.tile_index]
                                crop = engine.map_image[
                                    raw_t.row : raw_t.row + raw_t.size,
                                    raw_t.col : raw_t.col + raw_t.size,
                                ]
                                tile_images[t_key] = encode_jpeg_data_url(
                                    crop, max_side=thumb_max_side
                                )
                            t_dict = tile.to_dict()
                            t_dict.pop("image_data_url", None)
                            compact_tiles.append(t_dict)

                        loc_dict = loc.to_dict()
                        loc_dict["query_key"] = q_img_key
                        loc_dict.pop("query", None)
                        loc_dict.pop("north_aligned", None)
                        loc_dict["top_k_tiles"] = compact_tiles

                        scen_key = f"{pt_idx}|{desc}|{herr_key}|{rad_key}"
                        scenarios[scen_key] = loc_dict
    finally:
        engine.extractor = base_extractor

    map_dict = engine.map_metadata.to_dict()
    if display_name:
        map_dict["name"] = display_name
    map_dict["image_data_url"] = encode_jpeg_data_url(engine.map_image, max_side=map_max_side)
    map_dict["descriptors"] = list(desc_list)

    bundle = {
        "mode": "static",
        "map": map_dict,
        "artifacts": engine.list_artifacts(),
        "options": {
            "descriptors": list(desc_list),
            "heading_errors_deg": [round(h) for h in heading_errors_deg],
            "search_radii_m": [None if r is None else round(r) for r in search_radii_m],
        },
        "sample_points": sample_points,
        "query_images": query_images,
        "tile_images": tile_images,
        "scenarios": scenarios,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_bytes(load_index_html())
    data_path = output_dir / "demo_data.json"
    data_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return output_dir
