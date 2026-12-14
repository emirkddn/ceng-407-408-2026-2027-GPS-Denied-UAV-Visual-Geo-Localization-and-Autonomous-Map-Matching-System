"""Offline unit tests for the static GCS web bundle exporter and Vercel config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    export_static_bundle,
    make_offline_stub_extractor,
)


def test_export_static_bundle_creates_deduplicated_files(tmp_path: Path) -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
    )
    out_dir = export_static_bundle(
        engine,
        tmp_path / "web",
        num_points=4,
        descriptors=("cls", "gem"),
        heading_errors_deg=(0.0, 10.0),
        search_radii_m=(None, 100.0),
        top_k=3,
        seed=5,
    )

    index_file = out_dir / "index.html"
    data_file = out_dir / "demo_data.json"
    assert index_file.is_file()
    assert data_file.is_file()
    assert "demo_data.json" in index_file.read_text(encoding="utf-8")

    bundle = json.loads(data_file.read_text(encoding="utf-8"))
    assert bundle["mode"] == "static"
    assert bundle["map"]["num_tiles"] == len(engine.tiles)
    assert bundle["map"]["image_data_url"].startswith(
        ("data:image/jpeg;base64,", "data:image/png;base64,")
    )
    assert len(bundle["sample_points"]) == 4
    # 4 points * 2 descriptors * 2 heading errors * 2 radii = 32 scenarios
    assert len(bundle["scenarios"]) == 32
    assert len(bundle["query_images"]) == 4 * 2
    assert len(bundle["tile_images"]) >= 1

    sample = bundle["scenarios"]["0|gem|0|full"]
    assert "query" not in sample
    assert "north_aligned" not in sample
    assert sample["query_key"] in bundle["query_images"]
    assert len(sample["top_k_tiles"]) == 3
    for tile in sample["top_k_tiles"]:
        assert "image_data_url" not in tile
        assert str(tile["tile_index"]) in bundle["tile_images"]


def test_export_static_bundle_validation(tmp_path: Path) -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
    )
    with pytest.raises(ValueError, match="num_points"):
        export_static_bundle(engine, tmp_path / "web", num_points=0)
    with pytest.raises(ValueError, match="descriptor"):
        export_static_bundle(engine, tmp_path / "web", descriptors=())


def test_vercel_json_points_to_static_web_output() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    vercel_cfg = json.loads((repo_root / "vercel.json").read_text(encoding="utf-8"))
    assert vercel_cfg["outputDirectory"] == "web"
    assert vercel_cfg["framework"] is None
    assert (repo_root / "web" / "index.html").is_file()
    assert (repo_root / "web" / "demo_data.json").is_file()
