"""Export a compact static GCS web bundle (`web/`) ready for GitHub Pages or Vercel."""

from __future__ import annotations

import argparse
from pathlib import Path

from uav_geoloc.config import resolve_paths
from uav_geoloc.gcs_ui import GCSSceneEngine, export_static_bundle, make_offline_stub_extractor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("web"),
        help="Destination directory for static index.html and demo_data.json (default: web)",
    )
    parser.add_argument(
        "--map",
        type=Path,
        default=None,
        help="GeoTIFF map path (default: <data_dir>/ornek_harita.tif if present)",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Precomputed tile features .npz (default: <data_dir>/karolar.npz if present)",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Human-readable map title shown in the GCS viewer header",
    )
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic map generation")
    parser.add_argument("--map-size", type=int, default=1200, help="Synthetic map size in pixels")
    parser.add_argument("--num-points", type=int, default=8, help="Number of flight waypoints")
    parser.add_argument("--fov", type=float, default=70.0, help="Horizontal camera FOV in degrees")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Use offline stub descriptor extractor instead of loading PyTorch DINOv2 weights",
    )
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    args = parser.parse_args()

    paths = resolve_paths(env_file=args.env_file)
    default_map = paths.data_dir / "ornek_harita.tif"
    default_features = paths.data_dir / "karolar.npz"

    map_path = (
        args.map if args.map is not None else (default_map if default_map.is_file() else None)
    )
    features_path = (
        args.features
        if args.features is not None
        else (default_features if default_features.is_file() else None)
    )
    extractor = make_offline_stub_extractor() if args.stub else None

    if not args.synthetic and map_path is not None and features_path is not None:
        print(f"Loading GeoTIFF map {map_path} + features {features_path} ...")
        engine = GCSSceneEngine.from_geotiff_and_npz(
            map_path,
            features_path,
            fov_deg=args.fov,
            extractor=extractor,
            artifacts_dir=paths.artifacts_dir,
        )
    else:
        print(f"Building synthetic map ({args.map_size}x{args.map_size} px, seed={args.seed}) ...")
        engine = GCSSceneEngine.from_synthetic(
            map_size=args.map_size,
            fov_deg=args.fov,
            seed=args.seed,
            extractor=extractor,
            artifacts_dir=paths.artifacts_dir,
        )

    out_dir = export_static_bundle(
        engine,
        args.output,
        num_points=args.num_points,
        seed=args.seed,
        display_name=args.label,
    )
    data_size_kb = (out_dir / "demo_data.json").stat().st_size / 1024.0
    print(
        f"Exported static GCS bundle to {out_dir}/ "
        f"(demo_data.json: {data_size_kb:.1f} KB, model={engine.model_name})"
    )


if __name__ == "__main__":
    main()
