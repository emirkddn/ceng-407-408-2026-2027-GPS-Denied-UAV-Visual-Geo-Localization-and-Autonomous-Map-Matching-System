"""JSON serialization schema and pure-Python PNG encoding for the GCS web viewer."""

from __future__ import annotations

import base64
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

LocalizationStatus = Literal["ok", "no reliable position found"]


def encode_png_bytes(image: np.ndarray) -> bytes:
    """Encode an ``HxWx3`` uint8 RGB NumPy array as PNG bytes without Pillow/OpenCV."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    height, width = arr.shape[:2]

    def _chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    raw_rows = b"".join(b"\x00" + row.tobytes() for row in arr)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


def _resize_max_side(image: np.ndarray, max_side: int | None) -> np.ndarray:
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if max_side is not None and max(arr.shape[:2]) > max_side:
        h, w = arr.shape[:2]
        scale = max_side / max(h, w)
        new_h = max(1, round(h * scale))
        new_w = max(1, round(w * scale))
        row_idx = np.linspace(0, h - 1, new_h).astype(int)
        col_idx = np.linspace(0, w - 1, new_w).astype(int)
        arr = arr[np.ix_(row_idx, col_idx)]
    return arr


def encode_png_data_url(image: np.ndarray, *, max_side: int | None = None) -> str:
    """Encode an ``HxWx3`` uint8 image as a ``data:image/png;base64,...`` URI."""
    arr = _resize_max_side(image, max_side)
    b64 = base64.b64encode(encode_png_bytes(arr)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def encode_jpeg_data_url(
    image: np.ndarray,
    *,
    max_side: int | None = None,
    quality: int = 84,
) -> str:
    """Encode an ``HxWx3`` uint8 RGB image as a compact JPEG data URI via rasterio/GDAL."""
    import warnings

    arr = _resize_max_side(image, max_side)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    try:
        from rasterio.errors import NotGeoreferencedWarning
        from rasterio.io import MemoryFile

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with MemoryFile() as mem:
                with mem.open(
                    driver="JPEG",
                    height=arr.shape[0],
                    width=arr.shape[1],
                    count=3,
                    dtype="uint8",
                    quality=quality,
                ) as dst:
                    dst.write(np.moveaxis(arr, -1, 0))
                raw = mem.read()
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return encode_png_data_url(arr)


@dataclass(frozen=True)
class TileCandidatePayload:
    """Single retrieved/re-ranked candidate tile shown in the GCS side panel."""

    tile_index: int
    rank: int
    col: int
    row: int
    size: int
    x: float
    y: float
    similarity: float
    inlier_count: int | None = None
    image_data_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_index": self.tile_index,
            "rank": self.rank,
            "col": self.col,
            "row": self.row,
            "size": self.size,
            "x": self.x,
            "y": self.y,
            "similarity": self.similarity,
            "inlier_count": self.inlier_count,
            "image_data_url": self.image_data_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TileCandidatePayload:
        return cls(
            tile_index=int(data["tile_index"]),
            rank=int(data["rank"]),
            col=int(data["col"]),
            row=int(data["row"]),
            size=int(data["size"]),
            x=float(data["x"]),
            y=float(data["y"]),
            similarity=float(data["similarity"]),
            inlier_count=(
                int(data["inlier_count"]) if data.get("inlier_count") is not None else None
            ),
            image_data_url=str(data.get("image_data_url", "")),
        )


@dataclass(frozen=True)
class LocalizationPayload:
    """Extensible GCS localization payload covering Stages 1-5 outputs."""

    query: str
    north_aligned: str
    top_k_tiles: tuple[TileCandidatePayload, ...]
    predicted_xy: tuple[float, float] | None
    ground_truth_xy: tuple[float, float] | None = None
    prior_xy: tuple[float, float] | None = None
    search_radius_m: float | None = None
    heading_deg: float | None = None
    ground_truth_heading_deg: float | None = None
    altitude_m: float | None = None
    confidence: float | None = None
    error_radius_m: float | None = None
    horizontal_error_m: float | None = None
    elapsed_ms: float = 0.0
    descriptor: str = "gem"
    status: LocalizationStatus = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "north_aligned": self.north_aligned,
            "top_k_tiles": [t.to_dict() for t in self.top_k_tiles],
            "predicted_xy": list(self.predicted_xy) if self.predicted_xy is not None else None,
            "ground_truth_xy": (
                list(self.ground_truth_xy) if self.ground_truth_xy is not None else None
            ),
            "prior_xy": list(self.prior_xy) if self.prior_xy is not None else None,
            "search_radius_m": self.search_radius_m,
            "heading_deg": self.heading_deg,
            "ground_truth_heading_deg": self.ground_truth_heading_deg,
            "altitude_m": self.altitude_m,
            "confidence": self.confidence,
            "error_radius_m": self.error_radius_m,
            "horizontal_error_m": self.horizontal_error_m,
            "elapsed_ms": self.elapsed_ms,
            "descriptor": self.descriptor,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LocalizationPayload:
        status_raw = str(data.get("status", "ok"))
        if status_raw not in ("ok", "no reliable position found"):
            raise ValueError(f"Unsupported localization status: {status_raw!r}")
        status: LocalizationStatus = "ok" if status_raw == "ok" else "no reliable position found"

        def _xy(key: str) -> tuple[float, float] | None:
            raw = data.get(key)
            if raw is None:
                return None
            return (float(raw[0]), float(raw[1]))

        def _opt_float(key: str) -> float | None:
            raw = data.get(key)
            return float(raw) if raw is not None else None

        return cls(
            query=str(data["query"]),
            north_aligned=str(data["north_aligned"]),
            top_k_tiles=tuple(
                TileCandidatePayload.from_dict(item) for item in data.get("top_k_tiles", [])
            ),
            predicted_xy=_xy("predicted_xy"),
            ground_truth_xy=_xy("ground_truth_xy"),
            prior_xy=_xy("prior_xy"),
            search_radius_m=_opt_float("search_radius_m"),
            heading_deg=_opt_float("heading_deg"),
            ground_truth_heading_deg=_opt_float("ground_truth_heading_deg"),
            altitude_m=_opt_float("altitude_m"),
            confidence=_opt_float("confidence"),
            error_radius_m=_opt_float("error_radius_m"),
            horizontal_error_m=_opt_float("horizontal_error_m"),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            descriptor=str(data.get("descriptor", "gem")),
            status=status,
        )


@dataclass(frozen=True)
class MapMetadataPayload:
    """Reference map metadata and display image for the web GCS canvas."""

    name: str
    width: int
    height: int
    transform: tuple[float, float, float, float, float, float]
    epsg: int | None
    footprint_m: float
    altitude_m: float
    fov_deg: float
    num_tiles: int
    descriptors: tuple[str, ...]
    model_name: str
    image_data_url: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "transform": list(self.transform),
            "epsg": self.epsg,
            "footprint_m": self.footprint_m,
            "altitude_m": self.altitude_m,
            "fov_deg": self.fov_deg,
            "num_tiles": self.num_tiles,
            "descriptors": list(self.descriptors),
            "model_name": self.model_name,
            "image_data_url": self.image_data_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapMetadataPayload:
        t = data["transform"]
        if len(t) != 6:
            raise ValueError("transform must have 6 affine elements")
        return cls(
            name=str(data["name"]),
            width=int(data["width"]),
            height=int(data["height"]),
            transform=(
                float(t[0]),
                float(t[1]),
                float(t[2]),
                float(t[3]),
                float(t[4]),
                float(t[5]),
            ),
            epsg=int(data["epsg"]) if data.get("epsg") is not None else None,
            footprint_m=float(data["footprint_m"]),
            altitude_m=float(data["altitude_m"]),
            fov_deg=float(data["fov_deg"]),
            num_tiles=int(data["num_tiles"]),
            descriptors=tuple(str(d) for d in data.get("descriptors", [])),
            model_name=str(data.get("model_name", "dinov2_vits14")),
            image_data_url=str(data.get("image_data_url", "")),
        )


@dataclass(frozen=True)
class GCSArtifactPayload:
    """Serialized snapshot of a map scene and its localization results."""

    map_metadata: MapMetadataPayload
    localizations: tuple[LocalizationPayload, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_metadata": self.map_metadata.to_dict(),
            "localizations": [loc.to_dict() for loc in self.localizations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GCSArtifactPayload:
        return cls(
            map_metadata=MapMetadataPayload.from_dict(data["map_metadata"]),
            localizations=tuple(
                LocalizationPayload.from_dict(item) for item in data.get("localizations", [])
            ),
        )


def save_gcs_payload(payload: GCSArtifactPayload, path: Path) -> Path:
    """Write a ``GCSArtifactPayload`` to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload.to_dict(), indent=2), encoding="utf-8")
    return path


def load_gcs_payload(path: Path) -> GCSArtifactPayload:
    """Read a ``GCSArtifactPayload`` from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return GCSArtifactPayload.from_dict(raw)
