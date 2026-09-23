from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


# The legacy policy is kept so old, PNG-backed trajectories remain replayable.
IMAGE_RETENTION_POLICY = "cumulative-tool-images-v1"
JPEG_IMAGE_RETENTION_POLICY = "cumulative-tool-images-v2-jpeg-adaptive-r010"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelImageArtifact:
    """A derived image sent to the model, with immutable source provenance."""

    path: Path
    sha256: str
    source_path: Path
    source_sha256: str
    source_bytes: int
    encoded_bytes: int
    quality: int
    target_ratio: float

    @property
    def target_met(self) -> bool:
        return self.encoded_bytes <= self.source_bytes * self.target_ratio

    def as_metadata(self) -> dict[str, object]:
        return {
            "policy": JPEG_IMAGE_RETENTION_POLICY,
            "format": "jpeg",
            "quality": self.quality,
            "chroma_subsampling": "4:2:0",
            "target_ratio": self.target_ratio,
            "target_met": self.target_met,
            "source_artifact_uri": str(self.source_path),
            "source_sha256": self.source_sha256,
            "source_bytes": self.source_bytes,
            "encoded_bytes": self.encoded_bytes,
            "encoded_ratio": self.encoded_bytes / self.source_bytes,
        }


class JpegModelImageStore:
    """Content-addressed, non-destructive JPEG presentation cache.

    Tool artifacts remain untouched lossless PNGs. This store writes only a
    derived model-input artifact under its own root, so audit/replay can always
    recover the original observation independently of transport compression.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        quality: int = 80,
        minimum_quality: int = 55,
        target_ratio: float = 0.10,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.quality = int(quality)
        self.minimum_quality = int(minimum_quality)
        self.target_ratio = float(target_ratio)
        if not 1 <= self.minimum_quality <= self.quality <= 95:
            raise ValueError(
                "JPEG qualities must satisfy 1 <= minimum <= quality <= 95"
            )
        if not 0 < self.target_ratio <= 1:
            raise ValueError("target_ratio must be in (0, 1]")
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def image_retention_policy(self) -> str:
        return JPEG_IMAGE_RETENTION_POLICY

    def prepare(
        self, source: str | Path, *, expected_sha256: str
    ) -> ModelImageArtifact:
        source_path = Path(source).expanduser().resolve()
        source_sha256 = _sha256_file(source_path)
        if source_sha256 != expected_sha256:
            raise ValueError("source image SHA256 disagrees with tool observation")
        cached = sorted(self.root.glob(f"{source_sha256}.q*.jpg"))
        if cached:
            destination = cached[0]
            quality = int(destination.stem.rsplit(".q", maxsplit=1)[1])
        else:
            destination, quality = self._encode(source_path, source_sha256)
        encoded_sha256 = _sha256_file(destination)
        return ModelImageArtifact(
            path=destination,
            sha256=encoded_sha256,
            source_path=source_path,
            source_sha256=source_sha256,
            source_bytes=source_path.stat().st_size,
            encoded_bytes=destination.stat().st_size,
            quality=quality,
            target_ratio=self.target_ratio,
        )

    def _encode(self, source: Path, source_sha256: str) -> tuple[Path, int]:
        temporary = self.root / f".{source_sha256}.{uuid.uuid4().hex}.tmp"
        source_bytes = source.stat().st_size
        selected_quality: int | None = None
        try:
            with Image.open(source) as image:
                rgb = image.convert("RGB")
                low, high = self.minimum_quality, self.quality
                while low <= high:
                    candidate = (low + high) // 2
                    self._save(rgb, temporary, candidate)
                    if temporary.stat().st_size <= source_bytes * self.target_ratio:
                        selected_quality = candidate
                        low = candidate + 1
                    else:
                        high = candidate - 1
                if selected_quality is None:
                    selected_quality = self.minimum_quality
                self._save(rgb, temporary, selected_quality)
            destination = self.root / f"{source_sha256}.q{selected_quality}.jpg"
            # Concurrent workers deterministically select the same quality.
            os.replace(temporary, destination)
            return destination, selected_quality
        finally:
            if temporary.exists():
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _save(image: Image.Image, path: Path, quality: int) -> None:
        image.save(
            path,
            format="JPEG",
            quality=quality,
            optimize=True,
            progressive=True,
            subsampling=2,
        )
