"""Image handling for astrophotography files (FITS, TIFF, PNG)."""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from astro_assistant.vision.metadata import AstroMetadata


@dataclass
class ImageInfo:
    """Metadata about a loaded image."""

    path: Path
    format: str
    width: int
    height: int
    channels: int
    bit_depth: int
    is_linear: bool  # Whether data appears to be linear (unstretched)
    metadata: "AstroMetadata | None" = None  # Astrophotography-specific metadata


class AstroImageHandler:
    """Handler for loading and preprocessing astrophotography images."""

    SUPPORTED_FORMATS = {".fits", ".fit", ".fts", ".xisf", ".tiff", ".tif", ".png", ".jpg", ".jpeg"}

    def __init__(self, temp_dir: Path | None = None):
        """Initialize the image handler.

        Args:
            temp_dir: Directory for temporary files. Uses system temp if None.
        """
        self.temp_dir = temp_dir or Path(tempfile.gettempdir()) / "astro-assistant"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def load(self, path: str | Path) -> tuple[np.ndarray, ImageInfo]:
        """Load an image file and return the data with metadata.

        Args:
            path: Path to the image file.

        Returns:
            Tuple of (image data as numpy array, ImageInfo metadata).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {suffix}")

        if suffix in {".fits", ".fit", ".fts"}:
            return self._load_fits(path)
        elif suffix == ".xisf":
            return self._load_xisf(path)
        else:
            return self._load_standard(path)

    def _load_fits(self, path: Path) -> tuple[np.ndarray, ImageInfo]:
        """Load a FITS file."""
        try:
            from astropy.io import fits
        except ImportError:
            raise ImportError("astropy is required for FITS files: pip install astropy")

        with fits.open(path) as hdul:
            # Find the image data (usually in primary HDU or first extension)
            data = None
            for hdu in hdul:
                if hdu.data is not None and len(hdu.data.shape) >= 2:
                    data = hdu.data
                    break

            if data is None:
                raise ValueError(f"No image data found in FITS file: {path}")

            # Handle different data arrangements
            if len(data.shape) == 2:
                # Grayscale
                channels = 1
            elif len(data.shape) == 3:
                # Color - could be (C, H, W) or (H, W, C)
                if data.shape[0] in (1, 3, 4):
                    # (C, H, W) format - transpose to (H, W, C)
                    data = np.transpose(data, (1, 2, 0))
                channels = data.shape[2] if len(data.shape) == 3 else 1
            else:
                raise ValueError(f"Unexpected data shape: {data.shape}")

            # Determine bit depth from dtype
            bit_depth = data.dtype.itemsize * 8
            if np.issubdtype(data.dtype, np.floating):
                bit_depth = 32  # Treat floats as 32-bit

            # Check if data appears linear (most values near zero)
            is_linear = self._check_if_linear(data)

            height, width = data.shape[:2]

            info = ImageInfo(
                path=path,
                format="FITS",
                width=width,
                height=height,
                channels=channels,
                bit_depth=bit_depth,
                is_linear=is_linear,
            )

            return data.astype(np.float32), info

    def _load_xisf(self, path: Path) -> tuple[np.ndarray, ImageInfo]:
        """Load a PixInsight XISF file."""
        try:
            import xisf
        except ImportError:
            raise ImportError("xisf is required for XISF files: pip install xisf")

        from astro_assistant.vision.metadata import extract_xisf_metadata

        # Read XISF file using class-based API
        xisf_obj = xisf.XISF(str(path))
        data = xisf_obj.read_image(0)  # Returns channels_last format (H, W, C) by default

        if data is None:
            raise ValueError(f"No image data found in XISF file: {path}")

        # Handle different data arrangements (already in H, W, C format from read_image)
        if len(data.shape) == 2:
            # Grayscale
            channels = 1
        elif len(data.shape) == 3:
            channels = data.shape[2]
        else:
            raise ValueError(f"Unexpected data shape: {data.shape}")

        # Determine bit depth from dtype
        bit_depth = data.dtype.itemsize * 8
        if np.issubdtype(data.dtype, np.floating):
            bit_depth = 32

        # Check if data appears linear
        is_linear = self._check_if_linear(data)

        height, width = data.shape[:2]

        # Extract astrophotography metadata
        metadata = extract_xisf_metadata(path)

        info = ImageInfo(
            path=path,
            format="XISF",
            width=width,
            height=height,
            channels=channels,
            bit_depth=bit_depth,
            is_linear=is_linear,
            metadata=metadata,
        )

        return data.astype(np.float32), info

    def _load_standard(self, path: Path) -> tuple[np.ndarray, ImageInfo]:
        """Load a standard image format (TIFF, PNG, JPG)."""
        img = Image.open(path)

        # Get bit depth from mode
        mode_info = {
            "L": (1, 8),
            "RGB": (3, 8),
            "RGBA": (4, 8),
            "I": (1, 32),
            "I;16": (1, 16),
            "F": (1, 32),
        }

        channels, bit_depth = mode_info.get(img.mode, (3, 8))

        # Convert to numpy
        data = np.array(img, dtype=np.float32)

        # Normalize to 0-1 range
        if data.max() > 1.0:
            if bit_depth == 16:
                data = data / 65535.0
            elif bit_depth == 8:
                data = data / 255.0
            else:
                data = data / data.max()

        is_linear = self._check_if_linear(data)

        info = ImageInfo(
            path=path,
            format=path.suffix.upper().lstrip("."),
            width=img.width,
            height=img.height,
            channels=channels,
            bit_depth=bit_depth,
            is_linear=is_linear,
        )

        return data, info

    def _check_if_linear(self, data: np.ndarray, threshold: float = 0.1) -> bool:
        """Check if image data appears to be linear (unstretched).

        Linear astro data typically has most pixels near zero with
        only bright objects having significant values.
        """
        # Sample the data if it's large
        if data.size > 1_000_000:
            flat = data.flatten()
            sample = np.random.choice(flat, 100000, replace=False)
        else:
            sample = data.flatten()

        # Normalize sample
        sample = (sample - sample.min()) / (sample.max() - sample.min() + 1e-10)

        # Linear data typically has median much lower than mean
        median = np.median(sample)
        return median < threshold

    def prepare_for_vision(
        self,
        path: str | Path,
        stretch: Literal["auto", "asinh", "histogram", "none"] = "auto",
        target_size: int = 1024,
    ) -> Path:
        """Prepare an image for vision model analysis.

        Converts to PNG, applies stretching if needed, and resizes for efficiency.

        Args:
            path: Path to the source image.
            stretch: Stretching method for linear data.
            target_size: Maximum dimension for output image.

        Returns:
            Path to the prepared PNG file.
        """
        data, info = self.load(path)

        # Apply stretching if data is linear
        if info.is_linear and stretch != "none":
            if stretch == "auto" or stretch == "asinh":
                data = self._asinh_stretch(data)
            elif stretch == "histogram":
                data = self._histogram_stretch(data)

        # Ensure data is in 0-1 range
        data = np.clip(data, 0, 1)

        # Convert to 8-bit RGB
        if len(data.shape) == 2:
            # Grayscale to RGB
            data = np.stack([data] * 3, axis=-1)
        elif data.shape[2] == 1:
            data = np.concatenate([data] * 3, axis=-1)
        elif data.shape[2] == 4:
            # Drop alpha
            data = data[:, :, :3]

        img = Image.fromarray((data * 255).astype(np.uint8))

        # Resize if needed
        if max(img.size) > target_size:
            ratio = target_size / max(img.size)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        # Save as PNG
        output_path = self.temp_dir / f"{info.path.stem}_prepared.png"
        img.save(output_path, "PNG")

        return output_path

    def _asinh_stretch(self, data: np.ndarray, beta: float = 0.05) -> np.ndarray:
        """Apply asinh stretch to linear data.

        This is a common stretch for astrophotography that preserves
        dynamic range while revealing faint detail.
        """
        # Normalize to 0-1
        data_min = np.min(data)
        data_max = np.max(data)
        if data_max - data_min < 1e-10:
            return data

        normalized = (data - data_min) / (data_max - data_min)

        # Apply asinh stretch
        stretched = np.arcsinh(normalized / beta) / np.arcsinh(1 / beta)

        return stretched

    def _histogram_stretch(
        self, data: np.ndarray, black_point: float = 0.01, white_point: float = 0.99
    ) -> np.ndarray:
        """Apply histogram stretch with configurable clip points."""
        # Compute percentiles
        low = np.percentile(data, black_point * 100)
        high = np.percentile(data, white_point * 100)

        if high - low < 1e-10:
            return data

        # Stretch
        stretched = (data - low) / (high - low)
        return np.clip(stretched, 0, 1)


# Convenience function
def prepare_image(path: str | Path, **kwargs) -> Path:
    """Prepare an image for vision analysis.

    Args:
        path: Path to the image file.
        **kwargs: Additional arguments for AstroImageHandler.prepare_for_vision()

    Returns:
        Path to the prepared PNG file.
    """
    handler = AstroImageHandler()
    return handler.prepare_for_vision(path, **kwargs)
