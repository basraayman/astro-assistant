"""Sidecar file support for custom context in astrophotography images."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class FilterInfo:
    """Information about imaging filters used."""

    name: str
    type: str | None = None  # L, R, G, B, Ha, OIII, SII, etc.
    bandwidth_nm: float | None = None
    brand: str | None = None


@dataclass
class OpticsInfo:
    """Information about optical equipment."""

    telescope: str | None = None
    focal_length_mm: float | None = None
    aperture_mm: float | None = None
    focal_ratio: float | None = None
    reducer_flattener: str | None = None
    filter_wheel: str | None = None
    focuser: str | None = None


@dataclass
class MountInfo:
    """Information about the mount."""

    name: str | None = None
    type: str | None = None  # EQ, Alt-Az, Fork
    guiding: str | None = None  # PHD2, etc.
    guide_camera: str | None = None


@dataclass
class SidecarContext:
    """Custom context from sidecar YAML file."""

    # Equipment
    filters: list[FilterInfo] = field(default_factory=list)
    optics: OpticsInfo | None = None
    mount: MountInfo | None = None
    camera_settings: dict[str, Any] = field(default_factory=dict)

    # Session info
    session_date: str | None = None
    session_notes: str | None = None
    sky_conditions: str | None = None  # Seeing, transparency, moon phase
    bortle_class: int | None = None

    # Processing info
    processing_goals: list[str] = field(default_factory=list)
    known_issues: list[str] = field(default_factory=list)
    calibration_notes: str | None = None

    # Target info (supplements XISF metadata)
    target_type: str | None = None  # Emission nebula, galaxy, etc.
    target_notes: str | None = None

    # Raw data for reference
    raw_data: dict = field(default_factory=dict)

    def to_context_string(self) -> str:
        """Format sidecar context as string for vision model prompt."""
        lines = []

        # Session info
        if self.session_date:
            lines.append(f"Session date: {self.session_date}")
        if self.sky_conditions:
            lines.append(f"Sky conditions: {self.sky_conditions}")
        if self.bortle_class:
            lines.append(f"Bortle class: {self.bortle_class}")

        # Optics
        if self.optics:
            optics_parts = []
            if self.optics.telescope:
                optics_parts.append(self.optics.telescope)
            if self.optics.focal_length_mm:
                optics_parts.append(f"{self.optics.focal_length_mm:.0f}mm")
            if self.optics.focal_ratio:
                optics_parts.append(f"f/{self.optics.focal_ratio:.1f}")
            if self.optics.reducer_flattener:
                optics_parts.append(f"with {self.optics.reducer_flattener}")
            if optics_parts:
                lines.append(f"Optics: {' '.join(optics_parts)}")

        # Filters
        if self.filters:
            filter_names = [f.name for f in self.filters]
            lines.append(f"Filters used: {', '.join(filter_names)}")

        # Mount
        if self.mount and self.mount.name:
            mount_str = self.mount.name
            if self.mount.guiding:
                mount_str += f" (guided with {self.mount.guiding})"
            lines.append(f"Mount: {mount_str}")

        # Target notes
        if self.target_type:
            lines.append(f"Target type: {self.target_type}")
        if self.target_notes:
            lines.append(f"Target notes: {self.target_notes}")

        # Session notes
        if self.session_notes:
            lines.append(f"Session notes: {self.session_notes}")

        # Processing context
        if self.processing_goals:
            lines.append("Processing goals:")
            for goal in self.processing_goals:
                lines.append(f"  - {goal}")

        if self.known_issues:
            lines.append("Known issues:")
            for issue in self.known_issues:
                lines.append(f"  - {issue}")

        if self.calibration_notes:
            lines.append(f"Calibration: {self.calibration_notes}")

        return "\n".join(lines) if lines else ""


def load_sidecar(image_path: Path) -> SidecarContext | None:
    """Load sidecar YAML file for an image if it exists.

    Looks for sidecar files in order:
    1. image.xisf.yaml (or .fits.yaml, etc.)
    2. image.yaml (without original extension)
    3. sidecar.yaml (in same directory, applies to all images)

    Args:
        image_path: Path to the image file.

    Returns:
        SidecarContext if sidecar file found, None otherwise.
    """
    image_path = Path(image_path)

    # Potential sidecar paths in priority order
    candidates = [
        image_path.with_suffix(image_path.suffix + ".yaml"),  # image.xisf.yaml
        image_path.with_suffix(".yaml"),  # image.yaml
        image_path.parent / "sidecar.yaml",  # directory-wide sidecar
    ]

    for sidecar_path in candidates:
        if sidecar_path.exists():
            return parse_sidecar(sidecar_path)

    return None


def parse_sidecar(path: Path) -> SidecarContext:
    """Parse a sidecar YAML file.

    Args:
        path: Path to the sidecar YAML file.

    Returns:
        SidecarContext with parsed data.
    """
    with open(path) as f:
        data = yaml.safe_load(f) or {}

    context = SidecarContext()
    context.raw_data = data

    # Parse filters
    if "filters" in data:
        for f in data["filters"]:
            if isinstance(f, str):
                context.filters.append(FilterInfo(name=f))
            elif isinstance(f, dict):
                context.filters.append(
                    FilterInfo(
                        name=f.get("name", "Unknown"),
                        type=f.get("type"),
                        bandwidth_nm=f.get("bandwidth_nm"),
                        brand=f.get("brand"),
                    )
                )

    # Parse optics
    if "optics" in data:
        o = data["optics"]
        context.optics = OpticsInfo(
            telescope=o.get("telescope"),
            focal_length_mm=o.get("focal_length_mm"),
            aperture_mm=o.get("aperture_mm"),
            focal_ratio=o.get("focal_ratio"),
            reducer_flattener=o.get("reducer_flattener"),
            filter_wheel=o.get("filter_wheel"),
            focuser=o.get("focuser"),
        )

    # Parse mount
    if "mount" in data:
        m = data["mount"]
        context.mount = MountInfo(
            name=m.get("name"),
            type=m.get("type"),
            guiding=m.get("guiding"),
            guide_camera=m.get("guide_camera"),
        )

    # Simple fields
    context.camera_settings = data.get("camera_settings", {})
    context.session_date = data.get("session_date")
    context.session_notes = data.get("session_notes")
    context.sky_conditions = data.get("sky_conditions")
    context.bortle_class = data.get("bortle_class")
    context.processing_goals = data.get("processing_goals", [])
    context.known_issues = data.get("known_issues", [])
    context.calibration_notes = data.get("calibration_notes")
    context.target_type = data.get("target_type")
    context.target_notes = data.get("target_notes")

    return context


def create_example_sidecar(output_path: Path) -> None:
    """Create an example sidecar YAML file.

    Args:
        output_path: Where to write the example file.
    """
    example = """# Astro-Assistant Sidecar File
# Place next to your image as: image.xisf.yaml

# Session information
session_date: "2024-01-15"
sky_conditions: "Seeing 3/5, Transparency 4/5, Moon 15%"
bortle_class: 4

# Target details (supplements XISF metadata)
target_type: "Emission Nebula"
target_notes: "Focus on Ha regions, strong OIII in central area"

# Equipment details
optics:
  telescope: "Celestron EdgeHD 8"
  focal_length_mm: 2032
  aperture_mm: 203
  focal_ratio: 10
  reducer_flattener: "0.7x reducer"
  filter_wheel: "ZWO EFW 8-position"
  focuser: "Moonlite CSL"

mount:
  name: "Sky-Watcher EQ6-R Pro"
  type: "EQ"
  guiding: "PHD2"
  guide_camera: "ZWO ASI120MM Mini"

# Filters used in this image
filters:
  - name: "L"
    type: "Luminance"
    brand: "Astronomik"
  - name: "Ha"
    type: "Narrowband"
    bandwidth_nm: 6
    brand: "Chroma"
  - name: "OIII"
    type: "Narrowband"
    bandwidth_nm: 3
    brand: "Chroma"

# Camera settings (supplements XISF metadata)
camera_settings:
  gain: 100
  offset: 50
  cooling_temp: -10

# Session notes
session_notes: |
  Good night overall. Some thin clouds passed through around midnight.
  Lost about 30 minutes of data to wind gusts.

# Calibration info
calibration_notes: "Using master darks from 2024-01-10, flats from this session"

# Processing guidance
processing_goals:
  - "Bring out faint outer shell of nebula"
  - "Preserve star colors"
  - "Natural-looking SHO palette"

# Known issues to address
known_issues:
  - "Slight gradient in lower right corner"
  - "A few satellite trails in Ha channel"
  - "Walking noise in darks (needs dithering compensation)"
"""
    with open(output_path, "w") as f:
        f.write(example)
