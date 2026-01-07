"""Metadata extraction for astrophotography images."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProcessingStep:
    """A single processing step from PixInsight history."""

    process: str
    timestamp: str | None = None
    parameters: dict = field(default_factory=dict)


@dataclass
class AstroMetadata:
    """Metadata extracted from astrophotography image files."""

    # Target information
    object_name: str | None = None
    ra_deg: float | None = None  # Right Ascension in degrees
    dec_deg: float | None = None  # Declination in degrees

    # Equipment
    camera: str | None = None
    telescope: str | None = None
    focal_length_mm: float | None = None
    pixel_size_um: float | None = None

    # Exposure
    exposure_time: float | None = None  # Single frame exposure in seconds
    total_exposure: float | None = None  # Total integration time in seconds

    # Astrometry
    has_astrometric_solution: bool = False
    astrometry_catalog: str | None = None

    # Processing info
    bayer_pattern: str | None = None
    image_type: str | None = None  # MasterLight, etc.
    processing_history: list[ProcessingStep] = field(default_factory=list)

    # Location
    latitude: float | None = None
    longitude: float | None = None

    # Raw properties for RAG storage
    raw_properties: dict = field(default_factory=dict)

    def to_context_string(self) -> str:
        """Format metadata as context string for vision model prompt."""
        lines = []

        if self.object_name:
            lines.append(f"Target: {self.object_name}")

        if self.ra_deg is not None and self.dec_deg is not None:
            # Convert to sexagesimal for readability
            ra_h = self.ra_deg / 15  # Convert degrees to hours
            ra_h_int = int(ra_h)
            ra_m = (ra_h - ra_h_int) * 60
            ra_m_int = int(ra_m)
            ra_s = (ra_m - ra_m_int) * 60

            dec_sign = "+" if self.dec_deg >= 0 else "-"
            dec_abs = abs(self.dec_deg)
            dec_d = int(dec_abs)
            dec_m = (dec_abs - dec_d) * 60
            dec_m_int = int(dec_m)
            dec_s = (dec_m - dec_m_int) * 60

            lines.append(
                f"Coordinates: RA {ra_h_int}h {ra_m_int}m {ra_s:.1f}s, "
                f"Dec {dec_sign}{dec_d}° {dec_m_int}' {dec_s:.1f}\""
            )

        equipment_parts = []
        if self.camera:
            equipment_parts.append(self.camera)
        if self.telescope:
            equipment_parts.append(f"on {self.telescope}")
        if self.focal_length_mm:
            equipment_parts.append(f"@ {self.focal_length_mm:.0f}mm")
        if equipment_parts:
            lines.append(f"Equipment: {' '.join(equipment_parts)}")

        if self.exposure_time:
            if self.total_exposure:
                total_min = self.total_exposure / 60
                lines.append(
                    f"Exposure: {self.exposure_time:.0f}s subs, "
                    f"{total_min:.1f} min total integration"
                )
            else:
                lines.append(f"Exposure: {self.exposure_time:.0f}s")

        if self.has_astrometric_solution:
            cat = f" ({self.astrometry_catalog})" if self.astrometry_catalog else ""
            lines.append(f"Plate solved: Yes{cat}")

        if self.processing_history:
            lines.append("Processing applied:")
            for step in self.processing_history:
                lines.append(f"  - {step.process}")

        return "\n".join(lines) if lines else "No metadata available"


def extract_xisf_metadata(path: Path) -> AstroMetadata:
    """Extract metadata from an XISF file.

    Args:
        path: Path to the XISF file.

    Returns:
        AstroMetadata with extracted information.
    """
    try:
        import xisf
    except ImportError:
        return AstroMetadata()

    try:
        xisf_obj = xisf.XISF(str(path))
        images_meta = xisf_obj.get_images_metadata()

        if not images_meta:
            return AstroMetadata()

        # Use first image's metadata
        meta = images_meta[0]
        props = meta.get("XISFProperties", {})
        fits = meta.get("FITSKeywords", {})

        metadata = AstroMetadata()

        # Extract from XISFProperties
        metadata.object_name = _get_prop_value(props, "Observation:Object:Name")
        metadata.ra_deg = _get_prop_value(props, "Observation:Center:RA")
        metadata.dec_deg = _get_prop_value(props, "Observation:Center:Dec")
        metadata.camera = _get_prop_value(props, "Instrument:Camera:Name")
        metadata.telescope = _get_prop_value(props, "Instrument:Telescope:Name")

        # Focal length is in meters in XISF, convert to mm
        focal_m = _get_prop_value(props, "Instrument:Telescope:FocalLength")
        if focal_m:
            metadata.focal_length_mm = focal_m * 1000

        metadata.pixel_size_um = _get_prop_value(props, "Instrument:Sensor:XPixelSize")
        metadata.exposure_time = _get_prop_value(props, "Instrument:FrameExposureTime")

        # Total exposure might be an array (per channel), take average
        total_exp = _get_prop_value(props, "PCL:TotalExposureTime")
        if total_exp is not None:
            if hasattr(total_exp, "__iter__") and not isinstance(total_exp, str):
                import numpy as np

                metadata.total_exposure = float(np.mean(total_exp))
            else:
                metadata.total_exposure = float(total_exp)

        metadata.latitude = _get_prop_value(props, "Observation:Location:Latitude")
        metadata.longitude = _get_prop_value(props, "Observation:Location:Longitude")
        metadata.bayer_pattern = _get_prop_value(props, "PCL:CFASourcePattern")

        # Check for astrometric solution
        if any(k.startswith("PCL:AstrometricSolution") for k in props):
            metadata.has_astrometric_solution = True
            metadata.astrometry_catalog = _get_prop_value(
                props, "PCL:AstrometricSolution:Catalog"
            )

        # Fallback to FITS keywords if XISF properties missing
        if not metadata.object_name:
            metadata.object_name = _get_fits_value(fits, "OBJECT")
        if metadata.ra_deg is None:
            ra_str = _get_fits_value(fits, "RA")
            if ra_str:
                try:
                    metadata.ra_deg = float(ra_str)
                except (ValueError, TypeError):
                    pass
        if metadata.dec_deg is None:
            dec_str = _get_fits_value(fits, "DEC")
            if dec_str:
                try:
                    metadata.dec_deg = float(dec_str)
                except (ValueError, TypeError):
                    pass

        # Image type
        metadata.image_type = meta.get("imageType")

        # Extract processing history if present
        history_xml = _get_prop_value(props, "PixInsight:ProcessingHistory")
        if history_xml:
            metadata.processing_history = extract_processing_history(history_xml)

        # Store raw properties for RAG
        metadata.raw_properties = {
            "xisf": {k: v.get("value") for k, v in props.items() if "value" in v},
            "fits": {k: _get_fits_value(fits, k) for k in fits},
        }

        return metadata

    except Exception:
        return AstroMetadata()


def extract_fits_metadata(path: Path) -> AstroMetadata:
    """Extract metadata from a FITS file.

    Args:
        path: Path to the FITS file.

    Returns:
        AstroMetadata with extracted information.
    """
    try:
        from astropy.io import fits
    except ImportError:
        return AstroMetadata()

    try:
        with fits.open(path) as hdul:
            header = hdul[0].header

            metadata = AstroMetadata()

            metadata.object_name = header.get("OBJECT")
            metadata.ra_deg = header.get("RA")
            metadata.dec_deg = header.get("DEC")
            metadata.camera = header.get("INSTRUME")
            metadata.telescope = header.get("TELESCOP")

            focal = header.get("FOCALLEN")
            if focal:
                metadata.focal_length_mm = float(focal)

            metadata.exposure_time = header.get("EXPTIME")
            metadata.bayer_pattern = header.get("BAYERPAT")

            # Store raw header
            metadata.raw_properties = {"fits": dict(header)}

            return metadata

    except Exception:
        return AstroMetadata()


def _get_prop_value(props: dict, key: str) -> Any:
    """Get value from XISF properties dict."""
    if key in props:
        return props[key].get("value")
    return None


def _get_fits_value(fits_dict: dict, key: str) -> Any:
    """Get value from FITS keywords dict."""
    if key in fits_dict:
        val = fits_dict[key]
        if isinstance(val, list) and val:
            return val[0].get("value")
        elif isinstance(val, dict):
            return val.get("value")
    return None


def extract_processing_history(xml_string: str) -> list[ProcessingStep]:
    """Parse PixInsight:ProcessingHistory XML to extract processing steps.

    Args:
        xml_string: XML string from PixInsight:ProcessingHistory property.

    Returns:
        List of ProcessingStep objects representing the processing history.
    """
    steps = []

    if not xml_string:
        return steps

    try:
        # Parse the XML
        root = ET.fromstring(xml_string)

        # PixInsight history XML format:
        # <processing-history>
        #   <entry process="ProcessName" timestamp="...">
        #     <parameters>...</parameters>
        #   </entry>
        # </processing-history>
        for entry in root.findall(".//entry"):
            process_name = entry.get("process", "Unknown")
            timestamp = entry.get("timestamp")

            # Extract parameters if present
            params = {}
            params_elem = entry.find("parameters")
            if params_elem is not None:
                # Parameters can be in various formats, try to extract key-value pairs
                for param in params_elem:
                    if param.text:
                        params[param.tag] = param.text

            steps.append(
                ProcessingStep(
                    process=process_name,
                    timestamp=timestamp,
                    parameters=params,
                )
            )

    except ET.ParseError:
        # If XML parsing fails, try to extract process names with regex as fallback
        import re

        # Look for process="ProcessName" patterns
        matches = re.findall(r'process="([^"]+)"', xml_string)
        for process_name in matches:
            steps.append(ProcessingStep(process=process_name))

    return steps
