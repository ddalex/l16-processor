"""LRI file parsing and extraction.

This module provides tools for parsing and extracting data from Light L16
LRI (Light Raw Image) files.

Classes:
    LRIReader: Memory-mapped reader for efficient LRI file access
    LRIFile: Parsed LRI file structure with block index
    BlockHeader: Individual block header information
    LRIParseError: Exception raised for LRI parsing errors
    RawImageLocation: Location of a raw image within an LRI block

Functions:
    parse_lri: Parse an LRI file and return its structure
    validate_lri: Quick validation check for LRI files
    unpack_10bit: Unpack 10-bit packed Bayer data
    unpack_10bit_fast: Fast vectorized 10-bit unpacking
    find_jpeg_markers: Find JPEG boundaries in raw data
    analyze_lri_data: Analyze LRI file contents

Enums:
    MessageType: Block message types (LightHeader, ViewPreferences, GPSData)
    RawFormat: Raw image data formats (RAW_PACKED_10BPP, RAW_BAYER_JPEG)
"""

from l16processor.lri.calibration import (
    ExtrinsicParams,
    IntrinsicParams,
    L16Calibration,
    SensorCalibration,
    analyze_calibration_blob,
    compute_stereo_baseline,
    extract_calibration,
    select_stereo_pairs,
)
from l16processor.lri.extractor import (
    # Color matrix
    L16_COLOR_MATRIX_D65,
    ExtractedSensor,
    LRISensorExtractor,
    SensorExtractionConfig,
    SensorLocation,
    # Color processing
    apply_color_correction,
    apply_white_balance,
    # Demosaicing
    demosaic,
    demosaic_mhc_cpu,
    demosaic_mhc_gpu,
    estimate_white_balance,
    # Bayer utilities
    extract_bayer_channels,
    get_bayer_channel_indices,
    linear_to_srgb,
    srgb_to_linear,
    subtract_black_level,
)
from l16processor.lri.metadata import (
    ExposureSettings,
    GPSData,
    LRIMetadata,
    SensorMetadata,
    extract_metadata,
    get_sensor_focal_lengths,
    get_sensor_positions,
)
from l16processor.lri.parser import (
    BLOCK_HEADER_SIZE,
    LRI_SIGNATURE,
    BlockHeader,
    LRIFile,
    LRIParseError,
    LRIReader,
    MessageType,
    RawFormat,
    iterate_blocks,
    parse_block_header,
    parse_lri,
    validate_lri,
)
from l16processor.lri.proto import (
    CameraModuleInfo,
    LightHeaderInfo,
    SurfaceInfo,
    parse_light_header,
    parse_lri_metadata,
)
from l16processor.lri.raw import (
    L16_BAYER_PATTERN,
    L16_BITS_PER_PIXEL,
    L16_BLACK_LEVEL,
    L16_SENSOR_HEIGHT,
    L16_SENSOR_WIDTH,
    L16_WHITE_LEVEL,
    RawImageLocation,
    analyze_lri_data,
    create_sensor_data_from_raw,
    extract_block_data_area,
    find_jpeg_markers,
    unpack_10bit,
    unpack_10bit_fast,
)

__all__ = [
    # Classes
    "BlockHeader",
    "LRIFile",
    "LRIParseError",
    "LRIReader",
    "RawImageLocation",
    # Extractor classes
    "ExtractedSensor",
    "LRISensorExtractor",
    "SensorExtractionConfig",
    "SensorLocation",
    # Metadata classes
    "ExposureSettings",
    "GPSData",
    "LRIMetadata",
    "SensorMetadata",
    # Protobuf classes
    "CameraModuleInfo",
    "LightHeaderInfo",
    "SurfaceInfo",
    # Calibration classes
    "ExtrinsicParams",
    "IntrinsicParams",
    "L16Calibration",
    "SensorCalibration",
    # Functions - Parser
    "iterate_blocks",
    "parse_block_header",
    "parse_lri",
    "validate_lri",
    # Functions - Raw extraction
    "analyze_lri_data",
    "create_sensor_data_from_raw",
    "extract_block_data_area",
    "find_jpeg_markers",
    "unpack_10bit",
    "unpack_10bit_fast",
    # Functions - Demosaicing
    "demosaic",
    "demosaic_mhc_cpu",
    "demosaic_mhc_gpu",
    # Functions - Color processing
    "apply_color_correction",
    "apply_white_balance",
    "estimate_white_balance",
    "linear_to_srgb",
    "srgb_to_linear",
    "subtract_black_level",
    # Functions - Bayer utilities
    "extract_bayer_channels",
    "get_bayer_channel_indices",
    # Functions - Metadata
    "extract_metadata",
    "get_sensor_focal_lengths",
    "get_sensor_positions",
    # Functions - Protobuf
    "parse_light_header",
    "parse_lri_metadata",
    # Functions - Calibration
    "analyze_calibration_blob",
    "compute_stereo_baseline",
    "extract_calibration",
    "select_stereo_pairs",
    # Enums
    "MessageType",
    "RawFormat",
    # Constants - Parser
    "BLOCK_HEADER_SIZE",
    "LRI_SIGNATURE",
    # Constants - L16 sensor
    "L16_BAYER_PATTERN",
    "L16_BITS_PER_PIXEL",
    "L16_BLACK_LEVEL",
    "L16_COLOR_MATRIX_D65",
    "L16_SENSOR_HEIGHT",
    "L16_SENSOR_WIDTH",
    "L16_WHITE_LEVEL",
]
