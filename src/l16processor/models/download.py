"""Model download manager with progress tracking and resume support.

This module handles downloading models from:
- HuggingFace Hub (via huggingface_hub library)
- Direct URLs (with resume support)

Usage:
    from l16processor.models.download import download_model, get_model_path

    # Download a model (with progress bar)
    path = download_model("depth-anything-v2-base")

    # Check if already downloaded
    path = get_model_path("depth-anything-v2-base")
    if path is None:
        path = download_model("depth-anything-v2-base")
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable
from pathlib import Path

import requests
from tqdm import tqdm

from l16processor.core.cache import DEFAULT_CACHE_DIR
from l16processor.core.logging import get_logger
from l16processor.models.zoo import get_model_info

logger = get_logger(__name__)

# Default models directory
DEFAULT_MODELS_DIR = DEFAULT_CACHE_DIR / "models"

# Download settings
CHUNK_SIZE = 8192  # 8 KB chunks
DEFAULT_TIMEOUT = 30  # seconds
MAX_RETRIES = 3


class DownloadError(Exception):
    """Error downloading a model."""

    pass


class ChecksumError(Exception):
    """Checksum verification failed."""

    pass


def get_models_dir() -> Path:
    """Get the models cache directory.

    Creates the directory if it doesn't exist.

    Returns:
        Path to models directory
    """
    models_dir = DEFAULT_MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def get_model_path(name: str) -> Path | None:
    """Get the local path to a downloaded model.

    Args:
        name: Model name or ModelInfo object

    Returns:
        Path to model file if downloaded, None otherwise
    """
    info = get_model_info(name) if isinstance(name, str) else name
    model_path = get_models_dir() / info.cache_filename

    if model_path.exists():
        return model_path
    return None


def verify_checksum(path: Path, expected_sha256: str) -> bool:
    """Verify SHA256 checksum of a file.

    Args:
        path: Path to file
        expected_sha256: Expected SHA256 hash (hex string)

    Returns:
        True if checksum matches
    """
    if expected_sha256 == "placeholder":
        # Skip verification for placeholder checksums
        logger.warning("Skipping checksum verification (placeholder)", path=str(path))
        return True

    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            sha256.update(chunk)

    actual = sha256.hexdigest()
    matches = actual == expected_sha256.lower()

    if not matches:
        logger.error(
            "Checksum mismatch",
            path=str(path),
            expected=expected_sha256[:16] + "...",
            actual=actual[:16] + "...",
        )

    return matches


def download_file(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    resume: bool = True,
    progress: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
) -> None:
    """Download a file from URL with optional resume support.

    Args:
        url: URL to download
        dest: Destination path
        expected_size: Expected file size in bytes (for progress)
        resume: Whether to resume partial downloads
        progress: Whether to show progress bar
        progress_callback: Optional callback(downloaded, total)

    Raises:
        DownloadError: If download fails
    """
    headers = {}
    mode = "wb"
    downloaded = 0

    # Check for partial download
    if resume and dest.exists():
        downloaded = dest.stat().st_size
        headers["Range"] = f"bytes={downloaded}-"
        mode = "ab"
        logger.info("Resuming download", path=str(dest), from_byte=downloaded)

    try:
        response = requests.get(
            url,
            headers=headers,
            stream=True,
            timeout=DEFAULT_TIMEOUT,
            allow_redirects=True,
        )

        # Handle resume response
        if response.status_code == 416:
            # Range not satisfiable - file is complete
            logger.info("Download already complete", path=str(dest))
            return

        response.raise_for_status()

        # Get total size
        if response.status_code == 206:
            # Partial content - resuming
            content_range = response.headers.get("Content-Range", "")
            if "/" in content_range:
                total_size = int(content_range.split("/")[-1])
            else:
                total_size = expected_size or 0
        else:
            total_size = int(response.headers.get("Content-Length", 0))
            if downloaded > 0:
                # Server doesn't support resume, start over
                downloaded = 0
                mode = "wb"

        # Create progress bar
        pbar = None
        if progress:
            pbar = tqdm(
                total=total_size,
                initial=downloaded,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
            )

        # Download
        with open(dest, mode) as f:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

                    if pbar:
                        pbar.update(len(chunk))

                    if progress_callback:
                        progress_callback(downloaded, total_size)

        if pbar:
            pbar.close()

        logger.info("Download complete", path=str(dest), size=downloaded)

    except requests.RequestException as e:
        raise DownloadError(f"Download failed: {e}") from e


def download_from_huggingface(
    repo_id: str,
    filename: str,
    dest: Path,
    *,
    progress: bool = True,
) -> None:
    """Download a file from HuggingFace Hub.

    Args:
        repo_id: Repository ID (e.g., "depth-anything/Depth-Anything-V2-Small")
        filename: Filename within the repository
        dest: Destination path
        progress: Whether to show progress

    Raises:
        DownloadError: If download fails
    """
    try:
        from huggingface_hub import hf_hub_download

        logger.info(
            "Downloading from HuggingFace Hub",
            repo_id=repo_id,
            filename=filename,
        )

        # Download to a temporary location first
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=dest.parent,
            local_dir_use_symlinks=False,
        )

        # Move to final destination if needed
        downloaded_path = Path(downloaded_path)
        if downloaded_path != dest:
            shutil.move(str(downloaded_path), str(dest))

        logger.info("Download complete", path=str(dest))

    except ImportError:
        # Fallback to direct URL if huggingface_hub not installed
        logger.warning("huggingface_hub not installed, falling back to direct download")
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        download_file(url, dest, progress=progress)

    except Exception as e:
        raise DownloadError(f"HuggingFace download failed: {e}") from e


def download_model(
    name: str,
    *,
    force: bool = False,
    verify: bool = True,
    progress: bool = True,
) -> Path:
    """Download a model by name.

    Args:
        name: Model name from the registry
        force: Force re-download even if exists
        verify: Verify checksum after download
        progress: Show progress bar

    Returns:
        Path to the downloaded model file

    Raises:
        DownloadError: If download fails
        ChecksumError: If checksum verification fails
    """
    info = get_model_info(name)
    dest = get_models_dir() / info.cache_filename

    # Check if already downloaded
    if dest.exists() and not force:
        if verify and info.sha256 != "placeholder":
            if verify_checksum(dest, info.sha256):
                logger.info("Model already downloaded", model_name=name, path=str(dest))
                return dest
            else:
                logger.warning("Checksum mismatch, re-downloading", model_name=name)
        else:
            logger.info("Model already downloaded", model_name=name, path=str(dest))
            return dest

    logger.info(
        "Downloading model",
        model_name=name,
        size_mb=info.size_mb,
        dest=str(dest),
    )

    # Create temp file for atomic download
    temp_path = dest.with_suffix(".tmp")

    try:
        if info.is_huggingface and info.repo_id and info.filename:
            download_from_huggingface(
                info.repo_id,
                info.filename,
                temp_path,
                progress=progress,
            )
        else:
            expected_size = int(info.size_mb * 1024 * 1024)
            download_file(
                info.url,
                temp_path,
                expected_size=expected_size,
                progress=progress,
            )

        # Verify checksum
        if verify and not verify_checksum(temp_path, info.sha256):
            temp_path.unlink()
            raise ChecksumError(f"Checksum verification failed for {name}")

        # Atomic move
        temp_path.rename(dest)

        logger.info("Model download complete", model_name=name, path=str(dest))
        return dest

    except Exception:
        # Clean up temp file on error
        if temp_path.exists():
            temp_path.unlink()
        raise


def ensure_model(name: str) -> Path:
    """Ensure a model is downloaded and return its path.

    This is a convenience function that checks if the model exists
    and downloads it if not.

    Args:
        name: Model name from the registry

    Returns:
        Path to the model file
    """
    path = get_model_path(name)
    if path is not None:
        return path
    return download_model(name)


def delete_model(name: str) -> bool:
    """Delete a downloaded model.

    Args:
        name: Model name

    Returns:
        True if model was deleted
    """
    path = get_model_path(name)
    if path is None:
        return False

    path.unlink()
    logger.info("Deleted model", model_name=name, path=str(path))
    return True


def get_download_size(names: list[str]) -> float:
    """Calculate total download size for multiple models.

    Args:
        names: List of model names

    Returns:
        Total size in megabytes
    """
    total = 0.0
    for name in names:
        info = get_model_info(name)
        if get_model_path(name) is None:
            total += info.size_mb
    return total


def list_downloaded_models() -> list[str]:
    """List all downloaded models.

    Returns:
        List of model names that are downloaded
    """
    from l16processor.models.zoo import list_models

    downloaded = []
    for info in list_models():
        if get_model_path(info.name) is not None:
            downloaded.append(info.name)
    return downloaded
