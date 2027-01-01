"""Cloudinary raw file upload and delete helpers for PDF and DOCX documents."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)


def is_configured() -> bool:
    return bool(
        os.getenv("CLOUDINARY_CLOUD_NAME")
        and os.getenv("CLOUDINARY_API_KEY")
        and os.getenv("CLOUDINARY_API_SECRET")
    )


def _configure():
    if not is_configured():
        raise RuntimeError(
            "Cloudinary credentials are missing. Set CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET in backend/.env."
        )
    # Lazy import so server startup and login stay fast
    import cloudinary
    import cloudinary.uploader

    cloudinary.config(
        cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
        api_key=os.getenv("CLOUDINARY_API_KEY"),
        api_secret=os.getenv("CLOUDINARY_API_SECRET"),
        secure=True,
    )
    return cloudinary.uploader


def upload_raw_file(file_path: Path, public_id: str) -> tuple[str, str]:
    """Upload a PDF or DOCX file to Cloudinary as a raw resource.

    Returns (public_id, secure_url).
    """
    uploader = _configure()
    result = uploader.upload(
        str(file_path),
        resource_type="raw",
        public_id=f"clouddesk/{public_id}",
        overwrite=True,
    )
    return result["public_id"], result["secure_url"]


def get_signed_download_url(public_id: str, file_type: str = "") -> str:
    """Generate a short-lived signed Cloudinary URL for raw files (bypasses PDF delivery 401)."""
    _configure()
    import cloudinary.utils

    return cloudinary.utils.private_download_url(
        public_id,
        format=file_type.lower().lstrip(".") if file_type else None,
        resource_type="raw",
        type="upload",
    )


def delete_raw_file(public_id: Optional[str]) -> None:
    """Delete a raw file from Cloudinary. Ignores missing/empty public IDs."""
    if not public_id or not is_configured():
        return
    uploader = _configure()
    uploader.destroy(public_id, resource_type="raw")
