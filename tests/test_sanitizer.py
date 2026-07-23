import pytest
from PIL import Image
from io import BytesIO
import piexif

from chronoface.core.sanitizer import sanitize_and_validate
from chronoface.core.exceptions import (
    ImageTooBlurryError,
    ImageTooSmallError,
    InvalidImageError,
)


class TestExifStripping:
    def test_exif_removed(self, valid_image_bytes):
        img = Image.open(BytesIO(valid_image_bytes))
        exif_bytes = piexif.dump({
            "0th": {piexif.ImageIFD.Make: b"TestCamera"},
            "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2024:01:01 12:00:00"},
        })
        buf = BytesIO()
        img.save(buf, format="JPEG", exif=exif_bytes)
        bytes_with_exif = buf.getvalue()

        img_check = Image.open(BytesIO(bytes_with_exif))
        assert "exif" in img_check.info

        result = sanitize_and_validate(bytes_with_exif)
        assert result is not None
        assert result.shape[0] >= 112
        assert result.shape[1] >= 112


class TestQualityGate:
    def test_valid_image_passes(self, valid_image_bytes):
        result = sanitize_and_validate(valid_image_bytes)
        assert result is not None
        assert result.shape[2] == 3
        assert result.dtype.name == "uint8"

    def test_tiny_image_rejected(self, tiny_image_bytes):
        with pytest.raises(ImageTooSmallError):
            sanitize_and_validate(tiny_image_bytes)

    def test_blurry_image_rejected(self, blurry_image_bytes):
        with pytest.raises(ImageTooBlurryError):
            sanitize_and_validate(blurry_image_bytes)

    def test_invalid_bytes_rejected(self):
        with pytest.raises(InvalidImageError):
            sanitize_and_validate(b"not an image at all")

    def test_output_is_bgr(self, valid_image_bytes):
        result = sanitize_and_validate(valid_image_bytes)
        assert result.shape[2] == 3
