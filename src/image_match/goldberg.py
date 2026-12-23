from __future__ import annotations

import os
import shutil
import tempfile
from io import BytesIO
from typing import Any, cast
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgba2rgb
from skimage.io import imread
from skimage.util import img_as_float
from tifffile import EXTRASAMPLE

try:
    from cairosvg import svg2png
except ImportError:
    svg2png = None

# accepted inputs anywhere an image can be loaded from
type ImageInput = str | os.PathLike[str] | bytes | bytearray | memoryview | np.ndarray


class CorruptImageError(RuntimeError):
    """Raised when image data cannot be decoded."""


class _NonFiniteImageError(ValueError):
    """Internal marker for validation failures that are not decode failures."""


def _require_finite_image(image: np.ndarray) -> np.ndarray:
    """Reject non-finite pixels before they can corrupt numeric signatures."""
    if not np.all(np.isfinite(image)):
        raise _NonFiniteImageError("image array must contain only finite values")
    return image


def _cmyk_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert CMYK channel values to RGB using the standard ink model."""
    array = np.asarray(image)
    if array.dtype == np.uint8:
        # Match Pillow's rounded integer conversion exactly for the common
        # eight-bit case.
        cmyk = array[..., :4].astype(np.uint16)
        rgb = ((255 - cmyk[..., :3]) * (255 - cmyk[..., 3:4]) + 127) // 255
        return np.ascontiguousarray(rgb.astype(np.uint8))
    cmyk = img_as_float(array[..., :4])
    return np.ascontiguousarray((1.0 - cmyk[..., :3]) * (1.0 - cmyk[..., 3:4]))


def _scale_packed_integer_samples(image: np.ndarray, bitspersample: Any) -> np.ndarray:
    """Scale packed integer samples by their TIFF bit depth.

    tifffile unpacks sub-byte samples into wider integer dtypes without
    stretching them to the storage dtype range. Convert only those packed
    samples to floats; full-depth integer samples keep their exact dtype paths.
    """
    array = np.asarray(image)
    if not np.issubdtype(array.dtype, np.integer) or bitspersample is None:
        return array
    if isinstance(bitspersample, (tuple, list)):
        if len(set(bitspersample)) != 1:
            return array
        bitspersample = bitspersample[0]
    bits = int(bitspersample)
    dtype_bits = array.dtype.itemsize * 8
    if bits < 1 or bits >= dtype_bits:
        return array

    values = array.astype(np.float64)
    if np.issubdtype(array.dtype, np.unsignedinteger):
        return values / float((1 << bits) - 1)

    positive_max = float((1 << (bits - 1)) - 1) if bits > 1 else 1.0
    negative_magnitude = float(1 << (bits - 1))
    return np.where(values < 0, values / negative_magnitude, values / positive_max)


def _invert_sample_intensity(image: np.ndarray) -> np.ndarray:
    """Invert sample intensity within the storage type's white-to-black range."""
    array = np.asarray(image)
    if array.dtype == np.bool_:
        return np.logical_not(array)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        if np.issubdtype(array.dtype, np.signedinteger):
            # Signed dtype endpoints are symmetric except for the extra negative
            # value. Widen before subtraction so inverting the minimum cannot
            # overflow, then return to the storage dtype.
            widened = array.astype(np.int64)
            return (info.max + info.min - widened).astype(array.dtype)
        return info.max - array
    return 1.0 - array


def _gray_alpha_to_gray(image: np.ndarray, *, premultiplied: bool = False) -> np.ndarray:
    """Composite a two-channel greyscale+alpha image over a white background."""
    array = img_as_float(image)
    alpha = array[..., 1]
    gray = array[..., 0] if premultiplied else alpha * array[..., 0]
    return np.clip((1.0 - alpha) + gray, 0.0, 1.0)


def _normalize_decoded_image(image: np.ndarray, *, cmyk: bool = False, invert: bool = False, premultiplied_alpha: bool = False) -> np.ndarray:
    """Normalize decoder output to a single two-dimensional float image.

    Animated GIFs and multi-page TIFFs can be returned as frame-stacked
    arrays. Use the first frame, as Pillow does, and normalize integer greyscale
    rasters to floats so file, URL, and in-memory input decode identically.
    """
    array = np.asarray(image)
    try:
        # A trailing 1/3/4-length axis is a channel axis; other extra leading
        # axes are frame/page axes. Pillow already exposes only the first frame
        # for some in-memory TIFFs, while tifffile exposes the whole stack for
        # the same file, so normalize both shapes to one frame here.
        while array.ndim > 3 or (array.ndim == 3 and array.shape[-1] not in (1, 2, 3, 4)):
            array = array[0]
    except IndexError:
        raise CorruptImageError() from None

    if invert:
        if array.ndim == 2:
            array = _invert_sample_intensity(array)
        elif array.ndim == 3 and array.shape[-1] in (1, 2):
            # MINISWHITE inversion applies to the grey sample, never to alpha.
            array = array.copy()
            array[..., 0] = _invert_sample_intensity(array[..., 0])

    if array.ndim == 3:
        channels = array.shape[-1]
        if channels == 1:
            array = array[..., 0]
        elif channels == 2:
            array = _gray_alpha_to_gray(array, premultiplied=premultiplied_alpha)
        elif channels == 4:
            if cmyk:
                rgb = _cmyk_to_rgb(array)
            elif premultiplied_alpha:
                rgba = img_as_float(array)
                rgb = np.clip(rgba[..., :3] + (1.0 - rgba[..., 3:4]), 0.0, 1.0)
            else:
                rgb = rgba2rgb(array)
            array = rgb2gray(rgb)
        elif channels == 3:
            array = rgb2gray(array)
    if array.ndim != 2 or array.size == 0:
        raise CorruptImageError()
    return _require_finite_image(img_as_float(array))


def _source_magic(source: Any) -> bytes | None:
    """Return the first four bytes of a local path or seekable byte stream."""
    if isinstance(source, BytesIO):
        position = source.tell()
        magic = source.read(4)
        source.seek(position)
        return magic
    if isinstance(source, (str, os.PathLike)) and "://" not in str(source):
        try:
            with open(source, "rb") as handle:
                return handle.read(4)
        except OSError:
            return None
    return None


def _decode_pillow_rgb(source: Any) -> np.ndarray:
    """Decode an image through Pillow's format-aware color conversion."""
    with Image.open(source) as image:
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            return _require_finite_image(rgb2gray(rgba2rgb(np.asarray(rgba, dtype=np.uint8))))
        rgb = image.convert("RGB")
        return _require_finite_image(rgb2gray(np.asarray(rgb, dtype=np.uint8)))


def _pillow_has_transparency(source: Any) -> bool:
    """Return whether Pillow sees transparency metadata in an image."""
    try:
        with Image.open(source) as image:
            return "transparency" in image.info
    except Exception:
        return False
    finally:
        if isinstance(source, BytesIO):
            source.seek(0)


def _try_decode_pillow_rgb(source: Any) -> np.ndarray | None:
    """Try Pillow decoding, returning None so another decoder can be tried."""
    try:
        return _decode_pillow_rgb(source)
    except Exception:
        return None


def _try_decode_svg(stream: bytes) -> np.ndarray | None:
    """Try SVG rasterization, returning None when input is not decodable SVG."""
    if svg2png is None:
        return None
    try:
        png = svg2png(bytestring=stream)
    except Exception:
        # cairosvg raises defusedxml exceptions, ParseError, ValueError, etc.
        return None
    return _try_decode_pillow_rgb(BytesIO(png)) if png else None


def _download_to_tempfile(url: str) -> str:
    """Download an HTTP(S) image while preserving its filename extension."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("only HTTP(S) image URLs are supported")
    suffix = os.path.splitext(parts.path)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
        temporary_name = temporary.name
    try:
        # The URL scheme is restricted to HTTP(S) before this point.
        with urlopen(url) as response, open(temporary_name, "wb") as output:  # nosec B310
            shutil.copyfileobj(response, output)
    except Exception:
        os.unlink(temporary_name)
        raise
    return temporary_name


def _select_tiff_color_channels(array: np.ndarray, base_channels: int, extrasamples: Any) -> tuple[np.ndarray, bool]:
    """Keep TIFF color channels plus a declared alpha channel, if present."""
    if array.ndim != 3 or array.shape[-1] <= base_channels:
        return array, False

    alpha_position = None
    premultiplied = False
    extra_count = array.shape[-1] - base_channels
    for position, extrasample in enumerate(extrasamples):
        if position >= extra_count:
            break
        if extrasample in (EXTRASAMPLE.ASSOCALPHA, EXTRASAMPLE.UNASSALPHA):
            alpha_position = position
            premultiplied = extrasample == EXTRASAMPLE.ASSOCALPHA
            break

    if alpha_position is None:
        return array[..., :base_channels], False

    alpha_channel = base_channels + alpha_position
    selected = np.concatenate((array[..., :base_channels], array[..., alpha_channel : alpha_channel + 1]), axis=-1)
    return selected, premultiplied


def _decode_tiff(source: Any) -> np.ndarray:
    """Decode TIFF through tifffile's metadata-aware first-page API."""
    # BytesIO input otherwise uses Pillow's TIFF plugin while paths use
    # tifffile. Pillow promotes signed 16-bit samples to int32 and exposes
    # only the first page, changing both scaling and shape.
    from tifffile import PHOTOMETRIC, TiffFile

    with TiffFile(source) as tiff:
        # tifffile types pages as a page/frame union even though ordinary
        # TIFF files expose full tag metadata on their first page.
        page = cast(Any, tiff.pages[0])
        if page.photometric not in (PHOTOMETRIC.MINISBLACK, PHOTOMETRIC.MINISWHITE, PHOTOMETRIC.RGB, PHOTOMETRIC.PALETTE, PHOTOMETRIC.SEPARATED):
            # YCbCr, CIE L*a*b*, and other color spaces must not be mistaken
            # for RGB. Pillow implements the common conversions; if it does
            # not support the encoding either, the caller raises a decode error.
            raise ValueError(f"unsupported TIFF photometric interpretation: {page.photometric!r}")
        array = page.asarray()
        if "S" in page.axes:
            # Planar-separated TIFFs expose samples as a leading plane axis
            # rather than as trailing channels.
            array = np.moveaxis(array, page.axes.index("S"), -1)
        if page.photometric != PHOTOMETRIC.PALETTE:
            array = _scale_packed_integer_samples(array, page.bitspersample)
        if page.photometric == PHOTOMETRIC.PALETTE and page.colormap is not None:
            # Palette samples are indexes into a channel-major colormap;
            # they are not luminance values.
            array = page.colormap.T[array]
            if array.dtype == np.uint16:
                # TIFF colormaps are 16-bit even for 8-bit palette indexes.
                # Pillow expands them to 8-bit channels by taking the high byte.
                array = (array >> 8).astype(np.uint8)
        premultiplied_alpha = False
        if page.photometric in (PHOTOMETRIC.MINISBLACK, PHOTOMETRIC.MINISWHITE, PHOTOMETRIC.RGB):
            base_channels = 3 if page.photometric == PHOTOMETRIC.RGB else 1
            array, premultiplied_alpha = _select_tiff_color_channels(array, base_channels, page.extrasamples)

        cmyk = page.photometric == PHOTOMETRIC.SEPARATED
        if cmyk and array.ndim == 3 and array.shape[-1] > 4:
            # Extra samples are not CMYK inks. Pillow likewise ignores
            # unspecified extras when converting separated TIFFs to RGB.
            array = array[..., :4]
        return _normalize_decoded_image(
            array,
            cmyk=cmyk,
            invert=page.photometric == PHOTOMETRIC.MINISWHITE,
            premultiplied_alpha=premultiplied_alpha,
        )


def _imread_single_image(source: Any) -> np.ndarray:
    """Read one image and normalize frames, channels, and dtype."""
    if isinstance(source, str):
        parts = urlsplit(source)
        if parts.scheme in ("http", "https") and parts.netloc:
            # Materialize URLs through the same local-file/bytes decoder path.
            # Keeping the suffix also preserves format hints for formats without
            # reliable magic bytes.
            temporary = _download_to_tempfile(source)
            try:
                return _imread_single_image(temporary)
            finally:
                os.unlink(temporary)

    magic = _source_magic(source)
    if magic in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        try:
            return _decode_tiff(source)
        except _NonFiniteImageError:
            raise
        except Exception as tiff_error:
            # tifffile delegates packed sub-byte integers and some compressions
            # to the optional imagecodecs package. Pillow can decode common
            # baseline forms itself, so keep path input consistent with bytes.
            if isinstance(source, BytesIO):
                source.seek(0)
            pillow_decoded = _try_decode_pillow_rgb(source)
            if pillow_decoded is not None:
                return pillow_decoded
            raise CorruptImageError() from tiff_error
    if magic is not None and magic[:3] == b"\xff\xd8\xff":
        # A four-channel JPEG is CMYK, not RGBA. Pillow knows the JPEG color
        # transform; treating the raw fourth channel as alpha loses the black
        # ink channel and produces much too bright images.
        try:
            return _decode_pillow_rgb(source)
        except _NonFiniteImageError:
            raise
        except Exception as exc:
            raise CorruptImageError() from exc
    if magic in (b"\x89PNG", b"GIF8") and _pillow_has_transparency(source):
        # imageio drops PNG tRNS and GIF indexed transparency instead of
        # producing an alpha channel. Pillow preserves that metadata.
        try:
            return _decode_pillow_rgb(source)
        except _NonFiniteImageError:
            raise
        except Exception as exc:
            raise CorruptImageError() from exc
    try:
        decoded = imread(source)
    except (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError):
        raise
    except Exception as exc:
        if isinstance(source, BytesIO):
            source.seek(0)
        pillow_decoded = _try_decode_pillow_rgb(source)
        if pillow_decoded is not None:
            return pillow_decoded
        if isinstance(source, (str, os.PathLike)):
            try:
                with open(source, "rb") as image_file:
                    svg_decoded = _try_decode_svg(image_file.read())
            except OSError:
                svg_decoded = None
            if svg_decoded is not None:
                return svg_decoded
        raise CorruptImageError() from exc
    return _normalize_decoded_image(decoded)


def _diagonal_differences(matrix: np.ndarray, diagonals: np.ndarray) -> np.ndarray:
    """Differences along each diagonal of a square matrix, reassembled into
    a matrix the same shape as the input.
    """
    return np.sum([np.diagflat(np.insert(np.diff(np.diag(matrix, i)), 0, 0), i) for i in diagonals], axis=0)


class ImageSignature:
    """Image signature generator.

    Based on the method of Goldberg, et al. Available at http://www.cs.cmu.edu/~hcwong/Pdfs/icip02.ps
    """

    def __init__(
        self,
        n: int = 9,
        crop_percentiles: tuple[int, int] | None = (5, 95),
        P: int | None = None,
        diagonal_neighbors: bool = True,
        identical_tolerance: float = 2 / 255.0,
        n_levels: int = 2,
        fix_ratio: bool = False,
    ) -> None:
        """Initialize the signature generator.

        The default parameters match those given in Goldberg's paper.

        Note:
            Non-default parameters have not been extensively tested. Use carefully.

        Args:
            n (Optional[int]): size of grid imposed on image. Grid is n x n (default 9)
            crop_percentiles (Optional[Tuple[int]]): lower and upper bounds when considering how much
                variance to keep in the image (default (5, 95))
            P (Optional[int]): size of sample region, P x P. If none, uses a sample region based
                on the size of the image (default None)
            diagonal_neighbors (Optional[boolean]): whether to include diagonal grid neighbors
                (default True)
            identical_tolerance (Optional[float]): cutoff difference for declaring two adjacent
                grid points identical (default 2/255)
            n_levels (Optional[int]): number of positive and negative groups to stratify neighbor
                differences into. n = 2 -> [-2, -1, 0, 1, 2] (default 2)
            fix_ratio (Optional[boolean]): use the larger crop ratio for both directions. Only use
                if you can guarantee the incoming image is square (default False)

        """
        # check inputs
        assert crop_percentiles is None or len(crop_percentiles) == 2, "crop_percentiles should be a two-value tuple, or None"
        if crop_percentiles is not None:
            assert crop_percentiles[0] >= 0, f"Lower crop_percentiles limit should be > 0 ({crop_percentiles[0]!r} given)"
            assert crop_percentiles[1] <= 100, f"Upper crop_percentiles limit should be < 100 ({crop_percentiles[1]!r} given)"
            assert crop_percentiles[0] < crop_percentiles[1], "Upper crop_percentile limit should be greater than lower limit."
            self.lower_percentile = crop_percentiles[0]
            self.upper_percentile = crop_percentiles[1]
            self.crop_percentiles = crop_percentiles
        else:
            self.crop_percentiles = crop_percentiles
            self.lower_percentile = 0
            self.upper_percentile = 100

        assert type(n) is int, "n should be an integer > 1"
        assert n > 1, f"n should be greater than 1 ({n!r} given)"
        self.n = n

        assert type(P) is int or P is None, "P should be an integer >= 1, or None"
        if P is not None:
            assert P >= 1, f"P should be greater than 0 ({P!r} given)"
        self.P = P

        assert type(diagonal_neighbors) is bool, "diagonal_neighbors should be boolean"
        self.diagonal_neighbors = diagonal_neighbors
        self.sig_length = self.n**2 * (4 + self.diagonal_neighbors * 4)

        assert type(fix_ratio) is bool, "fix_ratio should be boolean"
        self.fix_ratio = fix_ratio

        assert type(identical_tolerance) is float or type(identical_tolerance) is int, "identical_tolerance should be a number between 1 and 0"
        assert 0.0 <= identical_tolerance <= 1.0, f"identical_tolerance should be greater than zero and less than one ({identical_tolerance!r} given)"
        self.identical_tolerance = identical_tolerance

        assert type(n_levels) is int, "n_levels should be an integer"
        assert n_levels > 0, f"n_levels should be > 0 ({n_levels!r} given)"
        assert n_levels <= 127, f"n_levels should fit in an int8 signature ({n_levels!r} given)"
        self.n_levels = n_levels

        self.handle_mpo = True

    def generate_signature(self, path_or_image: ImageInput, bytestream: bool = False) -> np.ndarray:
        """Generates an image signature.

        See section 3 of Goldberg, et al.

        Args:
            path_or_image (string or numpy.ndarray): image path, or image array
            bytestream (Optional[boolean]): will the image be passed as raw bytes?
                That is, is the 'path_or_image' argument an in-memory image?
                (default False)

        Returns:
            The image signature: A rank 1 numpy array of length n x n x 8
                (or n x n x 4 if diagonal_neighbors == False)

        Examples:
            >>> from image_match.goldberg import ImageSignature
            >>> gis = ImageSignature()
            >>> gis.generate_signature('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            array([ 0,  0,  0,  0,  0,  0,  2,  2,  0,  0,  0,  0,  0,  2,  2,  2,  0,
                    0,  0,  0,  2,  2,  2,  2,  0,  0,  0, -2,  2,  2,  1,  2,  0,  0,
                    0, -2,  2, -1, -1,  2,  0,  0,  0, -2, -2, -2, -2, -1,  0,  0,  0,
                    2, -1,  2,  2,  2,  0,  0,  0,  1, -1,  2,  2, -1,  0,  0,  0,  1,
                    0,  2, -1,  0,  0, -2, -2,  0, -2,  0,  2,  2, -2, -2, -2,  2,  2,
                    2,  2,  2, -2, -2, -2, -2, -2,  1,  2, -2, -2, -1,  1,  2,  1,  2,
                   -1,  1, -2,  1,  2, -1,  2, -1,  0,  2, -2,  2, -2, -2,  1, -2,  1,
                    2,  1, -2, -2, -1, -2,  1,  1, -1, -2, -2, -2,  2, -2,  2,  2,  2,
                    1,  1,  0,  2,  0,  2,  2,  0,  0, -2, -2,  0,  1,  0, -1,  1, -2,
                   -2, -1, -1,  1, -1,  1,  1, -2, -2, -2, -1, -2, -1,  1, -1,  2,  1,
                    1,  2,  1,  2,  2, -1, -1,  0,  2, -1,  2,  2, -1, -1, -2, -1, -1,
                   -2,  1, -2, -2, -1, -2, -1, -2, -1, -2, -2, -1, -1,  1, -2, -2,  2,
                   -1,  1,  1, -2, -2, -2,  0,  1,  0,  1, -1,  0,  0,  1,  1,  0,  1,
                    0,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -2, -1, -1, -1,
                   -2, -2,  1, -2, -2,  1, -2, -2, -2, -2,  1,  1,  2,  2,  1, -2, -2,
                   -1,  1,  2,  2, -1,  2, -2, -1,  1,  1,  1, -1, -2, -1, -2, -2,  0,
                    1, -1, -1,  1, -2, -2,  0,  1,  2,  1,  0,  2,  0,  2,  2,  0,  0,
                   -1,  1,  0,  1,  0,  1,  2, -1, -1,  1, -1, -1, -1,  2,  1,  1,  2,
                    2,  1, -2,  2,  2,  1,  2,  2,  2,  2, -1,  2,  2,  2,  2,  2,  2,
                    1,  2,  2,  2,  2,  1,  1,  2, -2,  2,  2,  2,  2, -1,  2,  2, -2,
                    2,  2,  2,  2,  0,  0, -2, -2,  1,  0, -1,  1, -1, -2,  0, -1,  0,
                   -1,  1,  0,  0, -1,  1,  0,  2,  0,  2,  2, -2, -2, -2, -2, -1, -1,
                   -1,  0, -1, -2, -2,  1, -1, -1,  1,  1, -1, -2, -2,  1,  1,  1,  1,
                    2, -2, -2, -2, -1,  1,  1,  1,  2, -2, -2, -2, -1, -1,  0,  1,  1,
                   -2, -2,  0,  1, -1,  1,  1,  1, -2,  1,  1,  1,  2,  2,  2,  2, -1,
                   -1,  0, -2,  0,  0,  1,  0,  0, -2,  1,  0, -1,  0, -1, -2, -2,  1,
                    1,  1,  1, -1, -1, -2,  0, -1, -1, -1, -1, -2, -2, -2, -1, -1, -1,
                    1,  1, -2, -2,  1, -2, -1,  0, -1,  0, -2, -1,  1, -2, -1, -1,  0,
                    0, -1,  0,  0, -1, -1, -2,  0, -1,  0,  0, -1, -1, -2,  0,  1,  1,
                    1,  0,  1, -2, -1,  0, -1,  0, -1,  0,  0,  0,  1,  1,  0, -1,  0,
                    2, -1,  2,  1,  2,  1, -2,  2, -1, -2,  2,  2,  2,  2,  2,  2,  2,
                    2,  2,  2,  2, -2,  2,  1,  2,  2, -1,  1,  1, -2,  1, -2, -2, -1,
                   -1,  0,  0, -1,  0, -2, -1, -1,  0,  0, -1,  0, -1, -1, -1, -1,  1,
                    0,  1,  1,  1, -1,  0,  1, -1,  0,  0, -1,  0, -1,  0,  0,  0, -2,
                   -2,  0, -2,  0,  0,  0,  1,  1, -2,  2, -2,  0,  0,  0,  2, -2, -1,
                    2,  2,  0,  0,  0, -2, -2,  2, -2,  1,  0,  0,  0, -2,  2,  2, -1,
                    2,  0,  0,  0,  1,  1,  1, -2,  1,  0,  0,  0,  1,  1,  1, -1,  1,
                    0,  0,  0,  1,  0,  1, -1,  1,  0,  0,  0, -1,  0,  0, -1,  0,  0,
                    0,  0], dtype=int8)

        """
        # Step 1:    Load image as array of grey-levels
        im_array = self.preprocess_image(
            path_or_image,
            bytestream=bytestream,
            handle_mpo=self.handle_mpo,
        )

        # Step 2a:   Determine cropping boundaries
        if self.crop_percentiles is not None:
            image_limits = self.crop_image(im_array, lower_percentile=self.lower_percentile, upper_percentile=self.upper_percentile, fix_ratio=self.fix_ratio)
        else:
            image_limits = None

        # Step 2b:   Generate grid centers
        x_coords, y_coords = self.compute_grid_points(im_array, n=self.n, window=image_limits)

        # Step 3:    Compute grey level mean of each P x P
        #           square centered at each grid point
        avg_grey = self.compute_mean_level(im_array, x_coords, y_coords, P=self.P)

        # Step 4a:   Compute array of differences for each
        #           grid point vis-a-vis each neighbor
        diff_mat = self.compute_differentials(avg_grey, diagonal_neighbors=self.diagonal_neighbors)

        # Step 4b: Bin differences to only 2n+1 values
        self.normalize_and_threshold(diff_mat, identical_tolerance=self.identical_tolerance, n_levels=self.n_levels)

        # Step 5: Flatten array and return signature
        return np.ravel(diff_mat).astype("int8")

    @staticmethod
    def preprocess_image(
        image_or_path: ImageInput,
        bytestream: bool = False,
        handle_mpo: bool = False,
    ) -> np.ndarray:
        """Loads an image and converts to greyscale.

        Corresponds to 'step 1' in Goldberg's paper

        Args:
            image_or_path (string or numpy.ndarray): image path, or image array
            bytestream (Optional[boolean]): will the image be passed as raw bytes?
                That is, is the 'path_or_image' argument an in-memory image?
                (default False)
            handle_mpo (Optional[boolean]): try to compute a signature for steroscopic
                images by extracting the first image of the set (default False)

        Returns:
            Array of floats corresponding to greyscale level at each pixel

        Examples:
            >>> gis.preprocess_image('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            array([[ 0.26344431,  0.32423294,  0.30406745, ...,  0.35069725,
                     0.36499961,  0.36361569],
                   [ 0.29676627,  0.28640118,  0.34523255, ...,  0.3703051 ,
                     0.34931333,  0.31655686],
                   [ 0.35305216,  0.31858431,  0.36202   , ...,  0.40588196,
                     0.37284275,  0.30871373],
                   ...,
                   [ 0.05932863,  0.05540706,  0.05540706, ...,  0.01954745,
                     0.01954745,  0.01562588],
                   [ 0.0632502 ,  0.05540706,  0.05148549, ...,  0.01954745,
                     0.02346902,  0.01562588],
                   [ 0.06717176,  0.05540706,  0.05148549, ...,  0.02346902,
                     0.02739059,  0.01954745]])

        """
        if bytestream:
            if not isinstance(image_or_path, (bytes, bytearray, memoryview)):
                raise TypeError("bytestream=True requires raw image bytes")
            stream = bytes(image_or_path)
            imageio_error = None
            try:
                # imageio is the reference decoder used for files and URLs. Using
                # it for in-memory input too keeps greyscale, CMYK, and animated
                # rasters representation-independent.
                return _imread_single_image(BytesIO(stream))
            except _NonFiniteImageError:
                # Validation failure is not decoder failure: path and bytes
                # representations must reject non-finite pixels identically.
                raise
            except Exception as exc:
                # Some Pillow-supported formats are not recognized from a
                # BytesIO object. Fall back to Pillow before trying the SVG
                # converter so valid raster input is not rejected prematurely.
                imageio_error = exc

            # PIL decodes lazily; conversion also validates truncated data.
            pillow_decoded = _try_decode_pillow_rgb(BytesIO(stream))
            if pillow_decoded is not None:
                return pillow_decoded

            # could be an svg, attempt to convert
            svg_decoded = _try_decode_svg(stream)
            if svg_decoded is None:
                raise CorruptImageError() from imageio_error
            return svg_decoded

        if isinstance(image_or_path, (str, os.PathLike)):
            return _imread_single_image(image_or_path)

        if isinstance(image_or_path, (bytes, bytearray, memoryview)):
            return _imread_single_image(os.fsdecode(bytes(image_or_path)))

        # runtime dispatch for untyped callers; statically already narrowed
        if isinstance(image_or_path, np.ndarray):  # pyright: ignore[reportUnnecessaryIsInstance]
            if image_or_path.size == 0:
                raise ValueError("image array must be non-empty")
            if image_or_path.ndim == 2:
                return _require_finite_image(img_as_float(image_or_path))
            if image_or_path.ndim == 3 and image_or_path.shape[-1] == 1:
                return _require_finite_image(img_as_float(image_or_path[..., 0]))
            if image_or_path.ndim == 3 and image_or_path.shape[-1] == 2:
                return _require_finite_image(_gray_alpha_to_gray(image_or_path))
            if image_or_path.ndim == 3 and image_or_path.shape[-1] == 4:
                return _require_finite_image(rgb2gray(rgba2rgb(image_or_path)))
            return _require_finite_image(rgb2gray(image_or_path))

        raise TypeError("Path or image required.")

    @staticmethod
    def crop_image(image: np.ndarray, lower_percentile: int = 5, upper_percentile: int = 95, fix_ratio: bool = False) -> list[tuple[int, int]]:
        """Crops an image, removing featureless border regions.

        Corresponds to the first part of 'step 2' in Goldberg's paper

        Args:
            image (numpy.ndarray): n x m array of floats -- the greyscale image. Typically, the
                output of preprocess_image
            lower_percentile (Optional[int]): crop image by percentage of difference (default 5)
            upper_percentile (Optional[int]): as lower_percentile (default 95)
            fix_ratio (Optional[boolean]): use the larger ratio for both directions. This is useful
                for using the fast signature transforms on sparse but very similar images (e.g.
                renderings from fixed directions). Use with care -- only use if you can guarantee the
                incoming image is square (default False).

        Returns:
            A pair of tuples describing the 'window' of the image to use in analysis: [(top, bottom), (left, right)]

        Examples:
            >>> img = gis.preprocess_image('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            >>> gis.crop_image(img)
            [(36, 684), (24, 452)]

        """
        # row-wise differences
        rw = np.cumsum(np.sum(np.abs(np.diff(image, axis=1)), axis=1))
        # column-wise differences
        cw = np.cumsum(np.sum(np.abs(np.diff(image, axis=0)), axis=0))
        _require_finite_image(rw)
        _require_finite_image(cw)

        # compute percentiles
        upper_column_limit = np.searchsorted(cw, np.percentile(cw, upper_percentile), side="left")
        lower_column_limit = np.searchsorted(cw, np.percentile(cw, lower_percentile), side="right")
        upper_row_limit = np.searchsorted(rw, np.percentile(rw, upper_percentile), side="left")
        lower_row_limit = np.searchsorted(rw, np.percentile(rw, lower_percentile), side="right")

        # if image is nearly featureless, use default region
        if lower_row_limit >= upper_row_limit:
            lower_row_limit = int(lower_percentile / 100.0 * image.shape[0])
            upper_row_limit = int(upper_percentile / 100.0 * image.shape[0])
        if lower_column_limit >= upper_column_limit:
            lower_column_limit = int(lower_percentile / 100.0 * image.shape[1])
            upper_column_limit = int(upper_percentile / 100.0 * image.shape[1])

        # searchsorted returns np.intp; normalize to plain ints
        lower_row_limit = int(lower_row_limit)
        upper_row_limit = int(upper_row_limit)
        lower_column_limit = int(lower_column_limit)
        upper_column_limit = int(upper_column_limit)

        # if fix_ratio, return both limits as the larger range
        if fix_ratio:
            if (upper_row_limit - lower_row_limit) > (upper_column_limit - lower_column_limit):
                return [(lower_row_limit, upper_row_limit), (lower_row_limit, upper_row_limit)]
            else:
                return [(lower_column_limit, upper_column_limit), (lower_column_limit, upper_column_limit)]

        # otherwise, proceed as normal
        return [(lower_row_limit, upper_row_limit), (lower_column_limit, upper_column_limit)]

    @staticmethod
    def compute_grid_points(image: np.ndarray, n: int = 9, window: list[tuple[int, int]] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Computes grid points for image analysis.

        Corresponds to the second part of 'step 2' in the paper

        Args:
            image (numpy.ndarray): n x m array of floats -- the greyscale image. Typically,
                the output of preprocess_image
            n (Optional[int]): number of gridpoints in each direction (default 9)
            window (Optional[List[Tuple[int]]]): limiting coordinates [(t, b), (l, r)], typically the
                output of (default None)

        Returns:
            tuple of arrays indicating the vertical and horizontal locations of the grid points

        Examples:
            >>> img = gis.preprocess_image('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            >>> window = gis.crop_image(img)
            >>> gis.compute_grid_points(img, window=window)
            (array([100, 165, 230, 295, 360, 424, 489, 554, 619]),
             array([ 66, 109, 152, 195, 238, 280, 323, 366, 409]))

        """
        # if no limits are provided, use the entire image
        if window is None:
            window = [(0, image.shape[0]), (0, image.shape[1])]

        x_coords = np.linspace(window[0][0], window[0][1], n + 2, dtype=int)[1:-1]
        y_coords = np.linspace(window[1][0], window[1][1], n + 2, dtype=int)[1:-1]

        return x_coords, y_coords  # return pairs

    @staticmethod
    def compute_mean_level(image: np.ndarray, x_coords: np.ndarray, y_coords: np.ndarray, P: float | None = None) -> np.ndarray:
        """Computes array of greyness means.

        Corresponds to 'step 3'

        Args:
            image (numpy.ndarray): n x m array of floats -- the greyscale image. Typically,
                the output of preprocess_image
            x_coords (numpy.ndarray): array of row numbers
            y_coords (numpy.ndarray): array of column numbers
            P (Optional[int]): size of boxes in pixels (default None)

        Returns:
            an N x N array of average greyscale around the gridpoint, where N is the
                number of grid points

        Examples:
            >>> img = gis.preprocess_image('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            >>> window = gis.crop_image(img)
            >>> grid = gis.compute_grid_points(img, window=window)
            >>> gis.compute_mean_level(img, grid[0], grid[1])
            array([[ 0.62746325,  0.62563642,  0.62348078,  0.50651686,  0.37438874,
                     0.0644063 ,  0.55968952,  0.59356148,  0.60473832],
                   [ 0.35337797,  0.50272543,  0.27711346,  0.42384226,  0.39006181,
                     0.16773968,  0.10471924,  0.33647144,  0.62902124],
                   [ 0.20307514,  0.19021892,  0.12435402,  0.44990121,  0.38527996,
                     0.08339507,  0.05530059,  0.18469107,  0.21125228],
                   [ 0.25727387,  0.1669419 ,  0.08964046,  0.1372754 ,  0.48529236,
                     0.39894004,  0.10387907,  0.11282135,  0.30014612],
                   [ 0.23447867,  0.15702549,  0.25232943,  0.75172715,  0.79488688,
                     0.4943538 ,  0.29645163,  0.10714578,  0.0629376 ],
                   [ 0.22167555,  0.04839472,  0.10125833,  0.1550749 ,  0.14346914,
                     0.04713144,  0.10095568,  0.15349296,  0.04456733],
                   [ 0.09233709,  0.11210942,  0.05361996,  0.07066566,  0.04191625,
                     0.03548839,  0.03420656,  0.05025029,  0.03519956],
                   [ 0.19226873,  0.20647194,  0.62972106,  0.45514529,  0.05620413,
                     0.03383168,  0.03413588,  0.04741828,  0.02987698],
                   [ 0.05799523,  0.23310153,  0.43719717,  0.27666873,  0.25106573,
                     0.11094163,  0.10180622,  0.04633349,  0.02704855]])

        """
        p = P if P is not None else max(2.0, int(0.5 + min(image.shape) / 20.0))  # per the paper

        avg_grey = np.zeros((x_coords.shape[0], y_coords.shape[0]))

        for i, x in enumerate(x_coords):  # not the fastest implementation
            lower_x_lim = int(max([x - p / 2, 0]))
            upper_x_lim = int(min([lower_x_lim + p, image.shape[0]]))
            for j, y in enumerate(y_coords):
                lower_y_lim = int(max([y - p / 2, 0]))
                upper_y_lim = int(min([lower_y_lim + p, image.shape[1]]))

                with np.errstate(over="ignore", invalid="ignore"):
                    avg_grey[i, j] = np.mean(image[lower_x_lim:upper_x_lim, lower_y_lim:upper_y_lim])  # no smoothing here as in the paper

        return _require_finite_image(avg_grey)

    @staticmethod
    def compute_differentials(grey_level_matrix: np.ndarray, diagonal_neighbors: bool = True) -> np.ndarray:
        """Computes differences in greylevels for neighboring grid points.

        First part of 'step 4' in the paper.

        Returns n x n x 8 rank 3 array for an n x n grid (if diagonal_neighbors == True)

        The n x nth coordinate corresponds to a grid point.  The eight values are
        the differences between neighboring grid points, in this order:

        upper left
        upper
        upper right
        left
        right
        lower left
        lower
        lower right

        Args:
            grey_level_matrix (numpy.ndarray): grid of values sampled from image
            diagonal_neighbors (Optional[boolean]): whether or not to use diagonal
                neighbors (default True)

        Returns:
            a n x n x 8 rank 3 numpy array for an n x n grid (if diagonal_neighbors == True)

        Examples:
            >>> img = gis.preprocess_image('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            >>> window = gis.crop_image(img)
            >>> grid = gis.compute_grid_points(img, window=window)
            >>> grey_levels = gis.compute_mean_level(img, grid[0], grid[1])
            >>> gis.compute_differentials(grey_levels)
            array([[[  0.00000000e+00,   0.00000000e+00,   0.00000000e+00,
                       0.00000000e+00,   1.82683143e-03,  -0.00000000e+00,
                       2.74085276e-01,   1.24737821e-01],
                    [  0.00000000e+00,   0.00000000e+00,   0.00000000e+00,
                      -1.82683143e-03,   2.15563930e-03,   2.72258444e-01,
                       1.22910990e-01,   3.48522956e-01],
                    [  0.00000000e+00,   0.00000000e+00,   0.00000000e+00,
                      -2.15563930e-03,   1.16963917e-01,   1.20755351e-01,
                       3.46367317e-01,   1.99638513e-01],
                    [  0.00000000e+00,   0.00000000e+00,   0.00000000e+00,
                      -1.16963917e-01,   1.32128118e-01,   2.29403399e-01,
                       8.26745956e-02,   1.16455050e-01],
                    ...

        """
        right_neighbors = -np.concatenate((np.diff(grey_level_matrix), np.zeros(grey_level_matrix.shape[0]).reshape((grey_level_matrix.shape[0], 1))), axis=1)
        left_neighbors = -np.concatenate((right_neighbors[:, -1:], right_neighbors[:, :-1]), axis=1)

        down_neighbors = -np.concatenate((np.diff(grey_level_matrix, axis=0), np.zeros(grey_level_matrix.shape[1]).reshape((1, grey_level_matrix.shape[1]))))

        up_neighbors = -np.concatenate((down_neighbors[-1:], down_neighbors[:-1]))

        if diagonal_neighbors:
            # this implementation will only work for a square (m x m) grid
            diagonals = np.arange(-grey_level_matrix.shape[0] + 1, grey_level_matrix.shape[0])

            upper_left_neighbors = _diagonal_differences(grey_level_matrix, diagonals)
            lower_right_neighbors = -np.pad(upper_left_neighbors[1:, 1:], (0, 1), mode="constant")

            # flip for anti-diagonal differences
            flipped_upper_right = _diagonal_differences(np.fliplr(grey_level_matrix), diagonals)
            flipped_lower_left = -np.pad(flipped_upper_right[1:, 1:], (0, 1), mode="constant")

            return _require_finite_image(
                np.dstack([
                    upper_left_neighbors,
                    up_neighbors,
                    np.fliplr(flipped_upper_right),
                    left_neighbors,
                    right_neighbors,
                    np.fliplr(flipped_lower_left),
                    down_neighbors,
                    lower_right_neighbors,
                ])
            )

        return _require_finite_image(np.dstack([up_neighbors, left_neighbors, right_neighbors, down_neighbors]))

    @staticmethod
    def normalize_and_threshold(difference_array: np.ndarray, identical_tolerance: float = 2 / 255.0, n_levels: int = 2) -> None:
        """Normalizes difference matrix in place.

        'Step 4' of the paper.  The flattened version of this array is the image signature.

        Args:
            difference_array (numpy.ndarray): n x n x l array, where l are the differences between
                the grid point and its neighbors. Typically the output of compute_differentials
            identical_tolerance (Optional[float]): maximum amount two gray values can differ and
                still be considered equivalent (default 2/255)
            n_levels (Optional[int]): bin differences into 2 n + 1 bins (e.g. n_levels=2 -> [-2, -1,
                0, 1, 2])

        Examples:
            >>> img = gis.preprocess_image('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            >>> window = gis.crop_image(img)
            >>> grid = gis.compute_grid_points(img, window=window)
            >>> grey_levels = gis.compute_mean_level(img, grid[0], grid[1])
            >>> m = gis.compute_differentials(grey_levels)
            >>> m
            array([[[ 0.,  0.,  0.,  0.,  0.,  0.,  2.,  2.],
                    [ 0.,  0.,  0.,  0.,  0.,  2.,  2.,  2.],
                    [ 0.,  0.,  0.,  0.,  2.,  2.,  2.,  2.],
                    [ 0.,  0.,  0., -2.,  2.,  2.,  1.,  2.],
                    [ 0.,  0.,  0., -2.,  2., -1., -1.,  2.],
                    [ 0.,  0.,  0., -2., -2., -2., -2., -1.],
                    [ 0.,  0.,  0.,  2., -1.,  2.,  2.,  2.],
                    [ 0.,  0.,  0.,  1., -1.,  2.,  2., -1.],
                    [ 0.,  0.,  0.,  1.,  0.,  2., -1.,  0.]],

                   [[ 0., -2., -2.,  0., -2.,  0.,  2.,  2.],
                    [-2., -2., -2.,  2.,  2.,  2.,  2.,  2.],
                    [-2., -2., -2., -2., -2.,  1.,  2., -2.],
                    [-2., -1.,  1.,  2.,  1.,  2., -1.,  1.],
                    [-2.,  1.,  2., -1.,  2., -1.,  0.,  2.],
                    ...

        """
        # set very close values as equivalent
        mask = np.abs(difference_array) < identical_tolerance
        difference_array[mask] = 0.0

        # if image is essentially featureless, exit here
        if np.all(mask):
            return None

        # bin so that size of bins on each side of zero are equivalent
        original_differences = difference_array.copy()
        positive_differences = original_differences[original_differences > 0.0]
        negative_differences = original_differences[original_differences < 0.0]

        positive_cutoffs = np.percentile(positive_differences, np.linspace(0, 100, n_levels + 1)) if positive_differences.size else None
        negative_cutoffs = np.percentile(negative_differences, np.linspace(100, 0, n_levels + 1)) if negative_differences.size else None

        unbinned = np.ones(original_differences.shape, dtype=bool)

        if positive_cutoffs is not None:
            for level, interval in enumerate([positive_cutoffs[i : i + 2] for i in range(positive_cutoffs.shape[0] - 1)]):
                bin_mask = unbinned & (original_differences >= interval[0]) & (original_differences <= interval[1])
                difference_array[bin_mask] = level + 1
                unbinned[bin_mask] = False

        if negative_cutoffs is not None:
            for level, interval in enumerate([negative_cutoffs[i : i + 2] for i in range(negative_cutoffs.shape[0] - 1)]):
                bin_mask = unbinned & (original_differences <= interval[0]) & (original_differences >= interval[1])
                difference_array[bin_mask] = -(level + 1)
                unbinned[bin_mask] = False

        return None

    @staticmethod
    def normalized_distance(_a: np.ndarray, _b: np.ndarray) -> float:
        """Compute normalized distance between two points.

        Computes || b - a || / ( ||b|| + ||a||)

        Args:
            _a (numpy.ndarray): array of size m
            _b (numpy.ndarray): array of size m

        Returns:
            normalized distance between signatures (float)

        Examples:
            >>> a = gis.generate_signature('https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/687px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg')
            >>> b = gis.generate_signature('https://pixabay.com/static/uploads/photo/2012/11/28/08/56/mona-lisa-67506_960_720.jpg')
            >>> gis.normalized_distance(a, b)
            0.22095170140933634

        """
        b = _b.astype(int)
        a = _a.astype(int)
        norm_diff = np.linalg.norm(b - a)
        norm1 = np.linalg.norm(b)
        norm2 = np.linalg.norm(a)
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(norm_diff / (norm1 + norm2))
