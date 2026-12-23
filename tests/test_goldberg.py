import numpy as np
import pytest
from numpy import array_equal, ndarray

from image_match.goldberg import CorruptImageError, ImageSignature

from .helpers import TEST_IMG_URL as test_img_url


def test_load_from_url(requires_download):
    gis = ImageSignature()
    sig = gis.generate_signature(test_img_url)
    assert type(sig) is ndarray
    assert sig.shape == (648,)


def test_load_from_file():
    gis = ImageSignature()
    sig = gis.generate_signature("test.jpg")
    assert type(sig) is ndarray
    assert sig.shape == (648,)


def test_load_from_unicode_path():
    path = "test.jpg"
    gis = ImageSignature()
    sig = gis.generate_signature(path)
    assert type(sig) is ndarray
    assert sig.shape == (648,)


def test_load_from_stream():
    gis = ImageSignature()
    with open("test.jpg", "rb") as f:
        sig = gis.generate_signature(f.read(), bytestream=True)
        assert type(sig) is ndarray
        assert sig.shape == (648,)


def test_load_from_corrupt_stream():
    gis = ImageSignature()
    with pytest.raises(CorruptImageError):
        gis.generate_signature(b"corrupt", bytestream=True)


def test_all_inputs_same_sig(requires_download):
    gis = ImageSignature()
    sig1 = gis.generate_signature(test_img_url)
    sig2 = gis.generate_signature("test_url.jpg")
    with open("test_url.jpg", "rb") as f:
        sig3 = gis.generate_signature(f.read(), bytestream=True)

    assert array_equal(sig1, sig2)
    assert array_equal(sig2, sig3)


def test_identity():
    gis = ImageSignature()
    sig = gis.generate_signature("test.jpg")
    dist = gis.normalized_distance(sig, sig)
    assert dist == 0.0


def test_difference():
    gis = ImageSignature()
    sig1 = gis.generate_signature("test.jpg")
    sig2 = gis.generate_signature("test_diff.jpg")
    dist = gis.normalized_distance(sig1, sig2)
    assert dist == 0.42672771706789686


# --- constructor validation -------------------------------------------------


def test_init_validation():
    # anchored match= patterns: XX-wrapped or case-mutated messages must fail
    with pytest.raises(AssertionError, match=r"\Acrop_percentiles should be a two-value tuple, or None\Z"):
        ImageSignature(crop_percentiles=(5,))  # type: ignore[arg-type] # not a pair
    with pytest.raises(AssertionError, match=r"\ALower crop_percentiles limit should be > 0 \(-1 given\)\Z"):
        ImageSignature(crop_percentiles=(-1, 95))
    with pytest.raises(AssertionError, match=r"\AUpper crop_percentiles limit should be < 100 \(101 given\)\Z"):
        ImageSignature(crop_percentiles=(5, 101))
    with pytest.raises(AssertionError, match=r"\AUpper crop_percentile limit should be greater than lower limit\.\Z"):
        ImageSignature(crop_percentiles=(95, 5))  # lower >= upper
    with pytest.raises(AssertionError, match=r"\An should be an integer > 1\Z"):
        ImageSignature(n=1.5)  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match=r"\An should be greater than 1 \(1 given\)\Z"):
        ImageSignature(n=1)
    with pytest.raises(AssertionError, match=r"\AP should be an integer >= 1, or None\Z"):
        ImageSignature(P="x")  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match=r"\AP should be greater than 0 \(0 given\)\Z"):
        ImageSignature(P=0)
    with pytest.raises(AssertionError, match=r"\Adiagonal_neighbors should be boolean\Z"):
        ImageSignature(diagonal_neighbors=1)  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match=r"\Afix_ratio should be boolean\Z"):
        ImageSignature(fix_ratio=1)  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match=r"\Aidentical_tolerance should be a number between 1 and 0\Z"):
        ImageSignature(identical_tolerance="x")  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match=r"\Aidentical_tolerance should be greater than zero and less than one \(1\.5 given\)\Z"):
        ImageSignature(identical_tolerance=1.5)
    with pytest.raises(AssertionError, match=r"\An_levels should be an integer\Z"):
        ImageSignature(n_levels=1.5)  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match=r"\An_levels should be > 0 \(0 given\)\Z"):
        ImageSignature(n_levels=0)


def test_init_boundary_values_accepted():
    # exact-boundary inputs must be accepted (kills >=/> and <=/< mutants)
    ImageSignature(crop_percentiles=(0, 95))
    ImageSignature(crop_percentiles=(5, 100))
    ImageSignature(n=2)
    ImageSignature(P=1)  # P >= 1, not P > 1
    ImageSignature(P=5)
    ImageSignature(identical_tolerance=0.0)
    ImageSignature(identical_tolerance=1.0)
    ImageSignature(identical_tolerance=1)  # int accepted
    ImageSignature(n_levels=1)
    ImageSignature(crop_percentiles=None)
    # strictly-inverted range still rejected (kills < -> <= mutant)
    with pytest.raises(AssertionError):
        ImageSignature(crop_percentiles=(50, 50))


def test_init_attributes():
    gis = ImageSignature(n=3, P=5, diagonal_neighbors=False, fix_ratio=True)
    assert gis.P == 5
    assert gis.fix_ratio is True
    assert gis.sig_length == 9 * 4  # n^2 * 4 neighbors
    assert ImageSignature().sig_length == 648
    assert ImageSignature(n=3).sig_length == 9 * 8
    assert ImageSignature().handle_mpo is True


def test_init_crop_percentiles_attribute():
    gis = ImageSignature(crop_percentiles=(10, 80))
    assert gis.crop_percentiles == (10, 80)
    assert gis.lower_percentile == 10
    assert gis.upper_percentile == 80


def test_init_crop_percentiles_none():
    gis = ImageSignature(crop_percentiles=None)
    assert gis.lower_percentile == 0
    assert gis.upper_percentile == 100
    # no-crop path through generate_signature -> compute_grid_points(window=None)
    sig = gis.generate_signature("test.jpg")
    assert sig.shape == (648,)


# --- preprocess_image input types -------------------------------------------


def test_preprocess_pathlike():
    from pathlib import Path

    arr = ImageSignature.preprocess_image(Path("test.jpg"))
    assert arr.ndim == 2


def test_preprocess_bytes_path():
    # bytes input without bytestream -> treated as a bytes-encoded path
    arr = ImageSignature.preprocess_image(b"test.jpg")
    assert arr.ndim == 2


def test_preprocess_ndarray_color_and_gray():
    import numpy as np
    from PIL import Image

    color = np.array(Image.open("test.jpg").convert("RGB"))
    gray = ImageSignature.preprocess_image(color)
    assert gray.ndim == 2

    primary = np.zeros((1, 3, 3), dtype=np.uint8)
    primary[0, 0] = [255, 0, 0]
    primary[0, 1] = [0, 255, 0]
    primary[0, 2] = [0, 0, 255]
    assert np.allclose(ImageSignature.preprocess_image(primary)[0], [0.2125, 0.7154, 0.0721], atol=1e-4)

    # already-grayscale ndarray is returned as-is
    back = ImageSignature.preprocess_image(gray)
    assert back.shape == gray.shape


def test_preprocess_ndarray_integer_grayscale_is_normalized():
    import numpy as np

    arr = np.full((8, 8), 255, dtype=np.uint8)
    gray = ImageSignature.preprocess_image(arr)
    assert gray.shape == arr.shape
    assert gray.dtype.kind == "f"
    assert gray.max() == 1.0


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1)])
def test_preprocess_ndarray_tiny_shapes_stay_two_dimensional(shape):
    """One-pixel-wide or one-pixel-high grayscale arrays are valid images."""
    import numpy as np

    arr = ImageSignature.preprocess_image(np.arange(shape[0] * shape[1], dtype=np.uint8).reshape(shape) + 1)
    assert arr.ndim == 2
    assert arr.shape == shape


def test_normalize_decoded_image_rejects_empty_and_accepts_single_pixel():
    """Decoder normalization rejects empty frames but not valid 1x1 rasters."""
    import numpy as np

    from image_match.goldberg import _normalize_decoded_image

    assert _normalize_decoded_image(np.ones((1, 1), dtype=np.uint8)).shape == (1, 1)
    with pytest.raises(CorruptImageError):
        _normalize_decoded_image(np.zeros((0, 0)))
    with pytest.raises(CorruptImageError):
        _normalize_decoded_image(np.zeros((0, 5, 3)))


def test_preprocess_ndarray_narrow_grayscale_stays_two_dimensional():
    import numpy as np

    arr = np.zeros((5, 3), dtype=np.uint8)
    gray = ImageSignature.preprocess_image(arr)
    assert gray.shape == arr.shape


def test_preprocess_ndarray_rgba_and_singleton_channel():
    import numpy as np

    rgba = np.zeros((5, 6, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 3] = 255
    rgb_gray = ImageSignature.preprocess_image(rgba[..., :3])
    rgba_gray = ImageSignature.preprocess_image(rgba)
    assert rgba_gray.shape == (5, 6)
    assert np.array_equal(rgba_gray, rgb_gray)

    one_channel = np.full((5, 6, 1), 255, dtype=np.uint8)
    assert ImageSignature.preprocess_image(one_channel).shape == (5, 6)


def test_preprocess_bytes_like_filesystem_paths():
    """Bytes-like path identifiers follow the same path contract as bytes."""
    import numpy as np

    expected = ImageSignature.preprocess_image(b"test.jpg")
    for value in (bytearray(b"test.jpg"), memoryview(b"test.jpg")):
        assert np.array_equal(ImageSignature.preprocess_image(value), expected)


def test_preprocess_invalid_type():
    with pytest.raises(TypeError, match=r"\APath or image required\.\Z"):
        ImageSignature.preprocess_image(12345)  # type: ignore[arg-type]


def test_preprocess_bytestream_rgba_converted():
    """Non-RGB modes must be converted - a convert(None) mutant keeps the
    alpha channel and rgb2gray would blow up on a 4-channel array."""
    import io

    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 4), dtype=np.uint8)).save(buf, format="PNG")
    arr = ImageSignature.preprocess_image(buf.getvalue(), bytestream=True)
    assert arr.ndim == 2


def test_preprocess_bytes_path_converts_to_gray(tmp_path):
    """bytes-as-path input: convert('RGB') -> rgb2gray must yield 2D."""
    import numpy as np
    from PIL import Image

    png = tmp_path / "rgba.png"
    Image.fromarray(np.zeros((8, 8, 4), dtype=np.uint8)).save(png)
    arr = ImageSignature.preprocess_image(bytes(png))
    assert arr.ndim == 2


def test_preprocess_mpo_uses_first_frame(tmp_path):
    """Stereoscopic MPO input is decoded from its first frame."""
    from PIL import Image

    path = tmp_path / "stereo.mpo"
    first = Image.new("RGB", (12, 12), (255, 0, 0))
    second = Image.new("RGB", (12, 12), (0, 255, 0))
    first.save(path, format="MPO", save_all=True, append_images=[second])

    for arr in (
        ImageSignature.preprocess_image(str(path)),
        ImageSignature.preprocess_image(path.read_bytes(), bytestream=True),
    ):
        assert arr.shape == (12, 12)
        # red luminance is ~0.21; the green second frame would be ~0.72
        assert arr.mean() < 0.4


def test_preprocess_grayscale_path_and_bytes_are_identical(tmp_path):
    """The same encoded image must not depend on its input representation."""
    import numpy as np
    from PIL import Image

    path = tmp_path / "gray.png"
    Image.fromarray(np.arange(240, dtype=np.uint8).reshape(12, 20), mode="L").save(path)

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert from_path.dtype.kind == "f"
    assert np.array_equal(from_path, from_bytes)


def test_preprocess_cmyk_path_and_bytes_are_identical(tmp_path):
    """CMYK JPEGs must use the same decoder path for files and bytes."""
    import numpy as np
    from PIL import Image

    path = tmp_path / "cmyk.jpg"
    data = np.arange(12 * 20 * 4, dtype=np.uint8).reshape(12, 20, 4)
    Image.fromarray(data, mode="CMYK").save(path)

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert np.array_equal(from_path, from_bytes)


def test_preprocess_grayscale_alpha_is_composited_consistently(tmp_path):
    """Two-channel LA input is greyscale plus alpha, not a frame axis."""
    from PIL import Image

    data = np.zeros((8, 9, 2), dtype=np.uint8)
    data[..., 0] = 40
    data[..., 1] = np.linspace(0, 255, 9, dtype=np.uint8)
    path = tmp_path / "la.png"
    Image.fromarray(data, mode="LA").save(path)

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)
    from_array = ImageSignature.preprocess_image(data)

    grey = 40 / 255.0
    alpha = data[..., 1] / 255.0
    expected = (1.0 - alpha) + alpha * grey
    assert from_path.shape == (8, 9)
    assert np.array_equal(from_path, from_bytes)
    assert np.array_equal(from_array, from_path)
    assert np.allclose(from_path, expected)


def test_preprocess_rgba_ndarray_matches_decoded_rgba_file(tmp_path):
    """Alpha must have the same compositing semantics for arrays and files."""
    from PIL import Image

    data = np.zeros((8, 8, 4), dtype=np.uint8)
    data[..., 3] = 0  # transparent black composites to the white background
    data[0, 0] = [255, 0, 0, 128]  # semi-transparent red must not become CMYK ink
    path = tmp_path / "transparent.png"
    Image.fromarray(data, mode="RGBA").save(path)

    from_array = ImageSignature.preprocess_image(data)
    from_file = ImageSignature.preprocess_image(str(path))

    assert np.array_equal(from_array, from_file)
    assert np.allclose(from_array[1:, 1:], 1.0)
    assert np.allclose(from_array[0, 0], 0.604706, atol=1e-4)


def test_preprocess_cmyk_jpeg_uses_cmyk_color_conversion(tmp_path):
    """The fourth CMYK channel is black ink, not an alpha channel."""
    from PIL import Image
    from skimage.color import rgb2gray

    path = tmp_path / "cmyk.jpg"
    data = np.arange(12 * 20 * 4, dtype=np.uint8).reshape(12, 20, 4)
    Image.fromarray(data, mode="CMYK").save(path)

    expected = rgb2gray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    assert np.array_equal(ImageSignature.preprocess_image(str(path)), expected)
    assert np.array_equal(ImageSignature.preprocess_image(path.read_bytes(), bytestream=True), expected)


def test_preprocess_palette_tiff_applies_colormap(tmp_path):
    """Palette TIFF sample values are colormap indexes, not grey levels."""
    from PIL import Image
    from skimage.color import rgb2gray

    path = tmp_path / "palette.tif"
    indexes = np.arange(12 * 13, dtype=np.uint8).reshape(12, 13)
    image = Image.fromarray(indexes, mode="P")
    image.putpalette([(255 - i) % 256 for i in range(256 * 3)])
    image.save(path)

    expected = rgb2gray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert np.array_equal(from_path, expected)
    assert np.array_equal(from_bytes, expected)


def test_scale_packed_integer_samples_uses_bit_depth_not_storage_dtype():
    from image_match.goldberg import _scale_packed_integer_samples

    scaled = _scale_packed_integer_samples(np.array([0, 5, 15], dtype=np.uint8), 4)
    assert np.allclose(scaled, [0.0, 1 / 3, 1.0])
    assert scaled.dtype == np.float64

    full_depth = np.array([0, 255], dtype=np.uint8)
    assert _scale_packed_integer_samples(full_depth, 8) is full_depth


def test_cmyk_to_rgb_matches_pillow_for_varied_integer_values():
    """The integer CMYK conversion is exactly Pillow-compatible, including rounding."""
    from PIL import Image

    from image_match.goldberg import _cmyk_to_rgb

    rng = np.random.default_rng(0)
    cmyk = rng.integers(0, 256, (20, 20, 4), dtype=np.uint8)
    expected = np.asarray(Image.fromarray(cmyk, "CMYK").convert("RGB"))
    assert np.array_equal(_cmyk_to_rgb(cmyk), expected)


def test_select_tiff_color_channels_uses_declared_alpha_position():
    from tifffile import EXTRASAMPLE

    from image_match.goldberg import _select_tiff_color_channels

    data = np.arange(6, dtype=np.uint8).reshape(1, 1, 6)
    selected, premultiplied = _select_tiff_color_channels(data, 3, (EXTRASAMPLE.UNSPECIFIED, EXTRASAMPLE.UNASSALPHA))
    assert selected.tolist() == [[[0, 1, 2, 4]]]
    assert premultiplied is False

    selected, premultiplied = _select_tiff_color_channels(data, 3, (EXTRASAMPLE.UNSPECIFIED, EXTRASAMPLE.ASSOCALPHA))
    assert selected.tolist() == [[[0, 1, 2, 4]]]
    assert premultiplied is True

    selected, premultiplied = _select_tiff_color_channels(data, 3, (EXTRASAMPLE.UNSPECIFIED, EXTRASAMPLE.UNSPECIFIED))
    assert selected.tolist() == [[[0, 1, 2]]]
    assert premultiplied is False


def test_invert_sample_intensity_signed_integer_extremes_do_not_overflow():
    from image_match.goldberg import _invert_sample_intensity

    samples = np.array([[-32768, 0, 32767]], dtype=np.int16)
    assert _invert_sample_intensity(samples).tolist() == [[32767, -1, -32768]]


@pytest.mark.parametrize(
    ("kwargs", "magic"),
    [
        ({"byteorder": ">"}, b"MM\x00*"),
        ({"bigtiff": True}, b"II+\x00"),
    ],
)
def test_preprocess_big_endian_and_bigtiff_use_tiff_decoder(tmp_path, kwargs, magic):
    """All TIFF container variants must use the same metadata-aware decoder."""
    import tifffile

    path = tmp_path / "variant.tif"
    data = np.linspace(0, 255, 12 * 20, dtype=np.uint8).reshape(12, 20)
    tifffile.imwrite(path, data, metadata=None, **kwargs)

    assert path.read_bytes()[:4] == magic
    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)
    assert np.array_equal(from_path, from_bytes)
    assert np.allclose(from_path[0, :3], [0.0, 1 / 255, 2 / 255])


def test_preprocess_rgb_tiff_ignores_unspecified_extra_sample(tmp_path):
    """A fourth RGB sample is not alpha unless EXTRASAMPLE declares it as alpha."""
    import tifffile

    data = np.zeros((8, 8, 4), dtype=np.uint8)
    data[..., 0] = 255
    data[..., 3] = 0  # unspecified extra data, not transparency
    path = tmp_path / "rgb-extra.tif"
    tifffile.imwrite(path, data, photometric="rgb", extrasamples=["unspecified"], metadata=None)

    for actual in (ImageSignature.preprocess_image(str(path)), ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)):
        assert np.allclose(actual, 0.2125, atol=1e-4)


def test_preprocess_grayscale_tiff_ignores_unspecified_extra_sample(tmp_path):
    """A second grayscale sample is not alpha unless EXTRASAMPLE declares it."""
    import tifffile

    data = np.zeros((8, 8, 2), dtype=np.uint8)
    data[..., 0] = 128
    data[..., 1] = 0  # unspecified extra data, not transparency
    path = tmp_path / "gray-extra.tif"
    tifffile.imwrite(path, data, photometric="minisblack", extrasamples=["unspecified"], metadata=None)

    expected = 128 / 255
    for actual in (ImageSignature.preprocess_image(str(path)), ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)):
        assert np.allclose(actual, expected)


def test_preprocess_associated_alpha_tiff_does_not_composite_twice(tmp_path):
    """Premultiplied alpha is composited over white without another alpha multiply."""
    import tifffile

    alpha = 0.5
    data = np.zeros((8, 8, 4), dtype=np.uint8)
    data[..., 0] = 128  # premultiplied red for an opaque red source
    data[..., 3] = round(alpha * 255)
    path = tmp_path / "associated-alpha.tif"
    tifffile.imwrite(path, data, photometric="rgb", extrasamples=["assocalpha"], metadata=None)

    actual = ImageSignature.preprocess_image(str(path))
    stored_alpha = data[0, 0, 3] / 255
    expected_rgb = np.array([data[0, 0, 0] / 255 + (1 - stored_alpha), 1 - stored_alpha, 1 - stored_alpha])
    expected = float(np.dot(expected_rgb, [0.2125, 0.7154, 0.0721]))
    assert np.allclose(actual, expected, atol=2e-3)


def test_preprocess_cielab_tiff_uses_color_space_conversion(tmp_path):
    """Non-RGB TIFF photometric encodings must not be mistaken for RGB."""
    import tifffile

    data = np.zeros((8, 8, 3), dtype=np.uint8)
    data[..., 0] = 128  # neutral CIE L* sample with zero chroma
    path = tmp_path / "cielab.tif"
    tifffile.imwrite(path, data, photometric="cielab", metadata=None)

    expected = 119 / 255  # Pillow's CIE L*a*b* to sRGB conversion
    for actual in (ImageSignature.preprocess_image(str(path)), ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)):
        assert np.allclose(actual, expected, atol=1 / 255)


def test_preprocess_miniswhite_tiff_inverts_gray_levels(tmp_path):
    """TIFF photometric MINISWHITE stores zero as white, not black."""
    import tifffile
    from PIL import Image
    from skimage.util import img_as_float

    path = tmp_path / "miniswhite.tif"
    data = np.linspace(0, 255, 12 * 13, dtype=np.uint8).reshape(12, 13)
    tifffile.imwrite(path, data, photometric="miniswhite", metadata=None)

    expected = img_as_float(np.asarray(Image.open(path)))
    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert np.array_equal(from_path, expected)
    assert np.array_equal(from_bytes, expected)
    assert from_path[0, 0] == 1.0


def test_preprocess_cmyk_tiff_uses_cmyk_color_conversion(tmp_path):
    """A separated TIFF's fourth channel is black ink, not alpha."""
    import tifffile
    from PIL import Image
    from skimage.color import rgb2gray

    path = tmp_path / "cmyk.tif"
    data = np.arange(12 * 20 * 4, dtype=np.uint8).reshape(12, 20, 4)
    tifffile.imwrite(path, data, photometric="separated")

    expected = rgb2gray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert np.array_equal(from_path, expected)
    assert np.array_equal(from_bytes, expected)


def test_preprocess_cmyk_tiff_ignores_unspecified_extra_samples(tmp_path):
    """Extra unspecified TIFF samples must not be mistaken for frame axes."""
    import tifffile
    from PIL import Image
    from skimage.color import rgb2gray

    path = tmp_path / "cmyk-extra.tif"
    data = np.arange(12 * 20 * 5, dtype=np.uint8).reshape(12, 20, 5)
    tifffile.imwrite(path, data, photometric="separated", metadata=None)

    expected = rgb2gray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert from_path.shape == (12, 20)
    assert np.array_equal(from_path, expected)
    assert np.array_equal(from_bytes, expected)


def test_preprocess_planar_separate_tiff_uses_sample_axis(tmp_path):
    """Planar-separated TIFFs store channels as leading planes, not frames."""
    import tifffile
    from PIL import Image
    from skimage.color import rgb2gray

    path = tmp_path / "planar-cmyk.tif"
    planes = np.arange(4 * 12 * 20, dtype=np.uint8).reshape(4, 12, 20)
    tifffile.imwrite(path, planes, photometric="separated", planarconfig="separate")

    expected = rgb2gray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert np.array_equal(from_path, expected)
    assert np.array_equal(from_bytes, expected)


def test_preprocess_http_url_uses_same_format_decoders_as_bytes(tmp_path):
    """HTTP input must not lose TIFF/JPEG format information during download."""
    import functools
    import http.server
    import threading

    import imageio.v3 as iio
    from PIL import Image

    cmyk_data = np.arange(12 * 20 * 4, dtype=np.uint8).reshape(12, 20, 4)
    Image.fromarray(cmyk_data, mode="CMYK").save(tmp_path / "cmyk.jpg")
    signed = np.arange(12 * 13, dtype=np.int16).reshape(12, 13) - 100
    iio.imwrite(tmp_path / "signed.tif", signed)
    (tmp_path / "signed").write_bytes((tmp_path / "signed.tif").read_bytes())

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=tmp_path)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        for name in ("cmyk.jpg", "signed"):
            data = (tmp_path / name).read_bytes()
            from_url = ImageSignature.preprocess_image(f"http://127.0.0.1:{port}/{name}")
            from_bytes = ImageSignature.preprocess_image(data, bytestream=True)
            assert np.array_equal(from_url, from_bytes)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_preprocess_multipage_grayscale_tiff_uses_first_frame_consistently(tmp_path):
    """Greyscale multi-page TIFFs must not depend on decoder plugin selection."""
    import imageio.v3 as iio

    path = tmp_path / "multipage.tif"
    first = np.zeros((12, 13), dtype=np.uint8)
    second = np.full((12, 13), 255, dtype=np.uint8)
    iio.imwrite(path, np.stack([first, second]))

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert from_path.shape == (12, 13)
    assert np.array_equal(from_path, from_bytes)
    assert from_path.mean() == 0.0


def test_preprocess_signed_integer_tiff_path_and_bytes_are_identical(tmp_path):
    """Signed TIFF samples must use the same decoder and numeric scaling."""
    import imageio.v3 as iio

    path = tmp_path / "signed.tif"
    iio.imwrite(path, np.arange(12 * 13, dtype=np.int16).reshape(12, 13) - 100)

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert np.array_equal(from_path, from_bytes)


def test_preprocess_animated_gif_uses_first_frame_consistently(tmp_path):
    """Animated raster input must not collapse into a featureless signature."""
    import numpy as np
    from PIL import Image

    path = tmp_path / "animated.gif"
    first = Image.new("RGB", (12, 12), (255, 0, 0))
    second = Image.new("RGB", (12, 12), (0, 255, 0))
    first.save(path, save_all=True, append_images=[second])

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)

    assert from_path.shape == (12, 12)
    assert np.array_equal(from_path, from_bytes)
    # red luminance is ~0.21; the green second frame would be ~0.72
    assert from_path.mean() < 0.4


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0), (0, 5, 3), (5, 0, 3), (0, 0, 3)])
def test_preprocess_rejects_empty_ndarray(shape):
    """A zero-sized ndarray is not an image and must fail before cropping."""
    import numpy as np

    with pytest.raises(ValueError, match="image array must be non-empty"):
        ImageSignature.preprocess_image(np.zeros(shape))


def test_preprocess_rejects_non_finite_float_tiff_consistently(tmp_path):
    """A NaN in a floating-point TIFF must not be hidden by the bytes fallback."""
    import tifffile

    path = tmp_path / "nan.tif"
    data = np.zeros((5, 5), dtype=np.float32)
    data[0, 0] = np.nan
    tifffile.imwrite(path, data, metadata=None)

    with pytest.raises(ValueError, match="finite"):
        ImageSignature.preprocess_image(str(path))
    with pytest.raises(ValueError, match="finite"):
        ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_preprocess_rejects_non_finite_ndarray(value):
    """Non-finite pixels must not be cast into undefined int8 signature values."""
    arr = np.full((20, 20), 0.5)
    arr[10, 10] = value

    with pytest.raises(ValueError, match="finite"):
        ImageSignature.preprocess_image(arr)


def test_generate_signature_rejects_float_range_that_overflows_intermediates():
    """Finite inputs must not silently produce undefined non-finite signature math."""
    image = np.full((30, 30), 1e308)

    with pytest.raises(ValueError, match="finite"):
        ImageSignature().generate_signature(image)


def test_n_levels_larger_than_int8_range_is_rejected():
    """Signature levels above 127 would wrap when cast to the documented int8 dtype."""
    with pytest.raises(AssertionError, match="n_levels"):
        ImageSignature(n_levels=128)


def test_preprocess_bytestream_requires_bytes():
    gis = ImageSignature()
    with pytest.raises(TypeError, match=r"\Abytestream=True requires raw image bytes\Z"):
        gis.generate_signature("test.jpg", bytestream=True)


def test_preprocess_four_bit_tiff_falls_back_to_pillow_consistently(tmp_path):
    """Packed sub-byte TIFFs do not require the optional imagecodecs dependency."""
    import base64

    encoded = (
        b"SUkqAAgAAAANAAABBAABAAAAGAAAAAEBBAABAAAAAQAAAAIBAwABAAAABAAAAAMBAwABAAAAAQAAAAYB"
        b"AwABAAAAAQAAABEBBAABAAAA0AAAABUBAwABAAAAAQAAABYBBAABAAAAAQAAABcBBAABAAAADAAAABoB"
        b"BQABAAAAqgAAABsBBQABAAAAsgAAACgBAwABAAAAAQAAADEBAgAMAAAAugAAAAAAAAABAAAAAQAAAAEA"
        b"AAABAAAAdGlmZmZpbGUucHkAAAAAAAAAAAAAAAFfg/ABX4PwAV+D8A=="
    )
    raw = base64.b64decode(encoded)
    path = tmp_path / "four-bit.tif"
    path.write_bytes(raw)

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(raw, bytestream=True)
    assert np.array_equal(from_path, from_bytes)
    assert np.allclose(from_path[0, :4], [0.0, 1 / 15, 5 / 15, 1.0])


def test_preprocess_truncated_path_raises_corrupt_image_error(tmp_path):
    """Corrupt files use the public decode error for path input as well as bytes."""
    path = tmp_path / "truncated.jpg"
    with open("test.jpg", "rb") as image_file:
        path.write_bytes(image_file.read()[:100])

    with pytest.raises(CorruptImageError):
        ImageSignature.preprocess_image(str(path))


def test_preprocess_truncated_stream():
    gis = ImageSignature()
    with open("test.jpg", "rb") as f:
        data = f.read()[:100]  # truncated jpeg
    with pytest.raises(CorruptImageError):
        gis.generate_signature(data, bytestream=True)


def test_preprocess_svg_stream():
    pytest.importorskip("cairosvg", reason="cairosvg not installed (install the 'extra' extra)")
    gis = ImageSignature()
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="red"/></svg>'
    sig = gis.generate_signature(svg, bytestream=True)
    assert sig.shape == (648,)


def test_preprocess_svg_path_matches_bytes(tmp_path):
    pytest.importorskip("cairosvg", reason="cairosvg not installed (install the 'extra' extra)")
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="red"/></svg>'
    path = tmp_path / "image.svg"
    path.write_bytes(svg)

    from_path = ImageSignature.preprocess_image(str(path))
    from_bytes = ImageSignature.preprocess_image(svg, bytestream=True)
    assert np.array_equal(from_path, from_bytes)
    assert np.allclose(from_path, 0.2125, atol=1e-4)


@pytest.mark.parametrize("fmt", ["PNG", "GIF"])
def test_preprocess_palette_transparency_is_composited_over_white(tmp_path, fmt):
    """Indexed transparency must not be mistaken for opaque palette color."""
    from PIL import Image

    indexes = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    image = Image.fromarray(indexes, "P")
    image.putpalette([255, 0, 0, 255, 0, 0] + [0] * (254 * 3))
    image.info["transparency"] = 0
    path = tmp_path / ("transparent." + fmt.lower())
    image.save(path, fmt)

    for actual in (ImageSignature.preprocess_image(str(path)), ImageSignature.preprocess_image(path.read_bytes(), bytestream=True)):
        assert actual[0, 0] == pytest.approx(1.0)
        assert actual[0, 1] == pytest.approx(0.2125, abs=1e-4)


def test_preprocess_svg_alpha_is_composited_over_white():
    pytest.importorskip("cairosvg", reason="cairosvg not installed (install the 'extra' extra)")

    def svg_bytes(opacity):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="red" fill-opacity="{opacity}"/></svg>'.encode()
        )

    transparent = ImageSignature.preprocess_image(svg_bytes(0), bytestream=True)
    semi_transparent = ImageSignature.preprocess_image(svg_bytes(0.5), bytestream=True)
    assert np.allclose(transparent, 1.0)
    assert np.allclose(semi_transparent[0, 0], 0.606, atol=0.01)


def test_preprocess_svg_memoryview_stream():
    pytest.importorskip("cairosvg", reason="cairosvg not installed (install the 'extra' extra)")
    gis = ImageSignature()
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="red"/></svg>'
    sig = gis.generate_signature(memoryview(svg), bytestream=True)
    assert sig.shape == (648,)


# --- crop / grid / threshold helpers ----------------------------------------


def test_crop_image_featureless_and_fix_ratio():
    import numpy as np

    # uniform image -> featureless -> default percentile region
    flat = np.zeros((50, 50))
    limits = ImageSignature.crop_image(flat)
    assert limits == [(2, 47), (2, 47)]

    # fix_ratio picks the larger range for both axes
    textured = np.tile(np.arange(50.0)[:, None], (1, 80))  # varies along x only
    limits = ImageSignature.crop_image(textured, fix_ratio=True)
    assert limits[0] == limits[1]

    # default fix_ratio=False must NOT force equal ranges
    limits = ImageSignature.crop_image(textured)
    assert limits[0] != limits[1]


def test_crop_image_nonsquare_pins():
    """Pin exact limits on a non-square image - kills shape[0]<->shape[1]
    swaps and percentile-scale mutants."""
    import numpy as np

    img = np.tile(np.arange(60.0)[None, :], (40, 1)) / 60.0
    assert ImageSignature.crop_image(img) == [(2, 38), (3, 57)]
    # fix_ratio picks the wider range for both axes
    assert ImageSignature.crop_image(img, fix_ratio=True) == [(3, 57), (3, 57)]


def test_crop_image_nonsquare_featureless():
    """Featureless non-square image: percentile fallback must use the right
    axis for rows vs columns (kills shape[0]<->shape[1] and 100->101 mutants)."""
    import numpy as np

    limits = ImageSignature.crop_image(np.zeros((40, 60)))
    # rows: int(5/100*40)=2, int(95/100*40)=38; cols: int(5/100*60)=3, int(95/100*60)=57
    assert limits == [(2, 38), (3, 57)]


def test_crop_image_degenerate_equal_limits():
    """A zero-width crop is invalid for a nearly featureless point impulse."""
    import numpy as np

    img = np.zeros((100, 100))
    img[50, 50] = 1.0
    assert ImageSignature.crop_image(img) == [(5, 95), (5, 95)]


def test_crop_image_fix_ratio_equal_ranges():
    """Equal row/col ranges at different positions: '>' (not '>=') picks the
    column range; a row-major image must pick the row range."""
    import numpy as np

    img = np.zeros((100, 100))
    img[10:30, 50:70] = 1.0  # both axes get a ~19px range, at different offsets
    assert ImageSignature.crop_image(img) == [(10, 29), (50, 69)]
    # equal ranges -> else-branch -> column range for both
    assert ImageSignature.crop_image(img, fix_ratio=True) == [(50, 69), (50, 69)]
    # transposed -> row range larger position; still equal -> column wins again
    assert ImageSignature.crop_image(img.T, fix_ratio=True) == [(10, 29), (10, 29)]

    # genuinely larger row range -> if-branch -> row range for both
    img2 = np.zeros((100, 100))
    img2[5:80, 40:60] = 1.0
    row, col = ImageSignature.crop_image(img2)
    assert (row[1] - row[0]) > (col[1] - col[0])
    assert ImageSignature.crop_image(img2, fix_ratio=True) == [row, row]


def test_compute_grid_points_default_window():
    import numpy as np

    x, y = ImageSignature.compute_grid_points(np.zeros((100, 100)), n=9)
    assert len(x) == len(y) == 9
    # default n is 9
    x, y = ImageSignature.compute_grid_points(np.zeros((100, 100)))
    assert len(x) == len(y) == 9


def test_compute_grid_points_pins():
    """Exact grid coordinates on a non-square image - kills window/shape-swap
    and linspace dtype mutants."""
    import numpy as np

    # 41x61 so a window-start mutant (0->1) shifts the int-truncated coords
    x, y = ImageSignature.compute_grid_points(np.zeros((41, 61)), n=4)
    # linspace(0, 41, 6, int)[1:-1] / linspace(0, 61, 6, int)[1:-1]
    assert x.tolist() == [8, 16, 24, 32]
    assert y.tolist() == [12, 24, 36, 48]
    assert x.dtype.kind == "i" and y.dtype.kind == "i"
    # explicit window is honored
    x, y = ImageSignature.compute_grid_points(np.zeros((40, 60)), n=2, window=[(10, 30), (20, 50)])
    assert x.tolist() == [16, 23]
    assert y.tolist() == [30, 40]


def test_compute_differentials_default_diagonal():
    import numpy as np

    m = np.random.default_rng(0).random((4, 4))
    # default diagonal_neighbors=True -> 8 neighbors per grid point
    assert ImageSignature.compute_differentials(m).shape == (4, 4, 8)
    assert ImageSignature.compute_differentials(m, diagonal_neighbors=False).shape == (4, 4, 4)


def test_normalize_and_threshold_default_levels():
    import numpy as np

    # n_levels=2 bins differences into {-2..2}; n_levels=3 would reach +-3
    arr = np.array([[[0.0, 0.1, 0.5, 1.0, -0.1, -0.5, -1.0, 2.0]]])
    ImageSignature.normalize_and_threshold(arr)
    assert set(np.unique(arr)) <= {-2.0, -1.0, 0.0, 1.0, 2.0}
    assert arr.max() == 2.0 and arr.min() == -2.0


def test_normalize_and_threshold_featureless():
    import numpy as np

    # all values below identical_tolerance -> early exit, stays zeroed
    arr = np.zeros((5, 5, 8))
    ImageSignature.normalize_and_threshold(arr)
    assert np.all(arr == 0.0)


def test_generate_signature_forwards_parameters(monkeypatch):
    import numpy as np

    calls = {}
    orig_crop = ImageSignature.crop_image
    orig_grid = ImageSignature.compute_grid_points
    orig_mean = ImageSignature.compute_mean_level
    orig_diff = ImageSignature.compute_differentials
    orig_norm = ImageSignature.normalize_and_threshold

    def crop(image, **kwargs):
        calls["crop"] = kwargs
        return orig_crop(image, **kwargs)

    def grid(image, **kwargs):
        calls["grid"] = kwargs
        return orig_grid(image, **kwargs)

    def mean(image, x, y, **kwargs):
        calls["mean"] = kwargs
        return orig_mean(image, x, y, **kwargs)

    def diff(matrix, **kwargs):
        calls["diff"] = kwargs
        return orig_diff(matrix, **kwargs)

    def norm(difference_array, **kwargs):
        calls["norm"] = kwargs
        return orig_norm(difference_array, **kwargs)

    monkeypatch.setattr(ImageSignature, "crop_image", staticmethod(crop))
    monkeypatch.setattr(ImageSignature, "compute_grid_points", staticmethod(grid))
    monkeypatch.setattr(ImageSignature, "compute_mean_level", staticmethod(mean))
    monkeypatch.setattr(ImageSignature, "compute_differentials", staticmethod(diff))
    monkeypatch.setattr(ImageSignature, "normalize_and_threshold", staticmethod(norm))

    gis = ImageSignature(
        n=3,
        P=7,
        crop_percentiles=(3, 90),
        diagonal_neighbors=False,
        identical_tolerance=0.01,
        n_levels=1,
        fix_ratio=True,
    )
    signature = gis.generate_signature(np.random.default_rng(0).random((100, 100)))
    assert isinstance(signature, np.ndarray)
    assert signature.dtype == np.int8
    assert len(signature) == 3 * 3 * 4

    assert calls["crop"] == {"lower_percentile": 3, "upper_percentile": 90, "fix_ratio": True}
    assert calls["grid"]["n"] == 3
    assert calls["mean"] == {"P": 7}
    assert calls["diff"] == {"diagonal_neighbors": False}
    assert calls["norm"] == {"identical_tolerance": 0.01, "n_levels": 1}


def test_preprocess_bytes_path_is_fsdecoded(monkeypatch):
    from unittest.mock import Mock

    import numpy as np

    import image_match.goldberg as goldberg_mod

    fake_imread = Mock(return_value=np.zeros((4, 4)))
    monkeypatch.setattr(goldberg_mod, "imread", fake_imread)

    out = ImageSignature.preprocess_image(b"not-an-image")
    fake_imread.assert_called_once_with("not-an-image")
    assert out.shape == (4, 4)
    assert out.dtype.kind == "f"


def test_compute_mean_level_edge_clamp():
    """The window clamp is max(x - p/2, 0) - a mutant clamping at 1 shifts the
    window off the border and changes the mean."""
    import numpy as np

    img = np.zeros((4, 4))
    img[0, :] = 8.0
    img[:, 0] = 2.0
    # x=y=1, P=2 -> window rows [0:2], cols [0:2] = [[2,8],[2,0]] -> mean 3.0
    out = ImageSignature.compute_mean_level(img, np.array([1]), np.array([1]), P=2)
    assert out.tolist() == [[3.0]]


def test_compute_mean_level_window_size():
    import numpy as np

    # default: p = max(2.0, int(0.5 + min(shape) / 20.0))
    img40 = np.arange(1600, dtype=float).reshape(40, 40) ** 2
    out = ImageSignature.compute_mean_level(img40, np.array([20]), np.array([20]))
    assert out[0, 0] == np.mean(img40[19:21, 19:21])  # p=2

    img50 = np.arange(2500, dtype=float).reshape(50, 50) ** 2
    out50 = ImageSignature.compute_mean_level(img50, np.array([25]), np.array([25]))
    assert out50[0, 0] == np.mean(img50[23:26, 23:26])  # p=3

    # explicit P is honored over the auto formula
    out4 = ImageSignature.compute_mean_level(img50, np.array([25]), np.array([25]), P=4)
    assert out4[0, 0] == np.mean(img50[23:27, 23:27])
    assert out4[0, 0] != out50[0, 0]

    # tall image: the x-window bound must clamp to rows (shape[0]), not columns
    tall = np.arange(2400, dtype=float).reshape(60, 40) ** 2
    out_tall = ImageSignature.compute_mean_level(tall, np.array([59]), np.array([20]))
    assert not np.isnan(out_tall).any()
    assert out_tall[0, 0] == np.mean(tall[58:60, 19:21])


def test_compute_differentials_values():
    import numpy as np

    m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    d = ImageSignature.compute_differentials(m)
    # slot order: upper-left, upper, upper-right, left, right, lower-left, lower, lower-right
    assert d[1, 1].tolist() == [4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0]
    assert d[0, 0].tolist() == [0.0, 0.0, 0.0, 0.0, -1.0, -0.0, -3.0, -4.0]


def test_normalize_and_threshold_one_sided():
    import numpy as np

    # all-negative differences: positive branch must be skipped entirely
    arr = np.array([[[-1.0, -0.5, -0.2, -0.8]]])
    ImageSignature.normalize_and_threshold(arr, identical_tolerance=0.01, n_levels=2)
    assert np.all(arr <= 0.0)
    assert set(np.unique(arr)) <= {-2.0, -1.0, 0.0}

    arr = np.array([[[1.0, 0.5, 0.2, 0.8]]])
    ImageSignature.normalize_and_threshold(arr, identical_tolerance=0.01, n_levels=2)
    assert np.all(arr >= 0.0)
    assert set(np.unique(arr)) <= {0.0, 1.0, 2.0}


def test_normalize_and_threshold_bins_original_values():
    """Bin membership must be decided from the original differences.

    Extreme full-range differences hit +/-1, which is also a valid output bin.
    Selecting on the array being overwritten would cascade those already-binned
    values into the next level and collapse the distribution.
    """
    import numpy as np

    arr = np.array([[[0.2, 0.4, 1.0, -0.2, -0.4, -1.0]]])
    ImageSignature.normalize_and_threshold(arr, identical_tolerance=0.0, n_levels=2)
    # Overlapping percentile endpoints belong to the first matching bin; the
    # extreme values belong to the upper bin rather than dragging everything with them.
    assert arr.tolist() == [[[1.0, 1.0, 2.0, -1.0, -1.0, -2.0]]]


def test_normalize_and_threshold_tolerance_boundary():
    """A diff exactly equal to identical_tolerance must NOT be masked
    ('<' not '<=')."""
    import numpy as np

    tol = 0.1
    arr = np.array([[[tol, 2 * tol, 3 * tol]]])
    ImageSignature.normalize_and_threshold(arr, identical_tolerance=tol, n_levels=2)
    # tol itself survives the mask and gets binned to a nonzero level
    assert arr[0, 0, 0] != 0.0


def test_static_normalized_distance():
    import numpy as np

    a = np.array([1.0, 2.0])
    assert ImageSignature.normalized_distance(a, a) == 0.0
    # two zero vectors -> 0/0 -> nan (the base-module variant replaces with nan_value)
    assert np.isnan(ImageSignature.normalized_distance(np.zeros(2), np.zeros(2)))
    # fractional inputs are truncated to int - asymmetric pins kill astype(None)
    assert ImageSignature.normalized_distance(np.array([0.9, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert ImageSignature.normalized_distance(np.array([1.0, 0.0]), np.array([0.9, 0.0])) == 1.0


def test_static_normalized_distance_no_warnings():
    """np.errstate must suppress the 0/0 invalid warning - dropping 'invalid'
    makes it escape."""
    import warnings

    import numpy as np

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(ImageSignature.normalized_distance(np.zeros(3), np.zeros(3)))
