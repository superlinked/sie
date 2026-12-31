"""Input types for SIE Server API (wire format).

These types define the structure of items received over the wire after msgpack
deserialization. The SDK converts flexible Python types (PIL.Image, numpy arrays,
file paths) to these wire format types before transport.

Mapping-shaped media uses TypedDict where permissive compatibility is required;
audio uses a strict msgspec struct because it crosses a bounded binary boundary.
"""

import base64
import io
import os
from typing import TYPE_CHECKING, Any, Final, Literal, TypedDict, TypeGuard, cast, overload

import msgspec

from sie_server.core.oom import is_oom_error

if TYPE_CHECKING:
    from PIL import Image as PILImage


class ImageInput(TypedDict, total=False):
    """Image input for multimodal models (wire format).

    On the wire, images are sent as bytes with format hint.

    Attributes:
        data: Image data as bytes.
        format: Image format hint: 'jpeg', 'png', etc. Inferred if not provided.
    """

    data: bytes
    format: str | None


class AudioInput(msgspec.Struct, forbid_unknown_fields=True, omit_defaults=True):
    """Audio input for audio models (wire format).

    On the wire, audio is sent as bytes with format and sample rate metadata.

    Attributes:
        data: Audio data as bytes.
        format: Audio format: 'wav', 'mp3', etc.
        sample_rate: Sample rate in Hz.
    """

    data: bytes
    format: str | None = None
    sample_rate: int | None = None

    @overload
    def __getitem__(self, key: Literal["data"]) -> bytes:
        pass

    @overload
    def __getitem__(self, key: Literal["format"]) -> str | None:
        pass

    @overload
    def __getitem__(self, key: Literal["sample_rate"]) -> int | None:
        pass

    def __getitem__(self, key: str) -> object:
        if key not in {"data", "format", "sample_rate"}:
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: object = None) -> object:
        if key not in {"data", "format", "sample_rate"}:
            return default
        return getattr(self, key)


class VideoInput(TypedDict, total=False):
    """Video input for video models (wire format).

    On the wire, video is sent as bytes with format hint.

    Attributes:
        data: Video data as bytes.
        format: Video format: 'mp4', 'webm', etc.
    """

    data: bytes
    format: str | None


class DocumentInput(TypedDict, total=False):
    """Document input for composite-document extractors (wire format).

    On the wire, documents are sent as bytes with a format hint
    (e.g., 'pdf', 'docx', 'html'). The hint is advisory — adapters may
    still sniff the bytes when format is missing or unrecognized.

    Attributes:
        data: Document bytes (raw file content).
        format: Document format hint: 'pdf', 'docx', 'html', etc.
    """

    data: bytes
    format: str | None


class Item(msgspec.Struct):
    """A single item to encode, score, or extract from.

    All fields are optional. Models accept text-only, image-only, or multimodal
    items depending on their capabilities.
    """

    id: str | None = None
    text: str | None = None
    # These reference typed media inputs (data: bytes) rather than dict[str, Any]
    # so msgspec base64-decodes the `data` field on the JSON path, matching the
    # msgpack path. See issue #1026.
    images: list[ImageInput] | None = None
    audio: AudioInput | None = None
    video: VideoInput | None = None
    document: DocumentInput | None = None
    metadata: dict[str, Any] | None = None


# =============================================================================
# Type Guards
# =============================================================================


def is_image_input(obj: Any) -> TypeGuard[ImageInput]:
    """Check if obj is a valid ImageInput dict.

    Args:
        obj: Object to validate.

    Returns:
        True if obj is a dict with 'data' key containing bytes.
    """
    return isinstance(obj, dict) and "data" in obj and isinstance(obj.get("data"), bytes)


def is_audio_input(obj: Any) -> TypeGuard[AudioInput]:
    """Check if obj is a valid AudioInput struct or compatible mapping.

    Args:
        obj: Object to validate.

    Returns:
        True if obj carries a 'data' field containing bytes.
    """
    if isinstance(obj, AudioInput):
        return isinstance(obj.data, bytes)
    return isinstance(obj, dict) and "data" in obj and isinstance(obj.get("data"), bytes)


def is_video_input(obj: Any) -> TypeGuard[VideoInput]:
    """Check if obj is a valid VideoInput dict.

    Args:
        obj: Object to validate.

    Returns:
        True if obj is a dict with 'data' key containing bytes.
    """
    return isinstance(obj, dict) and "data" in obj and isinstance(obj.get("data"), bytes)


def is_document_input(obj: Any) -> TypeGuard[DocumentInput]:
    """Check if obj is a valid DocumentInput dict.

    Args:
        obj: Object to validate.

    Returns:
        True if obj is a dict with 'data' key containing bytes.
    """
    return isinstance(obj, dict) and "data" in obj and isinstance(obj.get("data"), bytes)


def is_item(obj: Any) -> TypeGuard[Item | dict[str, Any]]:
    """Check if obj is a valid Item or Item-like dict.

    Args:
        obj: Object to validate.

    Returns:
        True if obj is an Item Struct or a dict.
    """
    return isinstance(obj, (dict, Item))


# =============================================================================
# Validated media access
# =============================================================================


class InvalidInputError(ValueError):
    """A caller-controlled inference input violates an adapter contract.

    This typed boundary distinguishes invalid requests from internal inference
    failures on both the direct HTTP and queue/sidecar paths.
    """


class LoraSelectionError(InvalidInputError):
    """The LoRA adapter a request selects cannot serve it.

    The selection belongs to the whole request, so the queue path reports it as
    ``invalid_request`` rather than as one item's ``INVALID_INPUT``.
    """


class InvalidMediaError(InvalidInputError):
    """A media input's ``data`` field is missing or not bytes.

    Subclasses :class:`InvalidInputError` so both request paths surface it as
    structured ``INVALID_INPUT`` (HTTP 400) rather than a generic 500:

    - HTTP / in-process: the endpoints' ``except ValueError`` routes it through
      ``InferenceErrorHandler.handle_value_error`` (see ``api/encode.py``).
    - Queue / sidecar: ``queue_executor._inference_exception_outcome`` maps it
      to ``ErrorCode.INVALID_INPUT`` before the sidecar publishes the result.

    Without this, an un-decoded base64 ``str`` slipping past the wire boundary
    raised ``TypeError: a bytes-like object is required, not 'str'`` deep inside
    a preprocessor/adapter — a generic 500, and one trigger for a malformed
    tensor reaching a CUDA kernel. See issue #1026.
    """


def media_bytes(media: object, *, kind: str = "media") -> bytes:
    """Return the validated ``data`` bytes from a media input mapping.

    Every image/video/document consumer relies on the wire contract that
    ``data`` is raw ``bytes``. msgspec only enforces that on a typed ``bytes``
    field, and only on decode paths that run through it — the queue path builds
    ``Item`` from a plain dict and bypasses that check. This is the single
    enforcement point all consumers funnel through, turning any contract
    violation into a clean :class:`InvalidMediaError` at the point of use.

    Args:
        media: The media input mapping (e.g. an :class:`ImageInput`).
        kind: Human label used in the error message ("image", "document", ...).

    Returns:
        The ``data`` as ``bytes`` (``bytearray``/``memoryview`` are coerced).

    Raises:
        InvalidMediaError: If ``media`` is not a mapping, lacks ``data``, or
            ``data`` is not a bytes-like object.
    """
    if isinstance(media, AudioInput):
        data = media.data
        if isinstance(data, bytes):
            return data
        raise InvalidMediaError(
            f"{kind} data must be bytes, got {type(data).__name__} "
            "(base64 JSON strings must be decoded to bytes before inference)"
        )
    if not isinstance(media, dict):
        raise InvalidMediaError(f"{kind} input must be a mapping with a 'data' field")
    mapping = cast("dict[str, Any]", media)
    if "data" not in mapping:
        raise InvalidMediaError(f"{kind} input must be a mapping with a 'data' field")
    data = mapping["data"]
    if isinstance(data, bytes):
        return data
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise InvalidMediaError(
        f"{kind} data must be bytes, got {type(data).__name__} "
        "(base64 JSON strings must be decoded to bytes before inference)"
    )


_DATA_URI_IMAGE_FORMATS: Final = frozenset({"png", "jpeg", "jpg", "webp", "gif", "avif"})

_EXIF_ORIENTATION: Final = 0x0112
_PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
# One of these is in every PNG that has an orientation tag. Pillow decodes the whole PNG to look for the tag.
_PNG_ORIENTATION_MARKS: Final = (b"eXIf", b"Raw profile type exif", b"XML:com.adobe.xmp")
# As the Python SDK encodes a picture.
_UPRIGHT_QUALITY: Final = 95


def _upright(image: "PILImage.Image") -> "PILImage.Image":
    """``image`` turned the way its EXIF orientation tag says, or ``image`` itself without such a tag.

    A phone stores a photo as its sensor sees it, and says in this tag how to
    turn it for display. Pillow applies the tag itself for TIFF only, when it
    loads the pixels, so ``image`` must be loaded. ``ImageOps.exif_transpose``
    is not used: it also rewrites the rest of the EXIF block, and fails if
    another tag in it is damaged.
    """
    from PIL import Image as PILImage  # noqa: PLC0415 — deferred: PIL is an optional dependency

    try:
        orientation = image.getexif().get(_EXIF_ORIENTATION, 1)
    except Exception:  # noqa: BLE001 — Pillow raises many types for a damaged EXIF block, and the picture is still good
        return image
    turn = {
        2: PILImage.Transpose.FLIP_LEFT_RIGHT,
        3: PILImage.Transpose.ROTATE_180,
        4: PILImage.Transpose.FLIP_TOP_BOTTOM,
        5: PILImage.Transpose.TRANSPOSE,
        6: PILImage.Transpose.ROTATE_270,
        7: PILImage.Transpose.TRANSVERSE,
        8: PILImage.Transpose.ROTATE_90,
    }.get(orientation)
    if turn is None:
        return image
    upright = image.transpose(turn)
    # Pillow copies the tag to the new picture, where it would turn it again.
    for block in ("exif", "Raw profile type exif", "xmp", "XML:com.adobe.xmp"):
        upright.info.pop(block, None)
    return upright


def upright_image_bytes(data: bytes) -> bytes:
    """``data``, or the same picture encoded upright if an EXIF orientation tag turns it.

    For an engine that decodes the bytes itself and may ignore the tag. The
    format and the colour profile stay the same. Bytes that are not a JPEG, PNG,
    WebP or AVIF picture are returned as they are.
    """
    if data.startswith(_PNG_SIGNATURE) and not any(mark in data for mark in _PNG_ORIENTATION_MARKS):
        return data
    from PIL import Image as PILImage  # noqa: PLC0415 — deferred: PIL is an optional dependency

    try:
        image = PILImage.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP", "AVIF"))
        if image.format == "PNG":
            image.load()  # the tag may stand after the pixels
        upright = _upright(image)
        if upright is image:
            return data
        buffer = io.BytesIO()
        options = {} if image.format == "PNG" else {"quality": _UPRIGHT_QUALITY}
        if image.format == "AVIF":
            # The default speed takes about eight times the CPU time.
            options["speed"] = 10
        upright.save(buffer, image.format, icc_profile=image.info.get("icc_profile"), **options)
    except Exception:  # noqa: BLE001 — Pillow raises many types for a damaged picture
        return data
    return buffer.getvalue()


def image_data_uri(image: object) -> str:
    """Return an image input as a base64 ``data:image/<format>`` URI, upright.

    The bytes are validated by :func:`media_bytes`, and a photo with an EXIF
    orientation tag is turned upright (:func:`upright_image_bytes`). The client-controlled
    format hint is clamped to a known set and an unknown or absent hint falls
    back to ``jpeg``, so the MIME type is always well-formed; image decoders
    read the real format from the bytes.

    Raises:
        InvalidMediaError: If ``image`` does not carry ``data`` bytes.
    """
    raw = upright_image_bytes(media_bytes(image, kind="image"))
    hint = cast("dict[str, Any]", image).get("format")
    fmt = hint.strip().lower() if isinstance(hint, str) else ""
    if fmt not in _DATA_URI_IMAGE_FORMATS or fmt == "jpg":
        fmt = "jpeg"
    return f"data:image/{fmt};base64,{base64.b64encode(raw).decode('ascii')}"


def decode_image(
    media: object,
    *,
    kind: str = "image",
    item_index: int | None = None,
    image_index: int | None = None,
) -> "PILImage.Image":
    """Decode a media input's bytes into an upright RGB PIL image.

    Centralizes the ``Image.open(io.BytesIO(media_bytes(...)))`` + RGB-convert
    idiom every image consumer repeated, and closes the error-mapping gap it
    left open: PIL raises ``UnidentifiedImageError`` (an ``OSError`` subclass)
    on bytes that are valid base64 but not a decodable image, which missed the
    ``ValueError`` -> 400 INVALID_INPUT mapping and surfaced as a 500
    ``INFERENCE_ERROR`` leaking a ``BytesIO`` repr. Routing every user-input
    ``Image.open`` through this helper turns undecodable bytes into a typed
    :class:`InvalidMediaError` (-> 400 on both the HTTP and queue paths, see
    that class), phrased in the same JSON-path style msgspec uses for corrupt
    base64 ("Invalid base64 encoded string - at `$.items[0].images[0].data`").

    Args:
        media: The media input mapping (e.g. an :class:`ImageInput`).
        kind: Human label used in the error message.
        item_index: Request-local item index, used in the error's JSON path
            when the call site knows it (``*`` placeholder otherwise).
        image_index: Index within the item's ``images`` list, when known.

    Returns:
        The decoded image, turned upright if it has an EXIF orientation tag,
        and converted to RGB when needed.

    Raises:
        InvalidMediaError: If ``media`` violates the bytes contract (see
            :func:`media_bytes`), or its bytes are not a decodable image or
            have more pixels than Pillow decodes.
    """
    from PIL import Image as PILImage  # noqa: PLC0415 — deferred: PIL is an optional dependency

    data = media_bytes(media, kind=kind)
    try:
        img = PILImage.open(io.BytesIO(data))
        # Force the full decode: PIL is lazy, so truncated bytes behind a
        # valid header would otherwise fail later, inside a processor, as an
        # untyped OSError (-> 500).
        img.load()
        img = _upright(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
    except Exception as exc:
        if isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and is_oom_error(exc)):
            # The server is short of memory. That says nothing about the picture.
            raise
        # Pillow has no common error for damaged data: next to OSError,
        # ValueError and SyntaxError, a format's decoder can raise a
        # RuntimeError, NotImplementedError, AttributeError or DecompressionBombError.
        item = "*" if item_index is None else str(item_index)
        image = "*" if image_index is None else str(image_index)
        problem = (
            "has too many pixels" if isinstance(exc, PILImage.DecompressionBombError) else "is not a decodable image"
        )
        raise InvalidMediaError(f"{kind} data {problem} - at `$.items[{item}].images[{image}].data`") from exc
    return img


# =============================================================================
# Item text size
# =============================================================================

# Upper bound on the text one encode, score, or extract item carries: its
# ``text`` plus its ``metadata``, which adapters read states and entity spans
# from, in UTF-8 bytes. The request body bounds (16 MiB for encode and score,
# 34 MiB for extract) would otherwise admit a single text of tens of megabytes,
# and an adapter that tokenizes or serializes a whole text before truncating it
# spends seconds of the inference thread and gigabytes of memory on it.
#
# 2 MiB is far above what any of these models reads. The longest window among
# them is 40,960 tokens; natural text spends 1-8 UTF-8 bytes per token in any
# script, and 2 MiB fills that window only at 51 bytes per token. It also
# holds the longest document an adapter reads whole, GLiClass's 524,288
# characters, even at 4 bytes per character. Generation prompts are not items
# and keep their own bound (``SIE_GENERATE_MAX_PROMPT_BYTES``).
DEFAULT_MAX_ITEM_TEXT_BYTES: Final[int] = 2 * 1024 * 1024


def _item_text_limit_from_env() -> int:
    raw = os.environ.get("SIE_MAX_ITEM_TEXT_BYTES")
    if raw is None:
        return DEFAULT_MAX_ITEM_TEXT_BYTES
    msg = f"SIE_MAX_ITEM_TEXT_BYTES must be a positive integer, got {raw!r}"
    try:
        limit = int(raw)
    except ValueError as exc:
        raise ValueError(msg) from exc
    if limit <= 0:
        raise ValueError(msg)
    return limit


MAX_ITEM_TEXT_BYTES = _item_text_limit_from_env()


def item_size_error(item: Item, field: str) -> str | None:
    """Return why ``item`` carries too much text, or ``None``.

    Counts the UTF-8 bytes of ``item.text`` plus the msgpack-encoded size of
    ``item.metadata`` (a string's UTF-8 bytes and a few bytes of framing)
    against :data:`MAX_ITEM_TEXT_BYTES`. Both ingress paths call it before
    anything tokenizes the item, estimates its cost, or batches it: the HTTP
    request types reject the request with ``INVALID_INPUT`` (400), and
    :func:`decode_item` fails the queue work item with ``INVALID_INPUT``.

    Args:
        item: The decoded item.
        field: The item's place in the request, named in the message
            (``"items[3]"``, ``"query"``).
    """
    limit = MAX_ITEM_TEXT_BYTES
    size = 0
    text = item.text
    if text is not None:
        # An ASCII text is one byte per character, and one longer than the
        # limit in characters is longer in bytes too: only the rest is encoded.
        size = len(text) if text.isascii() or len(text) > limit else len(text.encode("utf-8", "surrogatepass"))
    if size <= limit and item.metadata:
        size += _encoded_size(item.metadata)
    if size <= limit:
        return None
    what = "text and metadata" if item.metadata else "text"
    return f"Field '{field}' must hold at most {limit} bytes of UTF-8 {what}"


def _size_hook(value: object) -> object:
    # The queue path decodes frames with ``msgpack.unpackb``, which leaves a
    # timestamp extension as ``msgpack.Timestamp``; msgspec cannot encode it.
    # Measuring must never raise, so any such value counts at its repr's size.
    return repr(value)


_SIZE_ENCODER: Final = msgspec.msgpack.Encoder(enc_hook=_size_hook)
_JSON_SIZE_ENCODER: Final = msgspec.json.Encoder(enc_hook=_size_hook)


def _encoded_size(value: object) -> int:
    try:
        return len(_SIZE_ENCODER.encode(value))
    except OverflowError:
        # An integer wider than 64 bits, which only a JSON body can carry.
        return len(_JSON_SIZE_ENCODER.encode(value))


# =============================================================================
# Validated item decode
# =============================================================================


def decode_item(raw: dict[str, Any], field: str = "item") -> Item:
    """Validate a wire-format item mapping into a typed :class:`Item`.

    The HTTP ingress path decodes request bodies straight into typed msgspec
    structs (``msgspec.json/msgpack.decode(body, type=...)``), so an item whose
    fields have the wrong type is rejected at the seam with ``INVALID_INPUT``.
    The queue / IPC path receives each item as a plain ``dict``
    (``msgpack.unpackb``) and historically built ``Item(**kwargs)``, which
    performs *no* type validation — a malformed item slipped through to fail
    deep inside a preprocessor/adapter (see issue #1026).

    This is the single validating decode for dict-sourced items: it runs the
    same ``Item`` contract through :func:`msgspec.convert`, so the queue path
    rejects type violations exactly where the HTTP path does and base64-decodes
    ``str`` media ``data`` to ``bytes`` the same way the JSON path does. The
    Permissive ``*Input`` TypedDicts are ``total=False``, so missing/empty
    media ``data`` is still enforced at point of use by :func:`media_bytes`;
    the strict audio struct rejects unknown fields during conversion. It also
    applies the HTTP request types' text size bound (:func:`item_size_error`).

    Args:
        raw: The wire-format item mapping. The SDK ships ``content`` as an
            alias for ``text``; it is remapped when ``text`` is absent.
        field: The item's place in its request, named in a size error.

    Returns:
        A validated :class:`Item`.

    Raises:
        msgspec.ValidationError: If a field is present with the wrong type, or
            the item carries more text than :data:`MAX_ITEM_TEXT_BYTES`. Both
            ingress paths surface this as ``INVALID_INPUT`` (HTTP 400).
    """
    if "content" in raw and "text" not in raw:
        raw = {**raw, "text": raw["content"]}
    item = msgspec.convert(raw, type=Item)
    if error := item_size_error(item, field):
        raise msgspec.ValidationError(error)
    return item
