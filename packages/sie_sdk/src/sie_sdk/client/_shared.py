from __future__ import annotations

import base64
import errno
import json
import logging
import math
import os
import random
import re
import socket
import ssl
import string
import time
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from typing import Any, NoReturn, Protocol, cast
from urllib.parse import SplitResult, parse_qsl, quote, unquote, urljoin, urlsplit, urlunsplit
from urllib.request import getproxies_environment, proxy_bypass

import httpx
import numpy as np
import yarl
from msgpack.exceptions import UnpackException

from sie_sdk._msgpack import unpackb as unpack_msgpack
from sie_sdk.client._lora import LORA_UNSET, UnsetLora, merge_lora_extra_body
from sie_sdk.images import convert_item_images
from sie_sdk.video import convert_item_video

_logger = logging.getLogger(__name__)


_HTTP_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_HTTP_MEDIA_TYPE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+/[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_TRACEPARENT_V00 = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}")
_CONTENT_SAFE_MEDIA_TYPES = frozenset(
    {"application/json", "application/msgpack", "application/problem+json", "text/html"}
)
_RESERVED_BASE_URL_HEADERS = frozenset(
    {
        "accept",
        "authorization",
        "connection",
        "content-length",
        "content-type",
        "cookie",
        "host",
        "idempotency-key",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "set-cookie",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "x-sie-sdk-version",
    }
)
MODAL_CONTINUATION_MAX_HOPS = 20
_MODAL_CONTINUATION_QUERY_PARAMETER = "__modal_attempt_token"


def validate_encode_traceparent(traceparent: str | None) -> None:
    """Accept a bounded version-00 trace context without changing its flags."""
    if traceparent is None:
        return
    if not isinstance(traceparent, str):
        raise TypeError("traceparent must be a string or None")
    match = _TRACEPARENT_V00.fullmatch(traceparent) if len(traceparent) == 55 else None
    if match is None or match[1] == "0" * 32 or match[2] == "0" * 16:
        raise ValueError("traceparent must be a valid W3C version-00 trace context")


def copy_base_url_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and detach additional gateway-origin request headers.

    These headers are intended for an HTTP edge in front of the configured SIE
    gateway (for example Modal's ``Modal-Key`` / ``Modal-Secret`` pair). They
    cannot replace SDK-owned authentication, representation, or hop-by-hop
    headers. A detached copy prevents a caller from changing credentials after
    client construction.
    """
    if headers is None:
        return {}
    if not isinstance(headers, Mapping):
        msg = "base_url_headers must be a mapping of string header names to string values"
        raise TypeError(msg)

    copied: dict[str, str] = {}
    normalized_names: set[str] = set()
    for name, value in headers.items():
        if not isinstance(name, str) or not isinstance(value, str):
            msg = "base_url_headers must contain only string header names and values"
            raise TypeError(msg)
        normalized = name.lower()
        if not _HTTP_HEADER_NAME.fullmatch(name):
            msg = f"invalid base_url_headers name: {name!r}"
            raise ValueError(msg)
        if normalized in normalized_names:
            msg = f"duplicate base_url_headers name (case-insensitive): {name!r}"
            raise ValueError(msg)
        if normalized in _RESERVED_BASE_URL_HEADERS or normalized.startswith("sec-websocket-"):
            msg = f"base_url_headers cannot override SDK-owned header {name!r}"
            raise ValueError(msg)
        check_header_value(value, f"base_url_headers value for {name!r}")
        normalized_names.add(normalized)
        copied[name] = value
    return copied


def has_control_character(value: str) -> bool:
    """Whether ``value`` holds a character that is illegal in an HTTP header value."""
    return any(ord(char) < 0x20 and char != "\t" for char in value) or "\x7f" in value


def check_header_value(value: str, label: str) -> None:
    """Refuse ``value`` if a transport cannot send it as a header value.

    httpx sends header values as ASCII, and h11 refuses a control character
    or a leading or trailing space or tab. Each quotes the value in its own
    error, and aiohttp sends some of them as they are. The ``ValueError``
    names ``label`` and does not repeat the value.
    """
    if has_control_character(value):
        msg = f"{label} contains a control character and cannot be sent as a header"
    elif not value.isascii():
        msg = f"{label} must be ASCII to be sent as a header"
    elif value != value.strip(" \t"):
        msg = f"{label} must not begin or end with a space or tab to be sent as a header"
    else:
        return
    raise ValueError(msg)


# C0 and C1 control characters, and the Unicode line and paragraph separators,
# which some log viewers and terminals also treat as a line break.
_CONTROL_CHARACTERS = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")


# Lone surrogates, which no log or terminal can encode, and the bidi controls
# that can reorder how the rest of a line reads.
_SURROGATES_AND_BIDI_CONTROLS = re.compile("[\ud800-\udfff\u202a-\u202e\u2066-\u2069]")
SAFE_LABEL_LIMIT = 256
SERVER_TEXT_LIMIT = 2048


def _cleaned_and_capped(text: str, limit: int) -> str:
    """``text`` without control characters, lone surrogates or bidi controls, cut at ``limit`` characters and marked."""
    text = _SURROGATES_AND_BIDI_CONTROLS.sub("", _CONTROL_CHARACTERS.sub("", text))
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [{len(text) - limit} more characters]"


def safe_label(value: str) -> str:
    """``value``, a caller- or server-supplied name, as text for a message or log line.

    Control characters, lone surrogates and the bidi controls U+202A to U+202E
    and U+2066 to U+2069 are removed. A label longer than
    ``SAFE_LABEL_LIMIT`` characters is cut there and marked.
    """
    return _cleaned_and_capped(value, SAFE_LABEL_LIMIT)


def server_text(value: object) -> str:
    """``value`` from a server as text for an exception message.

    It is cleaned as by ``safe_label``. Text longer than ``SERVER_TEXT_LIMIT``
    characters is cut there and marked.
    """
    return _cleaned_and_capped(str(value), SERVER_TEXT_LIMIT)


def url_origin_for_message(url: str) -> str:
    """Only the ``scheme://host[:port]`` of ``url``, or ``""`` if it has no host.

    Userinfo, path, query and fragment never appear, and control characters
    are removed. A value without ``//``, such as ``admin:secret@host:8080``,
    has no host and shows nothing, because its "scheme" may be a user name.
    A value with ``@`` after its host, such as ``https://admin:12345/x@host``
    (a password with an unencoded ``/``), shows nothing either, because its
    "host" and "port" may be part of the userinfo.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return ""
    if not parts.scheme or not host or _has_at_after_host(parts):
        return ""
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port is None else f"{host}:{port}"
    return safe_label(f"{parts.scheme}://{netloc}")


def _has_at_after_host(parts: SplitResult) -> bool:
    """Whether ``@`` appears in the path, query or fragment, so the host may be userinfo."""
    return "@" in parts.path or "@" in parts.query or "@" in parts.fragment


@lru_cache(maxsize=256)
def _transport_host(host: str) -> str | None:
    """``host`` as both clients' transports send it, or ``None`` if they would not agree.

    An internationalized host reaches the wire in its xn-- form. httpx encodes
    it with IDNA 2008, and yarl, under aiohttp, with UTS 46 mapping and an
    IDNA 2003 fallback, so some text names a different host to each, or one
    a transport refuses. An origin matches only through a form both would
    send, so credentials go to that host whichever client sends them.
    """
    try:
        sync_host = httpx.URL(scheme="http", host=host).raw_host.decode("ascii")
        async_host = yarl.URL.build(scheme="http", host=host).raw_host
    except (httpx.InvalidURL, ValueError):
        return None
    return sync_host if sync_host == async_host else None


def _http_origin(url: str) -> tuple[str, str, int] | None:
    """Return a normalized HTTP origin, rejecting userinfo and malformed URLs."""
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if scheme not in {"http", "https"} or host is None or parsed.username is not None or parsed.password is not None:
        return None
    host = _transport_host(host)
    if host is None:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, host, port


def base_url_accepts_origin_credentials(base_url: str) -> bool:
    """Whether gateway-origin credentials can be transported to ``base_url``."""
    origin = _http_origin(base_url)
    return origin is not None and origin[0] == "https"


def check_base_url_headers_origin(base_url: str) -> None:
    """Refuse ``base_url_headers`` for a base URL they cannot be confined to, saying why."""
    if base_url_accepts_origin_credentials(base_url):
        return
    try:
        host = urlsplit(base_url).hostname
    except ValueError:
        host = None
    if host and _transport_host(host) is None:
        msg = (
            "base_url_headers need a base_url host both transports send the same way, and this host cannot be compared"
        )
    else:
        msg = "base_url_headers require an absolute https base_url without embedded credentials"
    raise ValueError(msg)


def join_base_url(base_url: str, path: str) -> str:
    """The URL a request for ``path`` goes to, joined to ``base_url`` the way httpx does.

    The base URL's path is kept and ``path`` follows it, so
    ``https://host/prefix`` and ``/v1/models`` give
    ``https://host/prefix/v1/models``. An absolute ``path`` on the base URL's
    origin is used as it is. Any other URL that names a host is refused with
    ``ValueError``, since the request would carry the client's credentials.
    So is a URL with an ASCII control character, raw anywhere or after one
    percent-decoding in its path: aiohttp's URL parser removes a raw tab, CR
    or LF, which could leave a dot segment. So is a URL with a surrogate,
    which no URL can carry: aiohttp's URL parser drops it. The async client joins its URLs here, and the sync client lets httpx join
    them by the same rule.
    """
    if _has_control_character(path) or _has_control_character(unquote(path.partition("?")[0])) or _has_surrogate(path):
        msg = "request URL has a control character or a surrogate and is not sent"
        raise ValueError(msg)
    parts = urlsplit(path)
    if parts.scheme or parts.netloc:
        if parts.scheme and request_matches_base_url_origin(base_url, path):
            return path
        msg = "request URL is not on the base URL's origin"
        raise ValueError(msg)
    joined = base_url if base_url.endswith("/") else base_url + "/"
    return joined + path.lstrip("/")


def _has_control_character(text: str) -> bool:
    """Whether ``text`` holds an ASCII control character, 0x00 to 0x1F or 0x7F."""
    return any(char < " " or char == "\x7f" for char in text)


def _has_surrogate(text: str) -> bool:
    """Whether ``text`` holds a surrogate code point, U+D800 to U+DFFF, which UTF-8 cannot encode."""
    return any("\ud800" <= char <= "\udfff" for char in text)


def _proxy_could_move(path: str) -> bool:
    """Whether a proxy that decodes ``path`` once could read it as a path outside its own.

    That is so for a ``;``, a backslash, an ASCII control character or a
    surrogate, and for a segment, or a part of one after an encoded slash or
    backslash, that is empty or made only of dots. A URL parser removes a raw
    tab, CR or LF and aiohttp's drops a surrogate, so these are refused rather
    than stripped.
    """
    for segment in path.split("/"):
        decoded = unquote(segment)
        if ";" in decoded or "\\" in decoded or _has_control_character(decoded) or _has_surrogate(decoded):
            return True
        if any(not part.strip(".") for part in decoded.split("/")):
            return True
    return False


def check_request_path(path: str) -> str:
    """``path`` unchanged, or ``ValueError`` if a proxy could read it as a path outside the base URL's.

    The async client checks every relative path it joins here. The query is
    not checked. One literal trailing slash, as a result URL may end in, is
    allowed.
    """
    raw = path.partition("?")[0]
    body = raw.removeprefix("/").removesuffix("/")
    if raw not in {"", "/"} and _proxy_could_move(body):
        msg = (
            "request path has an empty or dot-only segment, a ';', a backslash, a control character or a surrogate,"
            " and is not sent"
        )
        raise ValueError(msg)
    return path


def model_path(model: str) -> str:
    """``model`` unchanged for a request path, or ``ValueError`` if a proxy could read it as another path.

    A model name is a path by design, such as ``org/name``, so it is not
    quoted. A ``?`` or ``#`` in it would start a query or end the path.
    """
    if "?" in model or "#" in model or _proxy_could_move(model):
        msg = (
            "model name has an empty or dot-only segment, a ';', '?', '#', a backslash, a control character"
            " or a surrogate, and is not sent"
        )
        raise ValueError(msg)
    return model


def path_segment(value: str, label: str) -> str:
    """``value``, such as a job, file or batch id, quoted as one path segment.

    A proxy such as nginx decodes a quoted ``/`` and resolves dot segments, so
    a value that is empty, made only of dots, or holds ``/``, a backslash or
    ``;`` is refused with ``ValueError``, which names it by ``label``. So is a
    non-ASCII value: ids are opaque ASCII tokens, and a server that normalises
    Unicode could turn one into a dot or a slash.
    """
    if (
        not value.strip(".")
        or not value.isascii()
        or _has_control_character(value)
        or any(char in value for char in "/\\;")
    ):
        msg = (
            f"{label} must not be empty, made only of dots, or hold '/', '\\', ';',"
            " a control character or a non-ASCII character"
        )
        raise ValueError(msg)
    return quote(value, safe="")


def pool_renewal_path(pool_name: str) -> str | None:
    """The lease renewal path for ``pool_name``, or ``None``, after an error log, if it cannot be sent.

    A renewal loop stops on ``None`` rather than dying on the ``ValueError``
    of :func:`path_segment` at its first renewal.
    """
    try:
        return f"/v1/pools/{path_segment(pool_name, 'pool name')}/renew"
    except ValueError:
        _logger.error("Lease renewal for pool '%s' stopped: the pool name cannot be sent", safe_label(pool_name))
        return None


def url_cannot_be_sent(url: str) -> bool:
    """Whether ``url`` holds an ASCII control character or a surrogate.

    httpx refuses either with an error of its own. yarl drops a surrogate and
    strips a tab, CR or LF, so the URL fetched would not be the one given.
    """
    return _has_control_character(url) or _has_surrogate(url)


def url_is_not_valid(url: str) -> bool:
    """Whether ``url`` does not parse, has an invalid port, or has a host that cannot be IDNA-encoded.

    httpx and aiohttp raise errors of their own for these, some only when they
    resolve the host, such as ``UnicodeError`` for an empty label or one
    longer than 63 characters.
    """
    try:
        parts = urlsplit(url)
        _ = parts.port
        host = parts.hostname
        if not host:
            return True
        host.encode("idna")
    except (ValueError, UnicodeError):
        return True
    return False


def environment_proxy(url: str) -> tuple[str, tuple[str, str] | None] | None:
    """The proxy the environment names for ``url``, without its userinfo, and that userinfo.

    For the async client; httpx reads the same variables for the sync client.
    aiohttp's ``trust_env`` is not used: it also reads ``.netrc``, and sends a
    login found there to the server. The userinfo is apart because aiohttp
    quotes the proxy URL in an error.
    """
    if url_is_not_valid(url):
        return None
    proxies = getproxies_environment()
    parts = urlsplit(url)
    proxy = proxies.get(parts.scheme) or proxies.get("all")
    host = parts.hostname or ""
    if not proxy or any(proxy_bypass(name) for name in (host, f"{host}:{parts.port}")):
        return None
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    if url_is_not_valid(proxy):
        msg = f"The proxy that the environment names for {parts.scheme} requests is not a valid URL"
        raise ValueError(msg)
    scheme = urlsplit(proxy).scheme
    if scheme not in {"http", "https"}:
        _logger.warning("SIEAsyncClient cannot use a %s proxy and connects directly", safe_label(scheme))
        return None
    return split_base_url_credentials(proxy)


def request_under_base_url(base_url: str, request_url: str) -> bool:
    """Whether ``request_url`` is on the origin of ``base_url`` and under its path.

    The path must meet the rules a continuation path meets (see
    :func:`_path_under_base_url`). A payload-store ref gets the edge headers
    only then. The ref is fetched as written, so its prefix must match with
    only the case of escapes set aside: a proxy that does not decode an
    escape of an unreserved character, as in ``/team%2Dblue``, would route
    it away from ``/team-blue``.
    """
    if not request_matches_base_url_origin(base_url, request_url):
        return False
    path = urlsplit(urljoin(f"{base_url.rstrip('/')}/", request_url)).path
    return _path_under_base_url(base_url, path or "/", decode_unreserved=False) is not None


def split_base_url_credentials(base_url: str) -> tuple[str, tuple[str, str] | None]:
    """``base_url`` without its userinfo, and that userinfo as a decoded login and password.

    The async client sends each request to a URL without the userinfo, and the
    userinfo as Basic auth, as aiohttp did with it in the URL. An error that
    quotes a request URL then cannot carry it.
    """
    parts = urlsplit(base_url)
    if parts.username is None:
        return base_url, None
    netloc = parts.netloc.rpartition("@")[2]
    return urlunsplit(parts._replace(netloc=netloc)), (unquote(parts.username), unquote(parts.password or ""))


def basic_auth_header(credentials: tuple[str, str]) -> str:
    """The ``Authorization`` value for a login and password, encoded as UTF-8 as httpx encodes it."""
    login, password = credentials
    return "Basic " + base64.b64encode(f"{login}:{password}".encode()).decode("ascii")


def validate_base_url(base_url: str) -> None:
    """Reject a malformed ``base_url`` at construction.

    A scheme-less URL such as ``"localhost:8080"`` would otherwise surface
    only at request time as an opaque transport error
    (``httpx.UnsupportedProtocol`` on the sync client), or — worse — be
    silently retried as a "connect" failure for the whole provision budget.
    A hostless URL such as ``"http:///v1"`` parses with a valid scheme but an
    empty host, which cannot be connected to; reject it here too. A textual or
    out-of-range port (``"http://host:notaport"``, ``"http://host:99999"``)
    likewise fails here rather than at request time. A URL with a query or a
    fragment is refused too, without showing either: neither client can send
    a query, and the async client would put its request path in a fragment.
    So is a path with a ``.`` or ``..`` segment, raw or percent-encoded.
    """
    shown = url_origin_for_message(base_url)
    msg = (
        "base_url must be an absolute http:// or https:// URL with a host "
        f"(e.g. 'http://localhost:8080'), got {f'{shown!r}' if shown else 'a value that is not shown'}"
    )
    try:
        parts = urlsplit(base_url)
        # ``urlsplit`` validates the port lazily, on access.
        _ = parts.port
    except ValueError:
        # The parser's own message quotes the netloc, userinfo included, so it
        # is neither shown nor chained.
        raise ValueError(msg) from None
    if parts.scheme not in {"http", "https"} or not parts.hostname or _has_at_after_host(parts):
        raise ValueError(msg)
    # httpx would send the query in place of each request's path, and aiohttp
    # drops it or refuses the URL, so a token in it would never reach the
    # server. The message names only the origin.
    if "?" in base_url or "#" in base_url:
        raise ValueError(
            "base_url must not have a query or a fragment, "
            f"got {f'{shown!r}' if shown else 'a value that is not shown'}"
        )
    # httpx and yarl remove a "." or ".." segment, so requests would go to
    # another path than the one continuations and refs are checked against,
    # and ".." would move them up. As for request paths, a part after an
    # encoded slash counts, since a proxy may decode it. The message names
    # only the origin.
    if any(part in {".", ".."} for segment in parts.path.split("/") for part in unquote(segment).split("/")):
        raise ValueError(
            "base_url path must not have a '.' or '..' segment, "
            f"got {f'{shown!r}' if shown else 'a value that is not shown'}"
        )


def validate_base_url_credentials(base_url: str, api_key: str | None) -> None:
    """Refuse userinfo in ``base_url`` together with an API key, or with a ``:`` in its login.

    httpx sends the userinfo as Basic auth in place of the key's Bearer
    header, and aiohttp refuses the pair at each request. The message names
    only the origin.
    """
    username = urlsplit(base_url).username
    if username is None:
        return
    shown = url_origin_for_message(base_url)
    shown = f"{shown!r}" if shown else "a value that is not shown"
    if api_key:
        raise ValueError(f"base_url must not carry credentials when an API key is set, got {shown}")
    # Basic auth ends the login at the first ":". httpx would send the rest as
    # part of the password, and aiohttp refuses it at the first request.
    if ":" in unquote(username):
        raise ValueError(f"base_url userinfo must not have a ':' in its login, got {shown}")


SIE_BASE_URL_ENV = "SIE_BASE_URL"
SIE_API_KEY_ENV = "SIE_API_KEY"
# SIE Serverless: the base URL of a client given an API key but no base URL,
# and the origin ``SIE_API_KEY`` is scoped to while ``SIE_BASE_URL`` is unset.
SIE_SERVERLESS_BASE_URL = "https://api.superlinked.com"


def resolve_base_url(base_url: str | None, api_key: str | None = None) -> str:
    """Return the base URL a client connects to.

    Precedence: ``base_url``, then the ``SIE_BASE_URL`` environment variable,
    then SIE Serverless when an API key is available: a non-empty ``api_key``,
    or ``SIE_API_KEY`` when ``api_key`` is omitted. Without any of these,
    construction fails instead of guessing a local server, so a deployment
    missing its key reports that at once rather than retrying connections.
    """
    if base_url is not None:
        return base_url
    env_base_url = os.environ.get(SIE_BASE_URL_ENV, "").strip()
    if env_base_url:
        return env_base_url
    has_api_key = bool(api_key) if api_key is not None else bool(os.environ.get(SIE_API_KEY_ENV, "").strip())
    if has_api_key:
        return SIE_SERVERLESS_BASE_URL
    msg = (
        f"base_url is required: pass it explicitly, set {SIE_BASE_URL_ENV}, "
        f"or set {SIE_API_KEY_ENV} to use SIE Serverless ({SIE_SERVERLESS_BASE_URL})"
    )
    raise ValueError(msg)


def _url_origin(url: str) -> tuple[str, str, int] | None:
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    host = _transport_host(parts.hostname) if parts.hostname else None
    if scheme not in {"http", "https"} or host is None:
        return None
    return scheme, host, port or (443 if scheme == "https" else 80)


def resolve_api_key(api_key: str | None, base_url: str) -> str | None:
    """Return ``api_key``, or ``SIE_API_KEY`` when it is omitted and ``base_url`` is the ``SIE_BASE_URL`` origin.

    An explicit value, including an empty string, always wins, so a caller can
    opt out of the environment credential. The environment key is scoped to
    the origin named by ``SIE_BASE_URL``, or to SIE Serverless while
    ``SIE_BASE_URL`` is unset: a client built for any other URL does not
    select it.
    """
    if api_key is not None:
        _validate_api_key(api_key)
        return api_key
    env_api_key = os.environ.get(SIE_API_KEY_ENV, "").strip()
    env_origin = _url_origin(os.environ.get(SIE_BASE_URL_ENV, "").strip() or SIE_SERVERLESS_BASE_URL)
    if not env_api_key or env_origin is None or _url_origin(base_url) != env_origin:
        return None
    _validate_api_key(env_api_key)
    return env_api_key


def _validate_api_key(api_key: str) -> None:
    """Reject a key that cannot be sent as a header, without echoing it.

    httpx and aiohttp quote an illegal header value in their own error, so a
    key with a newline would otherwise reach an exception message. httpx
    sends header values as ASCII, and its ``UnicodeEncodeError`` for any
    other character holds the whole ``Bearer`` value.
    """
    check_header_value(api_key, "api_key")


def url_origin_for_logging(url: str) -> str:
    """Return only the ``scheme://host[:port]`` origin of ``url``.

    Path, query, fragment, and any ``user:password@`` userinfo are dropped, so
    a ``base_url`` carrying embedded credentials or a token query parameter
    never reaches a log line. The value is
    for logging only — callers still issue requests against the real URL.
    See :func:`url_origin_for_message`. A value without a host that can be
    shown is logged as ``<URL not shown>``.
    """
    return url_origin_for_message(url) or URL_NOT_SHOWN


def request_matches_base_url_origin(base_url: str, request_url: str) -> bool:
    """Whether ``request_url`` resolves to the exact HTTP origin of ``base_url``."""
    base_origin = _http_origin(base_url)
    if base_origin is None:
        return False
    try:
        resolved = urljoin(f"{base_url.rstrip('/')}/", request_url)
    except ValueError:
        # A server-supplied URL whose netloc NFKC normalization changes, or a
        # malformed IPv6 host. The parser's message quotes the netloc.
        return False
    return _http_origin(resolved) == base_origin


def modal_continuation_path(base_url: str, response: _HttpResponse) -> str | None:
    """Return a safe edge-relative Modal result URL for an HTTP 303.

    Modal turns a web request that exceeds 150 seconds into a 303 whose
    ``Location`` identifies the *same in-flight request*. Following that
    result URL with GET consumes the original response; it does not replay the
    non-idempotent POST. Only the documented attempt-token shape on the exact
    configured origin, under the base URL's own path, is accepted so SDK
    credentials can never cross an origin boundary. The path returned is
    relative to the base URL. A relative ``Location`` is read against the
    base URL as written, so an empty segment of its path is kept.

    A base URL's userinfo is set aside for the match: the client sends it as
    Basic auth with each request to that origin, the continuation included.
    Scheme, host and port must still match exactly, and a ``Location`` that
    carries userinfo of its own never matches.
    """
    if response.status_code != 303:
        return None
    base_url = split_base_url_credentials(base_url)[0]
    location = _header_value(response.headers, "Location")
    if not isinstance(location, str) or not location or len(location) > 8192:
        return None
    # aiohttp keeps a header byte that is not UTF-8 as a surrogate, which no
    # URL can carry.
    if any(ord(char) < 0x20 or ord(char) == 0x7F or 0xD800 <= ord(char) <= 0xDFFF for char in location):
        return None

    try:
        reference = urlsplit(location)
        if reference.scheme or reference.netloc or location.startswith("/"):
            resolved = urljoin(f"{base_url.rstrip('/')}/", location)
        else:
            # urljoin drops an empty segment of the base URL's own path, so a
            # relative reference is joined to it as written. A dot segment
            # in it is then refused with the rest of the path checks.
            resolved = f"{base_url.rstrip('/')}/{location}"
    except ValueError:
        return None
    if not request_matches_base_url_origin(base_url, resolved):
        return None
    try:
        parsed = urlsplit(resolved)
        query = parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=100)
    except ValueError:
        return None
    tokens = [value for key, value in query if key == _MODAL_CONTINUATION_QUERY_PARAMETER]
    if parsed.fragment or len(tokens) != 1 or not tokens[0]:
        return None

    path = _path_under_base_url(base_url, parsed.path or "/")
    if path is None:
        return None
    return f"{path}?{parsed.query}" if parsed.query else path


# The characters a continuation path may hold after one percent-decoding: an
# RFC 3986 path character other than ``;`` and ``%``, all ASCII.
_CONTINUATION_PATH_CHARACTERS = frozenset(string.ascii_letters + string.digits + "-._~!$&'()*+,=:@/")

# The characters one quoting of a path leaves as they are, beyond letters,
# digits and "_.-~": the other RFC 3986 path characters, "/" and "%".
_QUOTED_PATH_SAFE = "!$&'()*+,;=:@/%"
_PERCENT_ESCAPE = re.compile("%[0-9A-Fa-f]{2}")
# The characters an escape names in any URL, so an escape of one is that character.
_UNRESERVED = frozenset(string.ascii_letters + string.digits + "-._~")


def _path_under_base_url(base_url: str, path: str, *, decode_unreserved: bool = True) -> str | None:
    """``path``, from the origin, as a path relative to ``base_url``, or ``None`` outside it.

    Both clients join the returned path to ``base_url`` (see
    :func:`join_base_url`). A path outside the base URL's own path is refused.
    So is one whose part under it, after one percent-decoding, holds a
    character outside :data:`_CONTINUATION_PATH_CHARACTERS`, such as a
    backslash, ``;``, ``%`` or any non-ASCII character, or an empty segment or
    one made only of dots. A server could resolve any of those to somewhere
    else. One literal trailing slash is allowed on a part that is not empty.

    Both the base URL's path and ``path`` are quoted once before the prefix
    match, so a literal ``/café`` and an encoded ``/caf%C3%A9`` match each
    other. The match is made segment by segment, with an escape of a letter,
    a digit or ``-._~`` read as that character and every other escape in
    upper case, so ``/team%2Dblue`` matches ``/team-blue`` and ``/caf%c3%a9``
    matches too. Any other existing escape is kept as it is, so a different
    prefix, such as ``/a%2Fb`` for ``/a/b``, still never matches. The
    returned path keeps ``path``'s own escapes. With ``decode_unreserved``
    false, escapes of unreserved characters are compared like any other.

    Under a base URL without a path, the origin root ``/`` is accepted. A
    path with a surrogate, which a JSON string or an aiohttp header can
    carry, cannot be quoted and is refused.
    """
    if any(0xD800 <= ord(char) <= 0xDFFF for char in path):
        return None
    prefix = _normal_escapes(quote(urlsplit(base_url).path.rstrip("/"), safe=_QUOTED_PATH_SAFE), decode_unreserved)
    quoted = quote(path, safe=_QUOTED_PATH_SAFE)
    # As many segments of ``quoted`` as the prefix has, each with its "/".
    head = "/".join(quoted.split("/")[: prefix.count("/") + 1])
    if prefix and _normal_escapes(head, decode_unreserved) != prefix:
        return None
    relative = quoted[len(head) :]
    if not prefix and relative == "/":
        return relative
    # A result URL may end in one literal slash, which moves nothing.
    decoded = unquote(relative[:-1] if len(relative) > 1 and relative.endswith("/") else relative)
    segments = decoded.split("/")[1:]
    if not segments or not all(segment.strip(".") for segment in segments):
        return None
    if not set(decoded) <= _CONTINUATION_PATH_CHARACTERS:
        return None
    return relative


def _normal_escapes(path: str, decode_unreserved: bool) -> str:
    """``path`` with each escape of an unreserved character decoded, if asked, and every other escape in upper case."""

    def normal(match: re.Match[str]) -> str:
        char = chr(int(match.group(0)[1:], 16))
        return char if decode_unreserved and char in _UNRESERVED else match.group(0).upper()

    return _PERCENT_ESCAPE.sub(normal, path)


def websocket_matches_base_url_origin(base_url: str, websocket_url: str) -> bool:
    """Whether a ws(s) URL is the WebSocket counterpart of ``base_url``'s origin."""
    try:
        parsed = urlsplit(websocket_url)
    except ValueError:
        return False
    if parsed.scheme not in {"ws", "wss"}:
        return False
    http_scheme = "https" if parsed.scheme == "wss" else "http"
    http_url = parsed._replace(scheme=http_scheme).geturl()
    return request_matches_base_url_origin(base_url, http_url)


class _HttpResponse(Protocol):
    """Structural type for HTTP responses (httpx.Response or _AioResponse)."""

    status_code: int
    content: bytes
    headers: Any

    @property
    def text(self) -> str: ...
    def json(self) -> Any: ...


from sie_sdk.types import (
    Classification,
    CostEstimate,
    DetectedObject,
    EncodeResult,
    EntityResult,
    ExtractItemErrorDetail,
    ExtractResult,
    GatewayTimingInfo,
    GenerateGrammar,
    ModelInfo,
    Relation,
    RequestMetadata,
    RequestUsage,
    ScoreEntry,
    ScoreResult,
    SparseResult,
    parse_credits_decimal,
)

from .errors import (
    AccountInactiveError,
    AccountStateUnavailableError,
    EstimateUnroutableError,
    IncompleteBatchError,
    InputTooLongError,
    InsufficientCreditsError,
    ModelLoadFailedError,
    ModelLoadingError,
    ProvisioningError,
    RateLimitError,
    RelayUnavailableError,
    RequestError,
    ResourceExhaustedError,
    ServerError,
    SIEConnectionError,
    SIEError,
    SpendLimitError,
)

# Content types
MSGPACK_CONTENT_TYPE = "application/msgpack"
JSON_CONTENT_TYPE = "application/json"

# HTTP status code thresholds
HTTP_CLIENT_ERROR = 400
HTTP_SERVER_ERROR = 500
HTTP_SERVICE_UNAVAILABLE = 503
HTTP_GATEWAY_TIMEOUT = 504
SHOULD_RETRY_HEADER = "X-Should-Retry"
_TRANSIENT_POLL_STATUSES = frozenset({429, 502, HTTP_SERVICE_UNAVAILABLE, HTTP_GATEWAY_TIMEOUT})

# A result ref can land on a gateway replica whose payload-store view has not
# converged yet. The gateway uses this exact 404 code to tell the SDK to fetch
# a fresh job view before trying the refs again. Keep the refresh bounded: a
# storage outage is a distinct 503 and must never be hidden by this path.
JOB_RESULT_NOT_FOUND_ERROR_CODE = "RESULT_NOT_FOUND"
JOB_RESULT_REF_MAX_REFRESHES = 3
# How often one ref is fetched again after a passing failure.
JOB_RESULT_REF_MAX_RETRIES = 3

# jobs.results() decodes chunk refs into per-item results. A non-terminal job
# has no stable result set: its ref list is still growing, so decoding one would
# return a partial subset indistinguishable from a partial-FAILURE subset. The
# SDK refuses with this code rather than return a misleading partial.
JOB_NOT_TERMINAL_ERROR_CODE = "job_not_terminal"


_GENERATE_GRAMMAR_VARIANTS = frozenset({"json_schema", "regex", "ebnf"})
_GENERATE_GRAMMAR_FIELDS = _GENERATE_GRAMMAR_VARIANTS | {"label", "strict"}


def validate_generate_grammar(grammar: GenerateGrammar | Mapping[str, Any]) -> GenerateGrammar:
    """Validate and detach the native structured-output grammar envelope.

    ``generate`` historically accepted a broad dictionary here. Keep that
    source-compatible input type while validating the exact native three-arm
    shape before issuing a request.
    """
    if not isinstance(grammar, Mapping):
        msg = "grammar must be a mapping"
        raise TypeError(msg)

    unknown = set(grammar) - _GENERATE_GRAMMAR_FIELDS
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        msg = f"grammar contains unsupported field(s): {names}"
        raise ValueError(msg)

    grammar_dict = dict(grammar)
    variants = _GENERATE_GRAMMAR_VARIANTS.intersection(grammar_dict)
    if len(variants) != 1:
        msg = "grammar must contain exactly one of json_schema, regex, or ebnf"
        raise ValueError(msg)

    variant = next(iter(variants))
    value = grammar_dict[variant]
    if variant == "json_schema":
        if not isinstance(value, Mapping):
            msg = "grammar.json_schema must be a mapping"
            raise TypeError(msg)
        grammar_dict["json_schema"] = dict(value)
    elif not isinstance(value, str):
        msg = f"grammar.{variant} must be a string"
        raise TypeError(msg)

    if "label" in grammar and grammar["label"] is not None and not isinstance(grammar["label"], str):
        msg = "grammar.label must be a string"
        raise TypeError(msg)
    if "strict" in grammar and grammar["strict"] is not None and not isinstance(grammar["strict"], bool):
        msg = "grammar.strict must be a boolean"
        raise TypeError(msg)

    return cast("GenerateGrammar", grammar_dict)


def validate_generate_request_body(request_body: MutableMapping[str, Any]) -> None:
    """Validate and detach any grammar in a fully merged generate request."""
    grammar = request_body.get("grammar")
    if grammar is not None:
        request_body["grammar"] = validate_generate_grammar(grammar)


# Default provisioning settings
DEFAULT_PROVISION_TIMEOUT_S = 900.0  # 15 minutes
DEFAULT_RETRY_DELAY_S = 5.0  # Retry every 5 seconds if no Retry-After header
# The shortest wait for a Retry-After hint. A server that keeps answering
# "Retry-After: 0", or a date in the past, would otherwise get thousands of
# requests a second from one client for the whole retry budget.
RETRY_AFTER_MIN_DELAY_S = 0.1

# Per-attempt transport timeouts. The read timeout must outlast the gateway's
# default 120 s request deadline so its typed 504 reaches the caller before
# the client gives up on a request the server is still running. It must also
# outlast the 150 s after which the server answers a request still running
# with a 303 to its result (see :func:`modal_continuation_path`). The server
# counts from when it receives the request and the client from when it sends
# it, so that 303 arrives a little after 150 s, and a result fetch that runs
# as long is redirected the same way.
DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_READ_TIMEOUT_S = 180.0


def resolve_timeouts(
    timeout_s: float | None,
    connect_timeout_s: float | None,
    read_timeout_s: float | None,
) -> tuple[float, float]:
    """Resolve the client's ``(connect, read)`` timeouts in seconds.

    ``timeout_s`` keeps its original meaning of one limit for every phase of
    an attempt, so it sets both values. ``connect_timeout_s`` and
    ``read_timeout_s`` override the matching phase.
    """
    fallback_connect = timeout_s if timeout_s is not None else DEFAULT_CONNECT_TIMEOUT_S
    fallback_read = timeout_s if timeout_s is not None else DEFAULT_READ_TIMEOUT_S
    connect = connect_timeout_s if connect_timeout_s is not None else fallback_connect
    read = read_timeout_s if read_timeout_s is not None else fallback_read
    return connect, read


def attempt_timeout_cap(remaining: float, *, final_attempt: bool = False) -> float:
    """Seconds that cap the timeouts of one attempt.

    Attempts are capped by the remaining provisioning budget. An attempt made
    right after a capacity wait (``final_attempt``) is not capped and runs
    with the client's own timeouts, however much of the budget is left. The
    server may accept it and bill it, so its answer keeps the whole read
    timeout. It is sent before the end of the budget, so that answer still
    comes by one read timeout past it.
    """
    if remaining <= 0 or final_attempt:
        return math.inf
    return remaining


# Pool settings
DEFAULT_LEASE_RENEWAL_INTERVAL_S = 60.0  # Renew lease every 60s (lease is 1200s)

# LoRA loading retry settings
LORA_LOADING_MAX_RETRIES = 60  # About a minute of 1 s Retry-After hints for a LoRA load
LORA_LOADING_DEFAULT_DELAY_S = 1.0  # Default retry delay if no Retry-After header
LORA_LOADING_ERROR_CODE = "LORA_LOADING"  # Error code from server

# Model loading retry settings
MODEL_LOADING_MAX_RETRIES = 60  # Max retries (60 * 5s = 5 min)
MODEL_LOADING_DEFAULT_DELAY_S = 5.0  # Default retry delay (model loads take longer than LoRA)
MODEL_LOADING_ERROR_CODE = "MODEL_LOADING"  # Error code from server
PROVISIONING_ERROR_CODE = "PROVISIONING"  # Gateway scale-from-zero / worker provisioning
SIE_ERROR_CODE_HEADER = "X-SIE-Error-Code"
_MALFORMED_EXTRACT_ERROR_CODE = "INTERNAL_ERROR"
_MALFORMED_EXTRACT_ERROR_MESSAGE = "Malformed extraction item error"
# Required keys of each extract result row, as the server and gateway
# OpenAPI schemas and the DetectedObject response type declare them.
_EXTRACT_REQUIRED_KEYS = {
    "entities": ("entity", ("text", "label", "score")),
    "relations": ("relation", ("head", "tail", "relation", "score")),
    "classifications": ("classification", ("label", "score")),
    "objects": ("object", ("label", "score", "bbox")),
}

# Terminal load failure (non-retryable). Server returns this with HTTP 502
# and *no* Retry-After header so the SDK can short-circuit immediately
# instead of burning the MODEL_LOADING retry budget.
MODEL_LOAD_FAILED_ERROR_CODE = "MODEL_LOAD_FAILED"

# Terminal client-side error: request input exceeds the model's maximum
# token capacity. Server returns HTTP 400 + this code; the SDK surfaces
# a typed ``InputTooLongError`` so callers can react without parsing
# error codes by hand.
INPUT_TOO_LONG_ERROR_CODE = "INPUT_TOO_LONG"

# ── cost-estimate dry run (POST /v1/estimate, #2435) ──────────────────────
ESTIMATE_PATH = "/v1/estimate"
RECOMMEND_PATH = "/v1/recommend"
# The gateway answers an unpriced/unroutable identity with the SAME code the
# live billing path uses for "this request cannot be priced, so it will not be
# run". Both are mapped to ``EstimateUnroutableError``; a slab-capacity 503
# (``BILLING_CAPACITY_UNAVAILABLE``) is a retryable gateway condition and stays
# a plain ``ServerError``.
ESTIMATE_UNROUTABLE_ERROR_CODES = frozenset({"QUEUE_UNAVAILABLE", "PROVISIONING"})


def build_estimate_envelope(endpoint: str, request: Mapping[str, Any]) -> dict[str, Any]:
    """The ``POST /v1/estimate`` envelope: the target path plus its verbatim body.

    The gateway prices whatever ``request`` would have been sent to ``endpoint``,
    so the SDK does NOT reshape it. Callers pass the exact body they would pass
    to the real route; anything the SDK normalized on the way in would be
    something the quote priced and the request never sent.

    The returned mapping is a SHALLOW copy: rebinding a top-level key on the
    caller's dict after this returns cannot change what is priced, but nested
    containers are shared, so mutating one in place still can. Both clients
    serialize the envelope immediately, so the window is a single call — and a
    deep copy is deliberately not taken, because these bodies routinely carry
    megabytes of base64 audio or image payloads.

    Raises:
        ValueError: If ``endpoint`` is not a non-empty path or ``request`` is
            not a mapping. Both are caller mistakes about WHAT is being priced,
            so they fail here rather than as a server-side 400.
    """
    if not isinstance(endpoint, str) or not endpoint.startswith("/"):
        msg = f"estimate endpoint must be the exact target path (got {endpoint!r})"
        raise ValueError(msg)
    if not isinstance(request, Mapping):
        msg = f"estimate request must be the target request body mapping (got {type(request).__name__})"
        raise ValueError(msg)
    return {"endpoint": endpoint, "request": dict(request)}


def parse_cost_estimate(body: Any) -> CostEstimate:
    """The ``/v1/estimate`` quote, without a malformed ``estimated_credits_decimal``."""
    if isinstance(body, MutableMapping) and parse_credits_decimal(body.get("estimated_credits_decimal")) is None:
        body.pop("estimated_credits_decimal", None)
    return cast("CostEstimate", body)


def raise_if_estimate_unroutable(response: _HttpResponse) -> None:
    """Raise :class:`EstimateUnroutableError` for an unpriceable estimate.

    Short-circuits ``handle_error``'s generic 5xx dispatch so callers can catch
    "this request is not sellable" specifically, without string-matching a code.
    The message is the planner's own reason — it names the unpriced identity or
    the dimension it could not bound.
    """
    if response.status_code != HTTP_SERVICE_UNAVAILABLE:
        return
    code = get_error_code(response)
    if code not in ESTIMATE_UNROUTABLE_ERROR_CODES:
        return
    detail = get_error_detail(response)
    message = None
    if isinstance(detail, Mapping):
        message = detail.get("message")
    raise EstimateUnroutableError(
        server_text(message or "the active rate book cannot price this request"),
        code=code,
        param=get_error_param(response),
        request=parse_request_metadata(response.headers),
    )


def build_recommend_body(task: str, target_language: str | None) -> dict[str, str]:
    """The ``POST /v1/recommend`` body.

    ``target_language`` is sent only when the caller passes one, so a call
    without it sends exactly the body it always did and gets the same answer.
    """
    body = {"task": task}
    if target_language is not None:
        body["target_language"] = target_language
    return body


# Resource-exhausted retry settings (server-side OOM recovery exhausted).
# Default backoff sequence: 5 -> 10 -> 20 s (capped at 30s). Three attempts
# is enough to cover the typical eviction + retry window without making
# pathological cases hang indefinitely. Callers can opt out with
# ``max_oom_retries=0``.
RESOURCE_EXHAUSTED_MAX_RETRIES = 3
RESOURCE_EXHAUSTED_DEFAULT_DELAY_S = 5.0
RESOURCE_EXHAUSTED_MAX_DELAY_S = 30.0
RESOURCE_EXHAUSTED_ERROR_CODE = "RESOURCE_EXHAUSTED"
# A MODEL_LOADING or RESOURCE_EXHAUSTED wait never passes the end of
# ``provision_timeout_s``: it is clamped, and one final attempt follows. With
# no more than this left, the SDK raises instead of making that attempt.
CAPACITY_FINAL_ATTEMPT_MIN_S = 0.05

# ── Pre-execution admission backpressure / billing signals (pass-2 audit) ──
# All of these are emitted BEFORE any work is published to the queue, so
# retrying them is idempotent even on the non-idempotent generate paths. They
# are honored on the SDK's admission ladder (:func:`admission_retry_delay`),
# bounded by the caller's ``provision_timeout_s`` budget and the server's
# ``Retry-After``. Kept deliberately separate from the 402/403 credit/account
# errors below, which are TERMINAL and must NEVER be retried.
#
# B1 — 429 rate limit (rate_limit.rs): per-key/per-account, default-on. The
# gateway always supplies a ``Retry-After``; the SDK honors it and gives up as
# a typed :class:`RateLimitError` when the budget is spent.
HTTP_TOO_MANY_REQUESTS = 429
RATE_LIMIT_ERROR_CODE = "RATE_LIMIT"
RATE_LIMIT_DEFAULT_DELAY_S = 1.0  # Fallback when the server omits Retry-After

# B2 — 503 BILLING_CAPACITY_UNAVAILABLE (slab_ledger.rs): a gateway-local
# family cap on billing admission, NOT customer credit exhaustion. Server sends
# Retry-After: 1. B7 — 503 QUEUE_FULL (self-hosted server, #3180): transient
# queue backpressure, Retry-After: 1. Both are retryable 503s the pre-existing
# ladder did not match, so they fell through and failed hard.
BILLING_CAPACITY_UNAVAILABLE_ERROR_CODE = "BILLING_CAPACITY_UNAVAILABLE"
QUEUE_FULL_ERROR_CODE = "QUEUE_FULL"
BACKPRESSURE_503_ERROR_CODES = frozenset({BILLING_CAPACITY_UNAVAILABLE_ERROR_CODE, QUEUE_FULL_ERROR_CODE})
BACKPRESSURE_503_DEFAULT_DELAY_S = 1.0  # Fallback when the server omits Retry-After
# The gateway answers a publish rejected by queue backpressure with 503
# QUEUE_UNAVAILABLE (``transport_failure`` in the OpenAI envelope used by the
# generation routes) plus Retry-After. The same codes without Retry-After
# report failures that may follow publication, so only the hinted form is
# retryable.
QUEUE_UNAVAILABLE_ERROR_CODE = "QUEUE_UNAVAILABLE"
OPENAI_TRANSPORT_FAILURE_ERROR_CODE = "transport_failure"
# SIE Cloud answers 503 KEY_STATE_UNAVAILABLE plus Retry-After when it has not
# yet decided whether the API key is valid, for example on the first request
# with a key created moments ago. That decision precedes admission.
KEY_STATE_UNAVAILABLE_ERROR_CODE = "KEY_STATE_UNAVAILABLE"
RETRY_AFTER_GATED_503_ERROR_CODES = frozenset(
    {QUEUE_UNAVAILABLE_ERROR_CODE, OPENAI_TRANSPORT_FAILURE_ERROR_CODE, KEY_STATE_UNAVAILABLE_ERROR_CODE}
)
# ``jobs.submit`` and ``batches.create`` start new work on every accepted POST,
# so they retry fewer codes than the inference calls: only those that, with a
# ``Retry-After``, refuse the request before it is accepted. ``QUEUE_FULL`` can
# also report a worker's answer to work already queued, ``transport_failure``
# also stands in for codes without an OpenAI equivalent, and
# ``BILLING_CAPACITY_UNAVAILABLE`` does not by itself say that no job was created,
# so a submit raises all three.
SUBMIT_RETRY_503_ERROR_CODES = frozenset({QUEUE_UNAVAILABLE_ERROR_CODE, KEY_STATE_UNAVAILABLE_ERROR_CODE})
# Shortest timeout of one submit, and of the window in which it may be retried.
SUBMIT_TIMEOUT_FLOOR_S = 120.0

# ── Terminal credit / account errors (pass-2 audit B3) — NEVER retried ──
# 402/403 credit/account failures are mapped to typed exceptions in
# ``handle_error`` and, having no arm on any retry ladder, surface on the first
# response (single attempt). Retrying a credit/account failure would be wrong.
HTTP_PAYMENT_REQUIRED = 402
HTTP_FORBIDDEN = 403
INSUFFICIENT_CREDITS_ERROR_CODE = "INSUFFICIENT_CREDITS"
KEY_SPEND_LIMIT_EXCEEDED_ERROR_CODE = "KEY_SPEND_LIMIT_EXCEEDED"
ACCOUNT_SUSPENDED_ERROR_CODE = "ACCOUNT_SUSPENDED"
ACCOUNT_PENDING_REVIEW_ERROR_CODE = "ACCOUNT_PENDING_REVIEW"
ACCOUNT_STATE_UNAVAILABLE_ERROR_CODE = "ACCOUNT_STATE_UNAVAILABLE"
# SIE Cloud refuses a request it would serve through SIE Relay, its partner
# capacity, with one of these 403 codes. Terminal like the account errors above.
THIRD_PARTY_SERVING_DISABLED_ERROR_CODE = "THIRD_PARTY_SERVING_DISABLED"
THIRD_PARTY_RUNTIME_UNLISTED_ERROR_CODE = "THIRD_PARTY_RUNTIME_UNLISTED"
THIRD_PARTY_REGION_UNAVAILABLE_ERROR_CODE = "THIRD_PARTY_REGION_UNAVAILABLE"
RELAY_UNAVAILABLE_ERROR_CODES = frozenset(
    {
        THIRD_PARTY_SERVING_DISABLED_ERROR_CODE,
        THIRD_PARTY_RUNTIME_UNLISTED_ERROR_CODE,
        THIRD_PARTY_REGION_UNAVAILABLE_ERROR_CODE,
    }
)

# Retry jitter. Fixed / pure-exponential backoff makes every client that
# lost a worker at the same instant (cluster cold start, rolling restart)
# wake up and retry in lockstep — a thundering herd that re-saturates the
# gateway. We apply *downward-only* "equal jitter": the returned delay is
# drawn uniformly from ``[delay * (1 - RETRY_JITTER_FRACTION), delay]``.
# Downward-only is deliberate so the jittered value never exceeds the
# caller's existing cap (``timeout - elapsed``, ``max_delay``) and stays
# non-negative — preserving every existing delay/budget bound.
RETRY_JITTER_FRACTION = 0.25

# Module-level RNG, seedable in tests for determinism. Not used for
# anything security-sensitive — only to de-correlate retry timing.
_retry_rng = random.Random()  # noqa: S311 — non-cryptographic jitter only


def convert_encode_item_for_wire(item: Any) -> Any:
    """Convert an encode item's images and video to wire format. An item without either is returned as it is."""
    if "images" not in item and "video" not in item:
        return item
    return convert_item_video(convert_item_images({**item}))


def convert_score_images_for_wire(query: Any, items: Sequence[Any]) -> tuple[Any, list[Any]]:
    """Convert image-bearing score query/items to the SDK image wire shape."""
    query_for_wire = convert_item_images({**query}) if "images" in query else query
    items_for_wire = [
        convert_item_images({**item}) if "images" in item else item  # ty: ignore[invalid-argument-type]
        for item in items
    ]
    return query_for_wire, items_for_wire


def apply_jitter(delay: float, *, rng: random.Random | None = None) -> float:
    """Apply bounded downward jitter to a backoff ``delay``.

    Returns a value drawn uniformly from
    ``[delay * (1 - RETRY_JITTER_FRACTION), delay]`` (clamped to
    ``>= 0``). Jittering *down only* guarantees the result never exceeds
    the input, so callers' existing caps and provision-timeout budgets
    remain valid. A non-positive ``delay`` is returned unchanged (no
    point jittering a zero/negative sleep).

    Args:
        delay: The pre-jitter backoff seconds.
        rng: Optional :class:`random.Random` for deterministic tests.
            Defaults to the module RNG.

    Returns:
        Jittered, non-negative delay in seconds.
    """
    if delay <= 0:
        return max(delay, 0.0)
    r = rng if rng is not None else _retry_rng
    low = delay * (1.0 - RETRY_JITTER_FRACTION)
    return max(0.0, r.uniform(low, delay))


# Version negotiation headers
SDK_VERSION_HEADER = "X-SIE-SDK-Version"
SERVER_VERSION_HEADER = "X-SIE-Server-Version"
MODEL_REVISION_HEADER = "X-SIE-Model-Revision"
EXECUTION_IDENTITY_SHA256_HEADER = "X-SIE-Execution-Identity-SHA256"
EXECUTION_BINDING_SHA256_HEADER = "X-SIE-Execution-Binding-SHA256"
REQUEST_ID_HEADER = "X-SIE-Request-ID"
CREDITS_DEBITED_HEADER = "X-SIE-Credits-Debited"
CREDITS_DEBITED_DECIMAL_HEADER = "X-SIE-Credits-Debited-Decimal"
REMOTE_HEADER = "X-SIE-Remote"
SERVED_BY_HEADER = "X-SIE-Served-By"
UPSTREAM_HEADER = "X-SIE-Upstream"
FALLBACK_REASON_HEADER = "X-SIE-Fallback-Reason"
FALLBACK_ERROR_HEADER = "X-SIE-Fallback-Error"
SERVED_BY_VALUES = frozenset({"local", "remote"})
FALLBACK_REASONS = frozenset({"provisioning", "model_loading", "saturated", "unhealthy"})
UPSTREAM_NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
FALLBACK_ERROR_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
REQUEST_USAGE_HEADERS = {
    "input_tokens": "X-SIE-Units-Input-Tokens",
    "pairs": "X-SIE-Units-Pairs",
    "content_input_tokens": "X-SIE-Units-Content-Input-Tokens",
    "images": "X-SIE-Units-Images",
    "pages": "X-SIE-Units-Pages",
    "output_tokens": "X-SIE-Units-Output-Tokens",
    "audio_ms": "X-SIE-Units-Audio-Ms",
}
_MAX_REQUEST_ID_LENGTH = 256
_MAX_METER_VALUE = (1 << 64) - 1
# int() refuses a decimal string of more than 4300 digits, so a meter header is
# length-checked first. No longer value can be in range.
_MAX_METER_DIGITS = len(str(_MAX_METER_VALUE))


def get_sdk_version() -> str:
    try:
        return pkg_version("sie-sdk")
    except PackageNotFoundError:
        return "unknown"


def check_version_skew(sdk_version: str, server_version: str) -> str | None:
    try:
        sdk_parts = sdk_version.split(".")
        server_parts = server_version.split(".")
        if len(sdk_parts) < 2 or len(server_parts) < 2:
            return None

        sdk_major, sdk_minor = int(sdk_parts[0]), int(sdk_parts[1])
        server_major, server_minor = int(server_parts[0]), int(server_parts[1])

        if sdk_major != server_major:
            return (
                f"SDK version {sdk_version} has different major version than server {server_version}. Please upgrade."
            )

        if abs(sdk_minor - server_minor) > 1:
            return (
                f"SDK version {sdk_version} is more than one minor version "
                f"{'behind' if sdk_minor < server_minor else 'ahead of'} "
                f"server {server_version}. Consider upgrading."
            )
    except (ValueError, IndexError):
        # Best-effort version compare; non-semver inputs silently skip the warning.
        pass
    return None


def parse_gpu_param(gpu: str) -> tuple[str | None, str]:
    """Parse GPU parameter to extract pool name and GPU type.

    Args:
        gpu: GPU string, either "pool_name/gpu_type" or just "gpu_type".

    Returns:
        Tuple of (pool_name, gpu_type). pool_name is None if not specified.

    Examples:
        >>> parse_gpu_param("eval-bench/l4")
        ("eval-bench", "l4")
        >>> parse_gpu_param("l4")
        (None, "l4")
    """
    # Both parts are sent as headers. The value is not repeated.
    check_header_value(gpu, "gpu")
    if "/" in gpu:
        pool_name, gpu_type = gpu.split("/", 1)
        check_header_value(pool_name, "gpu pool name")
        check_header_value(gpu_type, "gpu type")
        return pool_name, gpu_type
    return None, gpu


# Errnos retried under `wait_for_capacity=True`; everything else (SSL,
# EAI_NONAME, EACCES, …) fails fast.
_TRANSIENT_CONNECT_ERRNOS: frozenset[int] = frozenset(
    n
    for n in (
        getattr(errno, "ECONNREFUSED", None),
        getattr(errno, "ECONNRESET", None),
        getattr(errno, "ETIMEDOUT", None),
        getattr(errno, "EHOSTUNREACH", None),
        getattr(errno, "ENETUNREACH", None),
        getattr(errno, "ENETDOWN", None),
        getattr(errno, "EHOSTDOWN", None),
        getattr(socket, "EAI_AGAIN", None),
    )
    if n is not None
)


def is_transient_connect_error(exc: BaseException) -> bool:
    """True iff a connect-time exception is worth retrying.

    Walks ``__cause__`` / ``__context__`` and ``os_error`` to handle both
    ``aiohttp.ClientConnectorError`` and ``httpx.ConnectError``. Defaults
    to True when no errno/SSL marker is found (preserves bare-exception
    test cases and platforms that don't surface errno).
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return False
        os_err = getattr(cur, "os_error", None)
        if isinstance(os_err, OSError) and os_err.errno is not None:
            return os_err.errno in _TRANSIENT_CONNECT_ERRNOS
        if isinstance(cur, OSError) and cur.errno is not None:
            return cur.errno in _TRANSIENT_CONNECT_ERRNOS
        cur = cur.__cause__ or cur.__context__
    return True


def read_timeout_message(error: BaseException, method: str, base_url: str, path: str) -> str:
    """Message for a timeout after the request was sent, which is never retried."""
    return transport_failure_message(
        error,
        method,
        base_url,
        path,
        summary="Request timed out waiting for the response",
        hint="Not retried because the server may already be processing the request. "
        "Increase the read timeout for slow calls.",
    )


PAYLOAD_REF_TARGET = "<payload ref>"
URL_NOT_SHOWN = "<URL not shown>"


def transport_failure_message(
    error: BaseException,
    method: str,
    base_url: str,
    path: str | None,
    *,
    summary: str = "Request failed",
    hint: str = "",
) -> str:
    """Describe a failed request without the exception's own text.

    The one formatter for transport-error messages in both clients. A
    transport error's own text can quote request headers (an illegal header
    value is echoed verbatim, credential included) or the full URL. So the
    message names only the exception type, the method, the ``scheme://host[:port]``
    of ``base_url`` (or of ``path`` when it is absolute) and the URL path.
    Userinfo, query and fragment never appear. ``path=None`` marks a
    payload-ref fetch, whose URL is a caller's signed reference and is shown as
    ``<payload ref>``. Callers keep the raw exception as ``__cause__``.
    """
    if path is None:
        target = PAYLOAD_REF_TARGET
    else:
        try:
            parts = urlsplit(path)
            origin = url_origin_for_logging(path if parts.netloc else base_url)
            target = f"{origin}{safe_label(parts.path) or '/'}"
        except ValueError:
            target = "<unparsable URL>"
    message = f"{summary} ({type(error).__name__}) for {method} {target}"
    return f"{message}. {hint}" if hint else message


def compute_retry_delay(
    *,
    start_time: float,
    timeout: float,
    error_label: str,
    error: BaseException,
    rng: random.Random | None = None,
    attempt: int | None = None,
    target: str | None = None,
) -> float | None:
    """Sleep duration for the next transport-error retry, or ``None`` if
    the provision-timeout budget is exhausted (caller must re-raise).

    Bounded downward jitter (see :func:`apply_jitter`) is applied so a
    fleet of clients that lost connectivity simultaneously don't retry in
    lockstep. The jittered value never exceeds ``timeout - elapsed``, so
    the provision-timeout budget is still respected. ``rng`` is exposed
    for deterministic tests.

    When ``attempt`` is 0 the retry is logged at WARNING — matching the
    OOM-retry convention — so a user at the default log level can see
    "the SDK is retrying you" (naming the unreachable ``target`` and the
    total wait budget) instead of silently blocking for the whole
    provision timeout. Subsequent retries stay at INFO to avoid log spam.
    """
    elapsed = time.monotonic() - start_time
    if elapsed >= timeout:
        return None
    actual_delay = apply_jitter(min(MODEL_LOADING_DEFAULT_DELAY_S, timeout - elapsed), rng=rng)
    log_fn = _logger.warning if attempt == 0 else _logger.info
    # Log only the origin: drops path/query/fragment and any embedded
    # credentials before the URL reaches the log.
    log_fn(
        "%s (%s)%s, retrying in %.1fs (elapsed: %.1fs, timeout: %.1fs)",
        safe_label(error_label),
        type(error).__name__,
        f" contacting {url_origin_for_logging(target)}" if target else "",
        actual_delay,
        elapsed,
        timeout,
    )
    return actual_delay


def must_not_be_retried(response: _HttpResponse) -> bool:
    """Whether the server says that this response must not be retried.

    ``X-Should-Retry: false`` wins over the status, the error code and
    ``Retry-After``. Any other value changes nothing.
    """
    value = response.headers.get(SHOULD_RETRY_HEADER)
    return isinstance(value, str) and value.strip().lower() == "false"


def get_retry_after(response: _HttpResponse, *, now: datetime | None = None) -> float | None:
    """Extract Retry-After header value from response.

    Args:
        response: HTTP response that may contain Retry-After header.
        now: Timezone-aware current time to measure an HTTP-date against.
            When omitted, the current UTC time is read.

    Returns:
        Retry delay in seconds, or None if the header is absent OR carries
        an unusable value. A non-finite (``nan`` / ``inf`` / ``-inf``) or
        negative value is treated as "no usable hint" and returned as
        ``None`` so callers fall back to their default delay. Returning
        these verbatim would crash sync ``time.sleep`` (``ValueError`` on
        ``nan``) and busy-loop async ``asyncio.sleep`` (returns instantly
        for ``nan`` / negative input) — a retry-budget-burning DoS.
    """
    retry_after = response.headers.get("Retry-After")
    if not retry_after:
        return None
    try:
        value = float(retry_after)
    except ValueError:
        # RFC 7231 also permits an HTTP-date form ("Wed, 21 Oct 2025
        # 07:28:00 GMT"). Parse it and return the delta in seconds for
        # cross-SDK parity with the TS SDK. A past date / unparseable
        # value yields "no usable hint" (None).
        try:
            when = parsedate_to_datetime(retry_after)
        except (TypeError, ValueError):
            return None
        if when is None:
            return None
        # RFC 7231 HTTP-dates are GMT, so ``parsedate_to_datetime`` normally
        # returns an aware datetime; read a naive one as UTC so the
        # subtraction never raises ``TypeError``.
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        current = now if now is not None else datetime.now(timezone.utc)
        delta = (when - current).total_seconds()
        return max(delta, 0.0)
    if not math.isfinite(value) or value < 0:
        return None
    return value


def retry_after_or_default(retry_after: float | None, default: float, *, rng: random.Random | None = None) -> float:
    """The wait before a retry: the ``Retry-After`` hint, or ``default`` without one.

    A hint is honoured as it is, except that one below
    :data:`RETRY_AFTER_MIN_DELAY_S` waits that long, with jitter.
    """
    if retry_after is None:
        return default
    if retry_after < RETRY_AFTER_MIN_DELAY_S:
        return apply_jitter(RETRY_AFTER_MIN_DELAY_S, rng=rng)
    return retry_after


def capacity_retry_delay(delay: float, remaining: float) -> float | None:
    """Clamp a MODEL_LOADING or RESOURCE_EXHAUSTED wait to the remaining budget.

    One final attempt follows a clamped wait. ``None`` means no more than
    :data:`CAPACITY_FINAL_ATTEMPT_MIN_S` is left, and the caller raises now.
    """
    if remaining <= CAPACITY_FINAL_ATTEMPT_MIN_S:
        return None
    return min(delay, remaining)


def model_loading_not_waited(response: _HttpResponse, *, model: str) -> ModelLoadingError:
    """The error for MODEL_LOADING when the caller passed ``wait_for_capacity=False``."""
    msg = f"Model '{safe_label(model)}' is loading; not waiting because wait_for_capacity is False"
    return ModelLoadingError(
        msg, model=model, request=parse_request_metadata(response.headers), retry_after=get_retry_after(response)
    )


def _certificate_refused(error: SIEConnectionError) -> bool:
    cause = error.__cause__
    if isinstance(cause, httpx.ConnectError):
        # It stands for the first OSError below it. A context below that one, or below
        # another error, can come from an earlier call that the caller is handling.
        while cause is not None and not isinstance(cause, OSError):
            cause = cause.__cause__ or cause.__context__
    return isinstance(cause, ssl.SSLCertVerificationError)


def is_transient_poll_error(error: SIEError) -> bool:
    """Whether a repeated read can still succeed after ``error``.

    A lost connection and a 429, 502, 503 or 504 reply say nothing about what
    was read. Every other error is final, and so is a certificate that is not
    trusted. ``ProvisioningError`` stands for a 503 and holds no status.
    """
    if isinstance(error, SIEConnectionError):
        return not _certificate_refused(error)
    return isinstance(error, ProvisioningError) or getattr(error, "status_code", None) in _TRANSIENT_POLL_STATUSES


def poll_retry_delay(error: SIEError, *, poll_s: float, remaining: float) -> float | None:
    """The wait before the next poll after a failed one, or ``None`` to raise ``error``.

    A ``Retry-After`` longer than ``poll_s`` is honoured. A wait that would use
    up the time that is left is not started, because no poll could follow it.
    """
    delay = max(getattr(error, "retry_after", None) or 0.0, poll_s)
    if delay >= remaining or not is_transient_poll_error(error):
        return None
    return delay


def compute_oom_backoff(
    retry_after: float | None,
    attempt: int,
    *,
    base_delay: float = RESOURCE_EXHAUSTED_DEFAULT_DELAY_S,
    max_delay: float = RESOURCE_EXHAUSTED_MAX_DELAY_S,
    rng: random.Random | None = None,
) -> float:
    """Compute the next sleep interval for a RESOURCE_EXHAUSTED retry.

    Honours a server-supplied ``Retry-After`` (when present) for the first
    attempt, then applies bounded exponential backoff:
    ``base * 2**attempt`` capped at ``max_delay``. The cap exists because
    a misbehaving server that holds OOM forever shouldn't push the SDK
    into multi-minute sleeps.

    Bounded downward jitter (see :func:`apply_jitter`) de-correlates a
    fleet of clients all evicted by the same OOM event. Jitter is applied
    *after* the cap, so the returned value is still ``<= max_delay`` and
    ``>= 0`` — preserving the documented bound. A first-attempt
    ``Retry-After`` hint is honoured as :func:`retry_after_or_default`
    describes: when the server explicitly tells us "wait N seconds" we
    respect it, only de-correlating the SDK-derived exponential schedule.

    Args:
        retry_after: Value parsed from the ``Retry-After`` header, or None.
        attempt: 0-indexed retry number (0 = first retry).
        base_delay: Base interval when no Retry-After is supplied.
        max_delay: Hard ceiling on the returned delay.
        rng: Optional :class:`random.Random` for deterministic tests.

    Returns:
        Seconds to sleep before the next attempt. Always non-negative and
        never greater than ``max_delay``.
    """
    if retry_after is not None and attempt == 0:
        # Trust the first server hint (capped to ``max_delay`` so a buggy
        # header can't strand the caller).
        return min(retry_after_or_default(retry_after, base_delay, rng=rng), max_delay)
    # On subsequent attempts, the exponential base is the larger of
    # ``base_delay`` and the server-supplied hint:
    #
    #   * Using the hint alone would collapse the backoff to zero when
    #     the server returns ``Retry-After: 0`` (``0 * 2**N == 0``).
    #   * Using ``base_delay`` alone would sleep *less* on attempt 1 than
    #     the server asked for on attempt 0 if the server's hint exceeds
    #     ``base_delay`` (e.g. ``Retry-After: 20`` then 5*2 = 10 s) —
    #     producing a non-monotonic schedule that contradicts the
    #     server's "wait at least N seconds" instruction.
    #
    # ``max(...)`` covers both: a zero hint falls back to ``base_delay``,
    # and a hint above ``base_delay`` keeps the schedule non-decreasing.
    base = max(base_delay, retry_after) if retry_after is not None else base_delay
    capped = max(0.0, min(base * (2**attempt), max_delay))
    # Jitter is applied after the cap and is downward-only, so the result
    # remains ``0 <= result <= max_delay``.
    return apply_jitter(capped, rng=rng)


def _header_value(headers: Any, name: str) -> Any:
    value = headers.get(name)
    if value is None:
        value = headers.get(name.lower())
    return value


def _parse_nonnegative_meter_header(headers: Any, name: str) -> int | None:
    value = _header_value(headers, name)
    if (
        not isinstance(value, str)
        or len(value) > _MAX_METER_DIGITS
        or not value.isascii()
        or not value.isdigit()
        or (len(value) > 1 and value.startswith("0"))
    ):
        return None
    parsed = int(value)
    return parsed if parsed <= _MAX_METER_VALUE else None


def _parse_request_meter(headers: Any, body: Any, unit: str) -> int | None:
    header = REQUEST_USAGE_HEADERS[unit]
    if any(_header_value(headers, name) is not None for name in REQUEST_USAGE_HEADERS.values()):
        return _parse_nonnegative_meter_header(headers, header)
    if not isinstance(body, dict) or not any(isinstance(body.get(key), list) for key in ("items", "scores")):
        return None
    usage = body.get("usage")
    value = usage.get(unit) if isinstance(usage, dict) else None
    if unit == "content_input_tokens" and isinstance(usage, dict):
        details = usage.get("input_tokens_details")
        if isinstance(details, dict) and "content_tokens" in details:
            value = details["content_tokens"]
    return value if type(value) is int and 0 <= value <= _MAX_METER_VALUE else None


_GATEWAY_TIMING_HEADERS = {
    "publish_ms": "x-queue-publish-time",
    "result_wait_ms": "x-queue-wait-time",
    "worker_queue_ms_max": "x-queue-time",
    "worker_inference_ms_max": "x-inference-time",
    "worker_tokenization_ms_max": "x-tokenization-time",
    "worker_postprocessing_ms_max": "x-postprocessing-time",
    "worker_payload_fetch_ms_max": "x-payload-fetch-time",
}


def parse_gateway_timing(headers: Any) -> GatewayTimingInfo | None:
    """Read bounded nonnegative decimal timing headers without inventing totals."""
    timing: dict[str, float] = {}
    for field, header in _GATEWAY_TIMING_HEADERS.items():
        value = _header_value(headers, header)
        if (
            not isinstance(value, str)
            or not 0 < len(value) <= 64
            or re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value) is None
        ):
            continue
        parsed = float(value)
        if math.isfinite(parsed):
            timing[field] = parsed
    return cast("GatewayTimingInfo", timing) if timing else None


def attach_gateway_timing(results: Sequence[EncodeResult], headers: Any) -> None:
    """Attach detached terminal-response timing without altering body timing."""
    timing = parse_gateway_timing(headers)
    if timing is not None:
        for result in results:
            result["gateway_timing"] = timing.copy()


def settled_charge_from_usage(usage: Any) -> tuple[int, str] | None:
    """The settled charge carried by one ``usage`` block (#2434).

    Returns ``(credits_charged, rate_book_version)`` only when the block
    carries BOTH — a charge with no book version cannot be reconciled, and a
    version with no charge describes nothing. Anything malformed is treated as
    absent.
    """
    if not isinstance(usage, Mapping):
        return None
    credits = usage.get("credits_charged")
    version = usage.get("rate_book_version")
    if not isinstance(credits, int) or isinstance(credits, bool) or credits < 0:
        return None
    if not isinstance(version, str) or not version:
        return None
    return credits, version


def cached_prompt_tokens_from_usage(usage: Any) -> int | None:
    """Prompt tokens served from the engine's prefix cache, or ``None``.

    Reads ``usage.prompt_tokens_details.cached_tokens``. Anything malformed is
    treated as absent.
    """
    if not isinstance(usage, Mapping):
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, Mapping):
        return None
    cached = details.get("cached_tokens")
    if not isinstance(cached, int) or isinstance(cached, bool) or cached < 0:
        return None
    return cached


def reasoning_tokens_from_usage(usage: Any) -> int | None:
    """Completion tokens the model spent on reasoning, or ``None``.

    Reads ``usage.completion_tokens_details.reasoning_tokens``. Anything
    malformed is treated as absent.
    """
    if not isinstance(usage, Mapping):
        return None
    details = usage.get("completion_tokens_details")
    if not isinstance(details, Mapping):
        return None
    reasoning = details.get("reasoning_tokens")
    if not isinstance(reasoning, int) or isinstance(reasoning, bool) or reasoning < 0:
        return None
    return reasoning


def _settled_charge_from_body(body: Any) -> tuple[int, str] | None:
    """The settled charge from a response envelope's ``usage`` block (#2434)."""
    if not isinstance(body, Mapping):
        return None
    return settled_charge_from_usage(body.get("usage"))


def valid_stream_request_id(value: Any) -> str | None:
    """Return ``value`` when it is a well-formed request id, else ``None``.

    Same rules as ``parse_request_metadata`` (non-empty visible ASCII without
    surrounding whitespace, bounded length). Stream error chunks carry the id
    in-band; a malformed value must be dropped BEFORE it is placed on a
    synthetic HTTP header, where non-ASCII would raise ``UnicodeEncodeError``
    inside HTTPX and bypass the retry path (#3136).
    """
    if (
        isinstance(value, str)
        and 0 < len(value) <= _MAX_REQUEST_ID_LENGTH
        and value == value.strip()
        and value.isascii()
        and value.isprintable()
    ):
        return value
    return None


def parse_request_metadata(headers: Any, body: Any = None) -> RequestMetadata | None:
    """Parse optional metadata from one terminal response.

    Malformed fields are omitted independently. Integer meter headers must be
    canonical non-negative unsigned decimal values; request ids must be
    non-empty visible ASCII without surrounding whitespace. If no valid fields
    remain, no metadata is attached.

    Native body meters are used only when no meter header is present. Header
    readings stay separate, including incomplete or invalid observations.

    ``body`` is the decoded response envelope, when the caller has one. The
    settled charge is read from its ``usage`` block FIRST and falls back to the
    ``x-sie-credits-debited`` header, which is the only source on a gateway
    that predates in-body surfacing (#2434). The two always agree when both are
    present; the body additionally names the rate book, which no header does.
    """
    metadata: RequestMetadata = {}

    request_id = _header_value(headers, REQUEST_ID_HEADER)
    if (
        isinstance(request_id, str)
        and 0 < len(request_id) <= _MAX_REQUEST_ID_LENGTH
        and request_id == request_id.strip()
        and request_id.isascii()
        and request_id.isprintable()
    ):
        metadata["id"] = request_id

    usage: RequestUsage = {}
    input_tokens = _parse_request_meter(headers, body, "input_tokens")
    pairs = _parse_request_meter(headers, body, "pairs")
    content_input_tokens = _parse_request_meter(headers, body, "content_input_tokens")
    images = _parse_request_meter(headers, body, "images")
    pages = _parse_request_meter(headers, body, "pages")
    output_tokens = _parse_request_meter(headers, body, "output_tokens")
    audio_ms = _parse_request_meter(headers, body, "audio_ms")
    if input_tokens is not None:
        usage["input_tokens"] = input_tokens
    if pairs is not None:
        usage["pairs"] = pairs
    if content_input_tokens is not None:
        usage["content_input_tokens"] = content_input_tokens
    if images is not None:
        usage["images"] = images
    if pages is not None:
        usage["pages"] = pages
    if output_tokens is not None:
        usage["output_tokens"] = output_tokens
    if audio_ms is not None:
        usage["audio_ms"] = audio_ms

    settled = _settled_charge_from_body(body)
    if settled is not None:
        credits_charged, rate_book_version = settled
        usage["credits_charged"] = credits_charged
        usage["rate_book_version"] = rate_book_version
        metadata["credits_debited"] = credits_charged
        metadata["rate_book_version"] = rate_book_version
        credits_decimal = parse_credits_decimal(body["usage"].get("credits_charged_decimal"))
        if credits_decimal is not None:
            usage["credits_charged_decimal"] = credits_decimal
            metadata["credits_debited_decimal"] = credits_decimal
    else:
        credits_debited = _parse_nonnegative_meter_header(headers, CREDITS_DEBITED_HEADER)
        if credits_debited is not None:
            metadata["credits_debited"] = credits_debited
            credits_decimal = parse_credits_decimal(_header_value(headers, CREDITS_DEBITED_DECIMAL_HEADER))
            if credits_decimal is not None:
                metadata["credits_debited_decimal"] = credits_decimal

    if usage:
        metadata["usage"] = usage

    execution_identity_sha256 = _header_value(headers, EXECUTION_IDENTITY_SHA256_HEADER)
    if (
        isinstance(execution_identity_sha256, str)
        and len(execution_identity_sha256) == 64
        and all(char in "0123456789abcdef" for char in execution_identity_sha256)
    ):
        metadata["execution_identity_sha256"] = execution_identity_sha256

    execution_binding_sha256 = _header_value(headers, EXECUTION_BINDING_SHA256_HEADER)
    if (
        isinstance(execution_binding_sha256, str)
        and len(execution_binding_sha256) == 64
        and all(char in "0123456789abcdef" for char in execution_binding_sha256)
    ):
        metadata["execution_binding_sha256"] = execution_binding_sha256

    served_by = _header_value(headers, SERVED_BY_HEADER)
    runtime_instance = _header_value(headers, "X-SIE-Runtime-Instance")
    if isinstance(runtime_instance, str) and re.fullmatch(r"[0-9a-f]{64}", runtime_instance):
        metadata["runtime_instance_id"] = runtime_instance
    if isinstance(served_by, str) and served_by in SERVED_BY_VALUES:
        metadata["served_by"] = served_by
    upstream = _header_value(headers, UPSTREAM_HEADER)
    if isinstance(upstream, str) and UPSTREAM_NAME_PATTERN.fullmatch(upstream):
        metadata["upstream"] = upstream
    fallback_reason = _header_value(headers, FALLBACK_REASON_HEADER)
    if isinstance(fallback_reason, str) and fallback_reason in FALLBACK_REASONS:
        metadata["fallback_reason"] = fallback_reason
    fallback_error = _header_value(headers, FALLBACK_ERROR_HEADER)
    if isinstance(fallback_error, str) and FALLBACK_ERROR_PATTERN.fullmatch(fallback_error):
        metadata["fallback_error"] = fallback_error

    return metadata or None


def _terminal_response_diagnostic(response: _HttpResponse) -> str:
    """Describe a terminal response without copying attacker-controlled values."""
    raw_content_type = _header_value(response.headers, "content-type")
    content_type = "unknown"
    if isinstance(raw_content_type, str):
        candidate = raw_content_type.partition(";")[0].strip().lower()
        if candidate in _CONTENT_SAFE_MEDIA_TYPES:
            content_type = candidate
        elif _HTTP_MEDIA_TYPE.fullmatch(candidate):
            content_type = "other"
    return f"status={response.status_code}, content_type={content_type}, body_bytes={len(response.content)}"


def parse_terminal_json_object(response: _HttpResponse, *, owner: str) -> dict[str, Any]:
    """Parse one successful terminal JSON object with content-safe diagnostics."""
    request = parse_request_metadata(response.headers)
    diagnostic = _terminal_response_diagnostic(response)

    if not 200 <= response.status_code < 300:
        msg = f"Unexpected {owner} HTTP response ({diagnostic})"
        raise RequestError(msg, status_code=response.status_code, request=request)

    malformed = False
    try:
        data = response.json()
    except (TypeError, ValueError, RecursionError):
        # Raise only after the parser exception context has been cleared. JSON
        # decoder exceptions can retain the raw response body (for example in
        # JSONDecodeError.doc), which must never escape through chaining. JSON
        # nested too deeply to decode raises RecursionError.
        malformed = True
        data = None
    if malformed:
        msg = f"Malformed {owner} JSON response ({diagnostic})"
        raise RequestError(msg, status_code=response.status_code, request=request)
    if not isinstance(data, dict):
        msg = f"Unexpected {owner} response shape: {type(data).__name__} ({diagnostic})"
        raise RequestError(msg, status_code=response.status_code, request=request)
    return data


def raise_if_not_success(response: _HttpResponse, *, owner: str) -> None:
    """Raise :class:`RequestError` for a reply without a 2xx status, such as a redirect."""
    if not 200 <= response.status_code < 300:
        msg = f"Unexpected {owner} HTTP response ({_terminal_response_diagnostic(response)})"
        raise RequestError(msg, status_code=response.status_code, request=parse_request_metadata(response.headers))


def dump_json(body: Any) -> str:
    """A request body as JSON, with the options of httpx's ``json=``. NaN and infinity are refused."""
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def parse_json_reply(response: _HttpResponse, *, owner: str) -> Any:
    """A successful reply's JSON body, of any shape.

    A reply without a 2xx status, or whose body is not JSON or is nested too
    deeply to decode, raises :class:`RequestError` as
    :func:`parse_terminal_json_object` does. The decoder's error, which can
    hold the body, is neither chained nor kept as the context.
    """
    raise_if_not_success(response, owner=owner)
    malformed = False
    try:
        data = response.json()
    except (TypeError, ValueError, RecursionError):
        malformed = True
        data = None
    if malformed:
        msg = f"Malformed {owner} JSON response ({_terminal_response_diagnostic(response)})"
        raise RequestError(msg, status_code=response.status_code, request=parse_request_metadata(response.headers))
    return data


def parse_model_list(response: _HttpResponse) -> list[ModelInfo]:
    """The models of a ``GET /v1/models`` reply. A reply without a list of them raises :class:`RequestError`."""
    models = parse_terminal_json_object(response, owner="models").get("models")
    if not isinstance(models, list):
        msg = f"Malformed models response: models is not a list ({_terminal_response_diagnostic(response)})"
        raise RequestError(msg, status_code=response.status_code, request=parse_request_metadata(response.headers))
    return models


def watch_message_data(message: str | bytes, base_url: str, websocket_url: str) -> Any:
    """A ``watch()`` message decoded as UTF-8 JSON.

    A message that is not UTF-8, not JSON or nested too deeply to decode
    raises :class:`SIEConnectionError`. The decoder's error, which can hold
    the message, is neither chained nor kept as the context.
    """
    try:
        return json.loads(message.decode("utf-8") if isinstance(message, bytes) else message)
    except (ValueError, RecursionError) as e:
        failure = e
    raise SIEConnectionError(
        transport_failure_message(failure, "GET", base_url, websocket_url, summary="WebSocket error")
    )


def parse_terminal_msgpack_object(response: _HttpResponse, *, owner: str) -> dict[str, Any]:
    """Parse one successful terminal MessagePack object with content-safe diagnostics."""
    request = parse_request_metadata(response.headers)
    diagnostic = _terminal_response_diagnostic(response)

    if not 200 <= response.status_code < 300:
        msg = f"Unexpected {owner} HTTP response ({diagnostic})"
        raise RequestError(msg, status_code=response.status_code, request=request)

    malformed = False
    try:
        data = unpack_msgpack(response.content, numeric_arrays=True)
    except (TypeError, ValueError, UnpackException):
        # Raise only after the parser exception context has been cleared.
        # MessagePack exceptions can retain decoded or trailing body content,
        # which must never escape through exception chaining.
        malformed = True
        data = None
    if malformed:
        msg = f"Malformed {owner} MessagePack response ({diagnostic})"
        raise RequestError(msg, status_code=response.status_code, request=request)
    if not isinstance(data, dict):
        msg = f"Unexpected {owner} response shape: {type(data).__name__} ({diagnostic})"
        raise RequestError(msg, status_code=response.status_code, request=request)
    return data


def attach_request_metadata(results: Sequence[Any], headers: Any, body: Any = None) -> None:
    """Attach detached request-scoped metadata to one or more results.

    ``body`` is the decoded response envelope when the caller has one, so the
    settled charge comes from its ``usage`` block rather than the header
    (#2434).
    """
    metadata = parse_request_metadata(headers, body)
    if metadata is None:
        return
    for result in results:
        detached = dict(metadata)
        if "usage" in metadata:
            detached["usage"] = dict(metadata["usage"])
        result["request"] = detached


def normalize_error_code(code: str | None) -> str | None:
    if code == "provisioning":
        return PROVISIONING_ERROR_CODE
    return code


def get_error_code(response: _HttpResponse) -> str | None:
    """Extract error code from response body.

    Args:
        response: HTTP response to parse.

    Returns:
        Error code string, or None if not found.
    """
    header_code = _header_value(response.headers, SIE_ERROR_CODE_HEADER)
    if isinstance(header_code, str) and safe_label(header_code):
        return safe_label(header_code)

    detail = get_error_detail(response)
    if detail is None:
        return None
    code = detail.get("code")
    return normalize_error_code(safe_label(code)) if isinstance(code, str) else None


def pool_error_message(response: _HttpResponse) -> str:
    """The message of a pool error reply.

    That is ``detail`` when it is a string, as FastAPI sends it, or its
    ``message`` when it is an object. Any other JSON body is shown whole, and
    a body that is not JSON, or nested too deeply to decode, as text. The
    message is cleaned and capped by ``server_text``.
    """
    try:
        data = response.json()
    except (ValueError, RecursionError):
        return server_text(response.text)
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, str):
        return server_text(detail)
    if isinstance(detail, dict) and "message" in detail:
        return server_text(detail["message"])
    return server_text(data)


def pool_reply(response: _HttpResponse) -> dict[str, Any] | None:
    """A pool success reply, or ``None`` when its body is not a JSON object or is nested too deeply to decode."""
    try:
        data = response.json()
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def pool_state(reply: dict[str, Any]) -> str:
    """The pool state in a success reply, or ``"unknown"`` when it has none."""
    status = reply.get("status")
    state = status.get("state") if isinstance(status, dict) else None
    return "unknown" if state is None else str(state)


def get_error_detail(response: _HttpResponse) -> dict[str, Any] | None:
    """Extract the full error-detail dict from a response body.

    Returns the nested ``error``/``detail`` object so callers can read
    auxiliary fields like ``error_class``, ``permanent``, ``attempts``
    (carried by ``MODEL_LOAD_FAILED`` responses) without re-parsing.

    Returns ``None`` if the body has no recognised error detail or it is
    not a dict.
    """
    try:
        if MSGPACK_CONTENT_TYPE in response.headers.get("content-type", ""):
            data = unpack_msgpack(response.content, numeric_arrays=False)
        else:
            data = response.json()

        if "error" in data:
            error = data["error"]
            if isinstance(error, dict):
                return error
            return None
        if "detail" in data:
            detail = data["detail"]
            if isinstance(detail, dict):
                return detail
    except (ValueError, KeyError, TypeError, UnpackException, RecursionError):
        # Malformed error body, or JSON nested too deeply to decode — caller
        # treats as "no detail" and falls back.
        pass
    return None


def get_error_param(response: _HttpResponse) -> str | None:
    """Return the exact field name from a typed error envelope, if present."""
    detail = get_error_detail(response)
    if detail is None:
        return None
    param = detail.get("param")
    return safe_label(param) if isinstance(param, str) else None


def raise_if_model_load_failed(response: _HttpResponse, model: str | None = None) -> None:
    """Raise :class:`ModelLoadFailedError` if the response is 502 ``MODEL_LOAD_FAILED``.

    Used by the SDK retry loops to short-circuit *before* checking the
    ``MODEL_LOADING`` retry budget. The server returns this on the very
    first request when it has a recorded terminal failure for the
    model, so the caller should fail fast instead of retrying for 15
    minutes.

    Args:
        response: HTTP response to inspect.
        model: Model name for inclusion in the raised error.

    Raises:
        ModelLoadFailedError: If the response is a 502 carrying the
            ``MODEL_LOAD_FAILED`` error code.
    """
    if response.status_code != 502:
        return
    detail = get_error_detail(response)
    if detail is None:
        return
    if detail.get("code") != MODEL_LOAD_FAILED_ERROR_CODE:
        return
    error_class = detail.get("error_class")
    permanent = bool(detail.get("permanent", True))
    attempts_raw = detail.get("attempts", 1)
    # Defensive: a malformed/buggy server payload (e.g. ``"attempts": "n/a"``,
    # ``"inf"``, ``-5``) must not crash the retry loop or expose nonsense
    # values upstream. Coerce best-effort, then clamp to a sane minimum of 1.
    # OverflowError (from float('inf')) and any other exception fall back
    # to 1 so malformed payloads always degrade safely.
    try:
        if isinstance(attempts_raw, int | float | str):
            attempts = int(attempts_raw)
        else:
            attempts = 1
    except (TypeError, ValueError, OverflowError):
        attempts = 1
    attempts = max(attempts, 1)
    message = server_text(detail.get("message") or f"Model '{safe_label(str(model))}' failed to load")
    raise ModelLoadFailedError(
        message,
        model=model,
        error_class=safe_label(str(error_class)) if error_class is not None else None,
        permanent=permanent,
        attempts=attempts,
        param=get_error_param(response),
        request=parse_request_metadata(response.headers),
    )


def raise_if_input_too_long(response: _HttpResponse, model: str | None = None) -> None:
    """Raise :class:`InputTooLongError` if the response is 400 ``INPUT_TOO_LONG``.

    Used by the extract path to surface token-budget overruns as a
    typed exception (so callers can catch :class:`InputTooLongError`
    specifically) instead of relying on a generic
    :class:`RequestError` + string-matching the ``code``.

    Args:
        response: HTTP response to inspect.
        model: Model name for inclusion in the raised error.

    Raises:
        InputTooLongError: If the response is a 400 carrying the
            ``INPUT_TOO_LONG`` error code.
    """
    if response.status_code != HTTP_CLIENT_ERROR:
        return
    detail = get_error_detail(response)
    if detail is None:
        return
    if detail.get("code") != INPUT_TOO_LONG_ERROR_CODE:
        return
    message = server_text(detail.get("message") or "Input exceeds the model's maximum token capacity")
    raise InputTooLongError(
        message,
        model=model,
        param=get_error_param(response),
        request=parse_request_metadata(response.headers),
    )


def handle_error(response: _HttpResponse) -> NoReturn:
    """Handle error response from server.

    Always raises — every path terminates in a typed exception. Declared
    ``NoReturn`` so callers (and the type checker) know a call terminates
    control flow, e.g. the admission-ladder give-up paths.

    Raises:
        RateLimitError: For 429 responses (retry budget already spent by the
            caller, or a direct terminal path).
        InsufficientCreditsError / SpendLimitError: For 402 credit/spend
            failures (terminal — never retried).
        AccountInactiveError: For 403 account suspended / pending review
            (terminal — never retried).
        RelayUnavailableError: For 403 SIE Relay refusals (terminal — never
            retried).
        AccountStateUnavailableError: For 503 ACCOUNT_STATE_UNAVAILABLE.
        RequestError: For other 4xx responses.
        ServerError: For other 5xx responses.
    """
    code = None
    param = None
    message = f"HTTP {response.status_code}"
    fields: dict[str, Any] = {}

    try:
        # Try msgpack first
        if MSGPACK_CONTENT_TYPE in response.headers.get("content-type", ""):
            data = unpack_msgpack(response.content, numeric_arrays=False)
        else:
            data = response.json()

        if "error" in data:
            error = data["error"]
            if isinstance(error, dict):
                fields = error
                code = error.get("code")
                message = error.get("message", message)
                error_param = error.get("param")
                param = error_param if isinstance(error_param, str) else None
            else:
                # error is a string, use it as the message
                message = str(error)
        elif "detail" in data:
            detail = data["detail"]
            if isinstance(detail, dict):
                fields = detail
                code = detail.get("code")
                message = detail.get("message", str(detail))
                detail_param = detail.get("param")
                param = detail_param if isinstance(detail_param, str) else None
            else:
                message = str(detail)
    except (ValueError, KeyError, TypeError, UnpackException, RecursionError):
        # Fall back to raw text, also for JSON nested too deeply to decode
        message = response.text or message
    message = server_text(message)

    # The code and the param are server text too, kept as their types.
    header_code = _header_value(response.headers, SIE_ERROR_CODE_HEADER)
    if isinstance(header_code, str) and safe_label(header_code):
        code = safe_label(header_code)
    else:
        code = normalize_error_code(safe_label(code) if isinstance(code, str) else code)
    if param is not None:
        param = safe_label(param)

    request = parse_request_metadata(response.headers)

    # Fallback dispatch — ``model`` is only attached by the helper-style
    # short-circuit (``raise_if_input_too_long``) on the extract path.
    if response.status_code == HTTP_SERVICE_UNAVAILABLE and code == PROVISIONING_ERROR_CODE:
        raise ProvisioningError(message, retry_after=get_retry_after(response), param=param, request=request)
    if response.status_code == HTTP_CLIENT_ERROR and code == INPUT_TOO_LONG_ERROR_CODE:
        raise InputTooLongError(message, param=param, request=request)
    # Rate limit (pass-2 audit B1). Retried on the admission ladder in the
    # buffered loops; a give-up there raises RateLimitError directly. This arm
    # covers the terminal paths (streaming, list_models, estimate, …) so a 429
    # is always a typed RateLimitError rather than a generic RequestError.
    if response.status_code == HTTP_TOO_MANY_REQUESTS:
        raise RateLimitError(message, code=code, retry_after=get_retry_after(response), param=param, request=request)
    # Terminal credit / account failures (pass-2 audit B3). 402/403 are NEVER
    # retried — they have no arm on any retry ladder, so they surface here on
    # the first response. Unrecognised 402/403 codes stay generic RequestError.
    if response.status_code == HTTP_PAYMENT_REQUIRED:
        if code == INSUFFICIENT_CREDITS_ERROR_CODE:
            raise InsufficientCreditsError(message, param=param, request=request)
        if code == KEY_SPEND_LIMIT_EXCEEDED_ERROR_CODE:
            raise SpendLimitError(message, param=param, request=request)
    if response.status_code == HTTP_FORBIDDEN and code in (
        ACCOUNT_SUSPENDED_ERROR_CODE,
        ACCOUNT_PENDING_REVIEW_ERROR_CODE,
    ):
        raise AccountInactiveError(message, code=code, param=param, request=request)
    if response.status_code == HTTP_FORBIDDEN and code in RELAY_UNAVAILABLE_ERROR_CODES:
        key_region = fields.get("key_region")
        deployment_region = fields.get("deployment_region")
        raise RelayUnavailableError(
            message,
            code=code,
            key_region=safe_label(key_region) if isinstance(key_region, str) else None,
            deployment_region=safe_label(deployment_region) if isinstance(deployment_region, str) else None,
            param=param,
            request=request,
        )
    if response.status_code == HTTP_SERVICE_UNAVAILABLE and code == ACCOUNT_STATE_UNAVAILABLE_ERROR_CODE:
        raise AccountStateUnavailableError(message, retry_after=get_retry_after(response), param=param, request=request)
    if response.status_code >= HTTP_SERVER_ERROR:
        raise ServerError(
            message,
            code=code,
            status_code=response.status_code,
            param=param,
            request=request,
            retry_after=get_retry_after(response),
        )
    raise RequestError(message, code=code, status_code=response.status_code, param=param, request=request)


@dataclass(frozen=True)
class AcceptedRequest:
    """A non-idempotent request the server accepted, as its errors name it.

    ``oom_retries`` is the number of ``RESOURCE_EXHAUSTED`` retries the call
    has made so far.
    """

    model: str
    gpu: str | None
    oom_retries: int


def raise_for_accepted_response(response: _HttpResponse, accepted: AcceptedRequest) -> None:
    """Raise the typed error for an error answer to a request the server accepted.

    A response that came back through a Modal continuation answers a request
    the server already accepted. For a non-idempotent request a refusal in it,
    even a ``503 PROVISIONING`` or a ``429`` with ``Retry-After``, is final:
    sending the POST again could run it twice. The error carries what the
    retry ladder's own error would carry. Success and redirects return
    unchanged.
    """
    raise_final_error(
        response,
        model=accepted.model,
        gpu=accepted.gpu,
        oom_retries=accepted.oom_retries,
        why=" when the accepted request answered; it is not sent again",
    )


def raise_final_error(
    response: _HttpResponse,
    *,
    model: str,
    gpu: str | None,
    oom_retries: int,
    why: str = "; the server says not to retry",
) -> None:
    """Raise the typed error for an error answer that is not retried.

    ``why`` ends the message of a capacity error. Success and redirects return
    unchanged.
    """
    if response.status_code < HTTP_CLIENT_ERROR:
        return
    raise_if_model_load_failed(response, model=model)
    code = get_error_code(response)
    request = parse_request_metadata(response.headers)
    label = safe_label(model)
    if response.status_code == HTTP_SERVICE_UNAVAILABLE and code == PROVISIONING_ERROR_CODE:
        gpu_label = safe_label(str(gpu))
        msg = f"No capacity for GPU '{gpu_label}'{why}"
        raise ProvisioningError(
            msg,
            gpu=gpu,
            retry_after=get_retry_after(response),
            param=get_error_param(response),
            request=request,
        )
    if response.status_code == HTTP_SERVICE_UNAVAILABLE and code == MODEL_LOADING_ERROR_CODE:
        msg = f"Model '{label}' was still loading{why}"
        raise ModelLoadingError(msg, model=model, request=request, retry_after=get_retry_after(response))
    if response.status_code == HTTP_SERVICE_UNAVAILABLE and code == RESOURCE_EXHAUSTED_ERROR_CODE:
        msg = f"Server out of memory for '{label}'{why}"
        raise ResourceExhaustedError(
            msg,
            model=model,
            retries=oom_retries,
            param=get_error_param(response),
            request=request,
            retry_after=get_retry_after(response),
        )
    try:
        handle_error(response)
    except InputTooLongError as exc:
        # INPUT_TOO_LONG comes in the body or, on the OpenAI-compatible
        # routes, only in X-SIE-Error-Code. handle_error reads both but does
        # not know the model.
        exc.model = model
        raise


def continuation_deadline(
    *, start_time: float, budget_s: float, redirected_at: float, read_s: float, final_attempt: bool
) -> float:
    """The monotonic time after which no continuation fetch is made or waited for.

    Before any capacity wait this is the end of the budget. The attempt sent
    after a capacity wait has its result fetched until one read timeout after
    the later of the end of the budget and ``redirected_at``, when the 303
    that started the continuation arrived. That is never before the attempt
    was sent. The server sends that 303 about 150 s after it receives the
    request, so counting from the send could leave little time to fetch the
    result. A result
    that keeps redirecting does not move the deadline.
    """
    budget_end = start_time + budget_s
    if not final_attempt:
        return budget_end
    return max(budget_end, redirected_at) + read_s


def continuation_timeout(budget_s: float, read_s: float, *, final_attempt: bool) -> ProvisioningError:
    """The error for a continuation deadline that ran out, between fetches or during one."""
    if not final_attempt:
        return ProvisioningError(f"Provision timeout ({budget_s:.1f}s) exceeded while awaiting request result")
    msg = (
        f"Provision timeout ({budget_s:.1f}s) exceeded, and the accepted request's result did not arrive "
        f"within one read timeout ({read_s:.1f}s) after the later of its first redirect and the end of the budget"
    )
    return ProvisioningError(msg)


def provisioning_retry_delay(
    response: _HttpResponse,
    *,
    gpu: str | None,
    wait_for_capacity: bool,
    start_time: float,
    timeout: float,
) -> float:
    """Return a retry delay for ``503 PROVISIONING`` or raise ``ProvisioningError``."""
    retry_after = get_retry_after(response)
    param = get_error_param(response)
    if not wait_for_capacity:
        msg = f"No capacity available for GPU '{gpu}'. Server is provisioning."
        raise ProvisioningError(
            msg, gpu=gpu, retry_after=retry_after, param=param, request=parse_request_metadata(response.headers)
        )
    elapsed = time.monotonic() - start_time
    if elapsed >= timeout:
        msg = f"Provisioning timeout after {elapsed:.1f}s waiting for GPU '{gpu}'"
        raise ProvisioningError(
            msg, gpu=gpu, retry_after=retry_after, param=param, request=parse_request_metadata(response.headers)
        )
    remaining = timeout - elapsed
    return min(retry_after_or_default(retry_after, apply_jitter(min(DEFAULT_RETRY_DELAY_S, remaining))), remaining)


def is_backpressure_503(response: _HttpResponse) -> bool:
    """Whether a 503 is a retryable pre-dispatch backpressure rejection."""
    if response.status_code != HTTP_SERVICE_UNAVAILABLE:
        return False
    code = get_error_code(response)
    if code in BACKPRESSURE_503_ERROR_CODES:
        return True
    return code in RETRY_AFTER_GATED_503_ERROR_CODES and get_retry_after(response) is not None


def admission_retry_delay(
    response: _HttpResponse,
    *,
    start_time: float,
    timeout: float,
) -> float | None:
    """Delay before retrying a pre-execution admission rejection, or ``None``
    when the response is not a retryable admission signal (the caller then
    falls through to its existing terminal handling).

    Handles the pass-2 audit backpressure/billing signals that are safe to
    retry because NO work has been published to the queue yet — they are
    admission decisions the gateway/self-hosted server makes *before*
    dispatch, so retrying is idempotent even on the non-idempotent generate
    paths:

    * ``429 TOO_MANY_REQUESTS`` (code ``RATE_LIMIT``, B1) — per-key/per-account
      rate limiting. On give-up (``provision_timeout_s`` budget spent) raises a
      typed :class:`RateLimitError` carrying the last ``Retry-After``.
    * ``503 BILLING_CAPACITY_UNAVAILABLE`` (B2 — a gateway-local billing-family
      cap, NOT customer credit exhaustion) and ``503 QUEUE_FULL`` (B7 —
      self-hosted queue backpressure, #3180). On give-up raises the server's
      terminal 503 verbatim via :func:`handle_error` (a :class:`ServerError`
      preserving the code).
    * ``503 QUEUE_UNAVAILABLE`` / ``transport_failure`` carrying a usable
      ``Retry-After``: the gateway rejected the publish under queue
      backpressure. Without the hint these codes stay terminal. The give-up
      matches the previous arm.
    * ``503 KEY_STATE_UNAVAILABLE`` carrying a usable ``Retry-After``: SIE
      Cloud has not yet decided whether the API key is valid, for example on
      the first request with a key created moments ago. Without the hint it
      stays terminal. The give-up matches the previous arm.

    ``packages/wire-fixtures/retry_classification.json`` pins these
    decisions for both SDKs.

    Retry timing mirrors :func:`provisioning_retry_delay`: the server-supplied
    ``Retry-After`` is honored as :func:`retry_after_or_default` describes, and
    the SDK's own fallback default is jittered. Give-up mirrors ``next_oom_retry_delay``: when the budget is
    spent OR the next wait would consume the rest of it (leaving no room for the
    retried request to run), the typed root cause is surfaced NOW instead of
    sleeping the budget away and letting the outer loop's ``remaining <= 0``
    guard mask it as a ``ProvisioningError``.

    IMPORTANT: 402/403 credit/account failures are deliberately NOT handled
    here. They are terminal and must never be retried; :func:`handle_error`
    maps them to typed exceptions on the first response.
    """
    status = response.status_code
    if status == HTTP_TOO_MANY_REQUESTS:
        retry_after = get_retry_after(response)
        elapsed = time.monotonic() - start_time
        remaining = timeout - elapsed
        delay = retry_after_or_default(retry_after, apply_jitter(min(RATE_LIMIT_DEFAULT_DELAY_S, remaining)))
        if remaining <= 0 or delay >= remaining:
            msg = f"Rate limited (429); retry budget ({timeout:.1f}s) exhausted after {elapsed:.1f}s"
            raise RateLimitError(
                msg,
                retry_after=retry_after,
                param=get_error_param(response),
                request=parse_request_metadata(response.headers),
            )
        return delay
    if status == HTTP_SERVICE_UNAVAILABLE and is_backpressure_503(response):
        retry_after = get_retry_after(response)
        elapsed = time.monotonic() - start_time
        remaining = timeout - elapsed
        delay = retry_after_or_default(retry_after, apply_jitter(min(BACKPRESSURE_503_DEFAULT_DELAY_S, remaining)))
        if remaining <= 0 or delay >= remaining:
            # Budget spent (or the next wait would consume it): surface the
            # server's terminal 503 (ServerError, code preserved) now.
            # ``handle_error`` is NoReturn.
            handle_error(response)
        return delay
    return None


def submit_retry_delay(response: _HttpResponse, *, start_time: float, timeout: float) -> float | None:
    """Delay before sending a refused job or batch submit again, or ``None``.

    A submit is not idempotent. Only a 503 with a code in
    :data:`SUBMIT_RETRY_503_ERROR_CODES` and a usable ``Retry-After`` is
    retried, because the gateway sends that before it accepts anything, and only
    if the server does not forbid it (:func:`must_not_be_retried`). The wait
    and the give-up are those of :func:`admission_retry_delay`: once the next
    wait does not fit in ``timeout``, the response is raised as it is.
    """
    if (
        response.status_code != HTTP_SERVICE_UNAVAILABLE
        or get_error_code(response) not in SUBMIT_RETRY_503_ERROR_CODES
        or get_retry_after(response) is None
        or must_not_be_retried(response)
    ):
        return None
    return admission_retry_delay(response, start_time=start_time, timeout=timeout)


def next_stream_retry_delay(
    response: _HttpResponse,
    *,
    model: str,
    gpu: str | None,
    wait_for_capacity: bool,
    start_time: float,
    timeout: float,
    oom_retries: int,
    max_oom_retries: int,
) -> tuple[float, int]:
    """Decide whether to retry an opened streaming response with a non-2xx status.

    Shared by the sync and async streaming surfaces so the pre-stream
    provisioning rules stay identical to the buffered ``generate()``. The
    caller opens the stream, and on a non-200 status buffers the body
    (``response.read()`` / ``await response.aread()``) and calls this — the
    body must already be available so :func:`get_error_code` can inspect it.

    Returns ``(delay_seconds, new_oom_retries)`` to sleep-then-retry, or
    raises a terminal error. Only explicit pre-execution signals are retried
    (503 PROVISIONING / MODEL_LOADING / RESOURCE_EXHAUSTED and the admission
    rejections handled by :func:`admission_retry_delay`); a 504 and any
    other error are terminal —
    streaming generation is non-idempotent, so a post-publish retry could
    double-bill. A response that the server says not to retry is terminal too.
    """
    elapsed = time.monotonic() - start_time
    status = response.status_code

    # Non-retryable load failure / oversized input short-circuits (these
    # read the buffered body and raise their own typed errors).
    raise_if_model_load_failed(response, model=model)
    raise_if_input_too_long(response, model=model)
    # A 504 is final as it is, with a message of its own below.
    if status != HTTP_GATEWAY_TIMEOUT and must_not_be_retried(response):
        raise_final_error(response, model=model, gpu=gpu, oom_retries=oom_retries)

    if status == HTTP_SERVICE_UNAVAILABLE:
        code = get_error_code(response)
        if code == PROVISIONING_ERROR_CODE:
            delay = provisioning_retry_delay(
                response,
                gpu=gpu,
                wait_for_capacity=wait_for_capacity,
                start_time=start_time,
                timeout=timeout,
            )
            return delay, oom_retries
        if code == MODEL_LOADING_ERROR_CODE:
            if not wait_for_capacity:
                raise model_loading_not_waited(response, model=model)
            retry_after = get_retry_after(response)
            delay = capacity_retry_delay(
                retry_after_or_default(retry_after, MODEL_LOADING_DEFAULT_DELAY_S), timeout - elapsed
            )
            if delay is None:
                msg = f"Model loading timeout after {elapsed:.1f}s for '{safe_label(model)}'"
                raise ModelLoadingError(msg, model=model, request=parse_request_metadata(response.headers))
            return delay, oom_retries
        if code == RESOURCE_EXHAUSTED_ERROR_CODE:
            delay: float | None = None
            if wait_for_capacity and oom_retries < max_oom_retries:
                backoff = compute_oom_backoff(get_retry_after(response), oom_retries)
                delay = capacity_retry_delay(backoff, timeout - elapsed)
            if delay is None:
                msg = f"Server out of memory after {oom_retries} retries for '{safe_label(model)}'"
                raise ResourceExhaustedError(
                    msg,
                    model=model,
                    retries=oom_retries,
                    param=get_error_param(response),
                    request=parse_request_metadata(response.headers),
                    retry_after=get_retry_after(response),
                )
            return delay, oom_retries + 1

    admission_delay = admission_retry_delay(response, start_time=start_time, timeout=timeout)
    if admission_delay is not None:
        return admission_delay, oom_retries

    if status == HTTP_GATEWAY_TIMEOUT:
        msg = (
            "Gateway timed out (504) after the request was published to the queue; "
            "a worker may already be generating. Not retried because generation is "
            "non-idempotent (retrying could double-bill)."
        )
        raise ServerError(
            msg,
            code=get_error_code(response),
            status_code=status,
            param=get_error_param(response),
            request=parse_request_metadata(response.headers),
            retry_after=get_retry_after(response),
        )

    if 300 <= status < HTTP_CLIENT_ERROR:
        msg = f"Unexpected HTTP redirect ({_terminal_response_diagnostic(response)})"
        raise RequestError(
            msg,
            status_code=status,
            request=parse_request_metadata(response.headers),
        )

    if status >= HTTP_CLIENT_ERROR:
        handle_error(response)  # always raises

    # A non-200, non-error status with no retry rule — surface rather than
    # silently treat as streamable.
    msg = f"Unexpected status {status} opening stream"
    raise ServerError(
        msg,
        code=get_error_code(response),
        status_code=status,
        param=get_error_param(response),
        request=parse_request_metadata(response.headers),
        retry_after=get_retry_after(response),
    )


def build_chat_body(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    stream: bool,
    max_completion_tokens: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    stop: str | list[str] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any | None = None,
    parallel_tool_calls: bool | None = None,
    response_format: dict[str, Any] | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    n: int | None = None,
    best_of: int | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    logit_bias: dict[str, float] | None = None,
    seed: int | None = None,
    user: str | None = None,
    safety_identifier: str | None = None,
    lora_adapter: str | None | UnsetLora = LORA_UNSET,
    stream_options: dict[str, Any] | None = None,
    include_reasoning: bool | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the ``/v1/chat/completions`` request body (snake_case wire shape).

    Only fields the caller set are included so the gateway applies its own
    defaults for the rest. ``extra_body`` is merged LAST so a caller can still
    override / supply any forward-compat field not yet named on the typed
    surface. LoRA selectors must agree with the typed selection, including
    explicit null; conflicting selectors raise before sending. Shared by the
    sync and async clients.

    Field set mirrors ``packages/sie_gateway/src/handlers/proxy.rs::chat_params_from_json``:
    the gateway rejects unknown keys with 400 ``unsupported_field`` and
    validates ranges (e.g. ``top_logprobs`` in ``[0, 20]``,
    ``logit_bias`` values in ``[-100.0, 100.0]``, ``best_of`` in
    ``[1, 128]``); ``logprobs: true`` is required when ``top_logprobs > 0``.
    """
    body: dict[str, Any] = {"model": model, "messages": list(messages)}
    if stream:
        body["stream"] = True
    optional: dict[str, Any] = {
        "max_completion_tokens": max_completion_tokens,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "stop": stop,
        "tools": tools,
        "tool_choice": tool_choice,
        "parallel_tool_calls": parallel_tool_calls,
        "response_format": response_format,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
        "n": n,
        "best_of": best_of,
        "logprobs": logprobs,
        "top_logprobs": top_logprobs,
        "logit_bias": logit_bias,
        "seed": seed,
        "user": user,
        "safety_identifier": safety_identifier,
        "stream_options": stream_options,
        "include_reasoning": include_reasoning,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    if lora_adapter is not LORA_UNSET:
        body["lora_adapter"] = lora_adapter
    return merge_lora_extra_body(body, extra_body)


def build_responses_body(
    model: str,
    input: str | Sequence[Mapping[str, Any]],
    *,
    stream: bool = False,
    instructions: str | None = None,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    reasoning: Mapping[str, Any] | None = None,
    text: Mapping[str, Any] | None = None,
    metadata: Mapping[str, str] | None = None,
    prompt_cache_key: str | None = None,
    user: str | None = None,
    safety_identifier: str | None = None,
) -> dict[str, Any]:
    """Assemble the strict ``/v1/responses`` request body.

    The gateway serves Responses statelessly: the full conversation travels
    in ``input`` and nothing is stored. Keeping this builder typed to the
    accepted field set prevents SDK callers from relying on OpenAI fields the
    gateway refuses (stored responses, background mode, hosted tools).
    """
    body: dict[str, Any] = {
        "model": model,
        "input": input if isinstance(input, str) else list(input),
    }
    if stream:
        body["stream"] = True
    optional: dict[str, Any] = {
        "instructions": instructions,
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "tools": list(tools) if tools is not None else None,
        "tool_choice": tool_choice,
        "parallel_tool_calls": parallel_tool_calls,
        "reasoning": reasoning,
        "text": text,
        "metadata": metadata,
        "prompt_cache_key": prompt_cache_key,
        "user": user,
        "safety_identifier": safety_identifier,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    return body


def sse_headers(resolved_gpu: str | None, pool_name: str | None) -> dict[str, str]:
    """Headers for an SSE streaming request (``Accept: text/event-stream``)."""
    headers: dict[str, str] = {
        "content-type": JSON_CONTENT_TYPE,
        "accept": "text/event-stream",
    }
    if resolved_gpu:
        headers["X-SIE-MACHINE-PROFILE"] = resolved_gpu
    if pool_name:
        headers["X-SIE-Pool"] = pool_name
    return headers


def _sse_error_object(chunk: dict[str, Any]) -> dict[str, Any] | None:
    """The error object of an SSE error chunk, or ``None`` for any other chunk."""
    err = chunk.get("error")
    if isinstance(err, str) and err:
        err = {"message": err}
    if chunk.get("type") == "response.failed":
        response = chunk.get("response")
        err = response.get("error") if isinstance(response, dict) else None
        if not isinstance(err, dict):
            err = {}
    return err if isinstance(err, dict) else None


def sse_chunk_raw_message(chunk: dict[str, Any]) -> str:
    """The message of an SSE error chunk as the server sent it.

    An error in the first event is raised through ``handle_error``, which
    cleans and caps it once, so its marker counts the characters the server
    sent. ``sse_chunk_error`` gives the cleaned and capped text.
    """
    err = _sse_error_object(chunk) or {}
    return str(err.get("message") or "stream error")


def sse_chunk_error(chunk: dict[str, Any]) -> tuple[str, str, str | None, int | None] | None:
    """Return ``(code, message, param, retry_after_s)`` for a typed SSE error.

    Both the chat and SIE-native generate surfaces put the error object at the
    top level of the chunk (see ``send_error_chunk`` in
    ``packages/sie_gateway/src/handlers/sse.rs``); a Responses
    ``response.failed`` event carries it as ``response.error``. The additive
    retry hint is trusted only for ``RESOURCE_EXHAUSTED`` and only in the
    engine config's integer ``1..=60`` domain; booleans are integers in
    Python, so exclude them explicitly.
    """
    err = _sse_error_object(chunk)
    if err is not None:
        # A code made only of control characters is no code.
        code = safe_label(str(err.get("code") or "error")) or "error"
        param = err.get("param")
        retry_after_s = err.get("retry_after_s")
        validated_retry_after_s = (
            retry_after_s
            if code == RESOURCE_EXHAUSTED_ERROR_CODE
            and isinstance(retry_after_s, int)
            and not isinstance(retry_after_s, bool)
            and 1 <= retry_after_s <= 60
            else None
        )
        return (
            code,
            server_text(sse_chunk_raw_message(chunk)),
            safe_label(param) if isinstance(param, str) else None,
            validated_retry_after_s,
        )
    return None


def _coerce_token_count(value: Any) -> int:
    """Best-effort coerce a usage token count to a non-negative ``int``.

    The generate-result parser is tolerant of malformed *optional* usage
    fields (mirroring how it silently skips a non-numeric ``ttft_ms`` /
    ``tpot_ms``). A non-numeric token count (``None``, a string, a list,
    …) must NOT crash the parser with an un-wrapped ``ValueError`` /
    ``TypeError`` outside the parser's :class:`RequestError` contract, so
    it degrades to ``0`` instead. ``bool`` is accepted (it is an ``int``
    subclass) and coerces to 0/1. This deliberately does not loosen the
    strict ``model`` / ``text`` checks, which still raise.

    Args:
        value: Raw value pulled from the ``usage`` dict.

    Returns:
        The integer token count, or ``0`` for any non-numeric input.
    """
    # ``math.isfinite`` guards against a non-finite float (``nan`` / ``inf``)
    # which is an ``int``/``float`` instance but blows up ``int()``:
    # ``int(nan)`` -> ``ValueError``, ``int(inf)`` -> ``OverflowError``.
    # Both would escape the parser's ``RequestError``-only contract, so they
    # degrade to ``0`` like any other non-numeric value. ``bool`` is finite
    # and coerces to 0/1 as documented.
    if isinstance(value, (int, float)) and math.isfinite(value):
        return int(value)
    return 0


def _output_arrays(
    item: Mapping[str, Any], kind: str, keys: tuple[str, ...], request: RequestMetadata | None, status_code: int | None
) -> list[np.ndarray] | None:
    """The arrays of one encode output, or ``None`` when the item does not carry it."""
    output = item.get(kind)
    if output is None:
        return None
    arrays = [output.get(key) for key in keys] if isinstance(output, Mapping) else []
    if len(arrays) != len(keys) or not all(isinstance(array, np.ndarray) for array in arrays):
        msg = f"Malformed encode response: {kind} does not hold the arrays {', '.join(keys)}"
        raise RequestError(msg, status_code=status_code, request=request)
    return arrays


def parse_encode_results(
    items: Any, *, request: RequestMetadata | None = None, status_code: int | None = None
) -> list[EncodeResult]:
    """Parse encode response items into EncodeResult TypedDicts.

    Extracts numpy arrays from the wire format. Arrays are expected to be
    numpy arrays from msgpack-numpy deserialization.

    Raises:
        RequestError: ``items`` is not a list of objects, or an output lacks
            its arrays. The error carries the given ``request`` metadata and
            ``status_code``.
    """
    if not isinstance(items, list) or not all(isinstance(item, Mapping) for item in items):
        msg = "Malformed encode response: items is not a list of objects"
        raise RequestError(msg, status_code=status_code, request=request)
    results: list[EncodeResult] = []

    for item in items:
        result: EncodeResult = {}

        # Copy id if present
        if "id" in item:
            result["id"] = item["id"]

        # Extract dense embedding (may be None if not requested)
        dense = _output_arrays(item, "dense", ("values",), request, status_code)
        if dense is not None:
            result["dense"] = dense[0]

        # Extract sparse embedding (may be None if not requested)
        sparse = _output_arrays(item, "sparse", ("indices", "values"), request, status_code)
        if sparse is not None:
            result["sparse"] = SparseResult(indices=sparse[0], values=sparse[1])

        # Extract multivector embedding (may be None if not requested)
        multivector = _output_arrays(item, "multivector", ("values",), request, status_code)
        if multivector is not None:
            result["multivector"] = multivector[0]

        # Only an explicit ``True`` is reported; absence means the server did
        # not report truncation for this item.
        if item.get("truncated") is True:
            result["truncated"] = True

        results.append(result)

    return results


def _missing_result_ids(
    results: Sequence[Mapping[str, Any]],
    submitted: Sequence[Any],
) -> list[str] | None:
    """Best-effort ids of submitted items absent from a shortened response.

    Only computed when ids identify every position on both sides: every
    submitted item carries a string ``id`` and every returned item echoes
    one. Otherwise the set difference could mislabel a present-but-unnamed
    item as missing, so the diagnostic degrades to ``None`` (positional
    counts only).

    This runs only while building an exception, so it degrades rather than
    raises: a non-mapping item must not replace the actionable count error
    with an ``AttributeError`` from the diagnostic itself.
    """
    if not all(isinstance(item, Mapping) for item in submitted):
        return None
    submitted_ids = [item.get("id") for item in submitted]
    if not all(isinstance(item_id, str) for item_id in submitted_ids):
        return None
    returned_ids: set[str] = set()
    for result in results:
        result_id = result.get("id", result.get("item_id"))
        if not isinstance(result_id, str):
            return None
        returned_ids.add(result_id)
    missing = [item_id for item_id in submitted_ids if isinstance(item_id, str) and item_id not in returned_ids]
    return missing or None


def validate_batch_result_count(
    results: Sequence[Mapping[str, Any]],
    # `Sequence[Any]`, not `Sequence[Mapping[...]]`: callers pass the
    # single-or-list item argument, whose `Item | list[Item]` union survives
    # the isinstance ternary, and only `len()` is actually required here. The
    # id diagnostic guards element shape at runtime instead.
    submitted: Sequence[Any],
    model: str,
    *,
    operation: str,
    request: RequestMetadata | None = None,
) -> None:
    """Guard the positional batch contract: exactly one result per input item.

    A score answer holds one score per item. Encode and extract are
    positional — callers rely on a 1:1 input↔output
    correspondence: both return ``results[0]`` for a single-item request, and
    batch callers reassemble results by index. The contract can break with an
    HTTP 200 whose ``items`` list is *shorter* than the request: the gateway
    returns mixed-success
    batches as ``200`` carrying only the successful items (a per-item
    server-side failure — e.g. an input exceeding the model's
    ``max_sequence_length`` — is dropped from the body, not surfaced as an
    error envelope). Without this check, that short list flows into positional
    access: either a context-free ``IndexError`` (issue #1526) or — worse —
    a silently misaligned zip that stores results against the wrong inputs.

    Raising a typed, actionable :class:`IncompleteBatchError` keeps the
    failure legible: it names the model, the expected vs. returned counts,
    the gateway request id, and — when the submitted items carried ids — the
    ids the response dropped. It also carries the returned ``results`` so a
    caller can keep the items that succeeded.

    Args:
        results: Parsed results from the server response.
        submitted: The input items submitted in this HTTP request.
        model: Model name, for the error message.
        operation: ``"encode"``, ``"score"`` or ``"extract"`` — selects the
            error code and wording.
        request: Request metadata parsed from the terminal response headers.

    Raises:
        IncompleteBatchError: If ``len(results) != len(submitted)``.
    """
    if len(results) == len(submitted):
        return
    if operation == "encode":
        label, noun, code = "Encode", "embedding(s)", "ENCODE_RESULT_COUNT_MISMATCH"
    elif operation == "score":
        label, noun, code = "Score", "score(s)", "SCORE_RESULT_COUNT_MISMATCH"
    else:
        label, noun, code = "Extract", "extraction result(s)", "EXTRACT_RESULT_COUNT_MISMATCH"
    missing_ids = _missing_result_ids(results, submitted)
    msg = (
        f"{label} response desync for model {model!r}: server returned "
        f"{len(results)} {noun} for {len(submitted)} input item(s); expected "
        f"exactly one per input. An input may have failed server-side "
        f"(e.g. exceeding the model's max_sequence_length) and been dropped from the batch."
    )
    if missing_ids is not None:
        msg += f" Missing item id(s): {', '.join(missing_ids)}."
    raise IncompleteBatchError(
        msg,
        code=code,
        expected=len(submitted),
        received=len(results),
        model=model,
        missing_ids=missing_ids,
        request=request,
        results=results,
    )


def parse_score_result(
    data: dict[str, Any], *, request: RequestMetadata | None = None, status_code: int | None = None
) -> ScoreResult:
    """Parse score response into ScoreResult TypedDict.

    Raises:
        RequestError: The model or the scores are missing, or a score lacks a
            required key. The error carries the given ``request`` metadata
            and ``status_code``.
    """
    scores = data.get("scores")
    if (
        "model" not in data
        or not isinstance(scores, list)
        or not all(isinstance(s, Mapping) and {"item_id", "score", "rank"} <= s.keys() for s in scores)
    ):
        msg = "Malformed score response: model or scores is missing, or a score lacks item_id, score or rank"
        raise RequestError(msg, status_code=status_code, request=request)
    result: ScoreResult = {
        "model": data["model"],
        "scores": [
            ScoreEntry(
                item_id=s["item_id"],
                score=s["score"],
                rank=s["rank"],
            )
            for s in scores
        ],
    }
    if data.get("query_id") is not None:
        result["query_id"] = data["query_id"]
    if data.get("usage") is not None:
        result["usage"] = data["usage"]
    return result


def _check_extract_rows(item: Mapping[str, Any], request: RequestMetadata | None, status_code: int | None) -> None:
    """Raise RequestError when an item's result rows lack a required key.

    Only containers and key presence are checked; values pass through.
    """
    for kind, (singular, required) in _EXTRACT_REQUIRED_KEYS.items():
        rows = item.get(kind, [])
        if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
            msg = f"Malformed extract response: {kind} is not a list of objects"
            raise RequestError(msg, status_code=status_code, request=request)
        for row in rows:
            for key in required:
                if key not in row:
                    msg = f"Malformed extract response: {singular} {key} is missing"
                    raise RequestError(msg, status_code=status_code, request=request)


def parse_extract_results(
    items: Any, *, request: RequestMetadata | None = None, status_code: int | None = None
) -> list[ExtractResult]:
    """Parse extract response items into ExtractResult TypedDicts.

    Raises:
        RequestError: ``items`` is not a list of objects, or a result row is
            not an object or lacks a required key. The error carries the
            given ``request`` metadata and ``status_code``.
    """
    malformed_items = "Malformed extract response: items is not a list of objects"
    if not isinstance(items, list):
        raise RequestError(malformed_items, status_code=status_code, request=request)
    results: list[ExtractResult] = []

    for item in items:
        if not isinstance(item, Mapping):
            raise RequestError(malformed_items, status_code=status_code, request=request)
        _check_extract_rows(item, request, status_code)
        result: ExtractResult = {
            "entities": [
                EntityResult(
                    text=e["text"],
                    label=e["label"],
                    score=e["score"],
                    start=e.get("start"),
                    end=e.get("end"),
                    bbox=e.get("bbox"),
                )
                for e in item.get("entities", [])
            ],
            "relations": [
                Relation(
                    head=r["head"],
                    tail=r["tail"],
                    relation=r["relation"],
                    score=r["score"],
                )
                for r in item.get("relations", [])
            ],
            "classifications": [
                Classification(label=c["label"], score=c["score"]) for c in item.get("classifications", [])
            ],
            "objects": [
                DetectedObject(label=o["label"], score=o["score"], bbox=o["bbox"]) for o in item.get("objects", [])
            ],
        }

        # Copy optional fields
        if item.get("id") is not None:
            result["id"] = item["id"]
        if item.get("data") is not None:
            result["data"] = item["data"]
        error = item.get("error")
        if error is not None:
            code = error.get("code") if isinstance(error, Mapping) else None
            message = error.get("message") if isinstance(error, Mapping) else None
            if not isinstance(code, str) or not code.strip() or not isinstance(message, str) or not message.strip():
                code = _MALFORMED_EXTRACT_ERROR_CODE
                message = _MALFORMED_EXTRACT_ERROR_MESSAGE
            result["error"] = ExtractItemErrorDetail(code=code, message=message)

        results.append(result)

    return results
