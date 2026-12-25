import pytest
from sie_mcp.config import (
    _DEFAULT_BASE_URL,
    _DEFAULT_ENCODE_MODEL,
    _DEFAULT_GENERATE_MODEL,
    _DEFAULT_IMAGE_TOP_K,
    _DEFAULT_MODEL,
    _DEFAULT_RERANK_MODEL,
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_MAX_DOCUMENT_BYTES,
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_PII_MODEL,
    DEFAULT_VLOCR_MODEL,
    MCPConfig,
)


def test_vlocr_model_defaults_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIE_MCP_VLOCR_MODEL", raising=False)
    assert MCPConfig.from_env().vlocr_model == DEFAULT_VLOCR_MODEL


# The defaults a first call on SIE Serverless meets. Each is a model SIE Serverless
# keeps loaded, so changing one needs the same check, not only a green test.
_KEPT_LOADED_DEFAULTS = {
    "SIE_MCP_VLOCR_MODEL": ("vlocr_model", "zai-org/GLM-OCR"),
    "SIE_MCP_ENCODE_MODEL": ("encode_model", "BAAI/bge-m3"),
    "SIE_MCP_RERANK_MODEL": ("rerank_model", "Qwen/Qwen3-Reranker-0.6B"),
    "SIE_MCP_GENERATE_MODEL": ("generate_model", "Qwen/Qwen3.5-4B"),
}


def test_defaults_are_models_kept_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_var in _KEPT_LOADED_DEFAULTS:
        monkeypatch.delenv(env_var, raising=False)
    cfg = MCPConfig.from_env()
    assert {env_var: getattr(cfg, field) for env_var, (field, _) in _KEPT_LOADED_DEFAULTS.items()} == {
        env_var: model for env_var, (_, model) in _KEPT_LOADED_DEFAULTS.items()
    }


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_vlocr_model_falls_back_to_default(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    monkeypatch.setenv("SIE_MCP_VLOCR_MODEL", blank)
    assert MCPConfig.from_env().vlocr_model == DEFAULT_VLOCR_MODEL


def test_explicit_vlocr_model_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_MCP_VLOCR_MODEL", "some/other-model")
    assert MCPConfig.from_env().vlocr_model == "some/other-model"


def test_anonymous_closed_by_default_without_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    # A missing/misnamed secret env var must fail closed, not open anonymous access.
    monkeypatch.delenv("SIE_MCP_CONNECTOR_SECRETS", raising=False)
    monkeypatch.delenv("SIE_MCP_ALLOW_ANONYMOUS", raising=False)
    assert MCPConfig.from_env().allow_anonymous is False


def test_anonymous_is_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIE_MCP_CONNECTOR_SECRETS", raising=False)
    monkeypatch.setenv("SIE_MCP_ALLOW_ANONYMOUS", "1")
    assert MCPConfig.from_env().allow_anonymous is True


def test_allowed_hosts_parsed_as_trimmed_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_MCP_ALLOWED_HOSTS", " mcp.example.com , mcp.example.com:* ,")
    assert MCPConfig.from_env().allowed_hosts == ["mcp.example.com", "mcp.example.com:*"]


def test_allowed_hosts_default_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIE_MCP_ALLOWED_HOSTS", raising=False)
    assert MCPConfig.from_env().allowed_hosts == []


@pytest.mark.parametrize("bad", ["", "   ", "not-a-number", "0", "-5"])
def test_max_document_bytes_falls_back_on_bad_value(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("SIE_MCP_MAX_DOCUMENT_BYTES", bad)
    assert MCPConfig.from_env().max_document_bytes == DEFAULT_MAX_DOCUMENT_BYTES


def test_max_document_bytes_honors_explicit_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_MCP_MAX_DOCUMENT_BYTES", "1024")
    assert MCPConfig.from_env().max_document_bytes == 1024


@pytest.mark.parametrize("bad", ["", "   ", "not-a-number", "0", "-5"])
def test_max_image_bytes_falls_back_on_bad_value(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("SIE_MCP_MAX_IMAGE_BYTES", bad)
    assert MCPConfig.from_env().max_image_bytes == DEFAULT_MAX_IMAGE_BYTES


def test_max_image_bytes_honors_explicit_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_MCP_MAX_IMAGE_BYTES", "1024")
    assert MCPConfig.from_env().max_image_bytes == 1024


def test_image_top_k_zero_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    # 0 is a valid caption-only request, not a bad value — it must pass through.
    monkeypatch.setenv("SIE_MCP_IMAGE_TOP_K", "0")
    assert MCPConfig.from_env().image_top_k == 0


@pytest.mark.parametrize("bad", ["", "   ", "not-a-number", "-3"])
def test_image_top_k_falls_back_on_bad_value(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("SIE_MCP_IMAGE_TOP_K", bad)
    assert MCPConfig.from_env().image_top_k == _DEFAULT_IMAGE_TOP_K


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://mcp.example.com", "https://mcp.example.com"),
        (" https://mcp.example.com/ \n", "https://mcp.example.com"),
        ("http://127.0.0.1:8088", "http://127.0.0.1:8088"),
        ("http://[::1]:8088/", "http://[::1]:8088"),
        ("", None),
        ("   ", None),
    ],
)
def test_public_url_is_an_origin(monkeypatch: pytest.MonkeyPatch, raw: str, expected: str | None) -> None:
    monkeypatch.setenv("SIE_MCP_PUBLIC_URL", raw)
    assert MCPConfig.from_env().public_base_url == expected


@pytest.mark.parametrize(
    "raw",
    [
        "https://mcp.example.com/mcp",
        "https://example.com/sie/",
        "https://mcp.example.com?x=1",
        "https://mcp.example.com#x",
        "https://user:placeholder@mcp.example.com",
        "https://mcp.example.com:port",
        "https://mcp. example.com",
        "https://",
        "mcp.example.com",
        "ftp://mcp.example.com",
    ],
)
def test_public_url_that_is_not_an_origin_is_a_startup_error(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("SIE_MCP_PUBLIC_URL", raw)
    with pytest.raises(ValueError, match=r"SIE_MCP_PUBLIC_URL must be an origin") as excinfo:
        MCPConfig.from_env()
    assert "placeholder" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("window", "overlap", "expected"),
    [
        (None, None, (1200, 200)),
        (None, "0", (1200, 0)),
        ("100", None, (100, 25)),
        ("100", "40", (100, 40)),
        ("100", "200", (100, 99)),
        ("1", None, (1, 0)),
        ("100", "-5", (100, 25)),
    ],
)
def test_qa_chunk_overlap(
    monkeypatch: pytest.MonkeyPatch, window: str | None, overlap: str | None, expected: tuple[int, int]
) -> None:
    for name, value in (("SIE_MCP_QA_CHUNK_CHARS", window), ("SIE_MCP_QA_CHUNK_OVERLAP_CHARS", overlap)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    cfg = MCPConfig.from_env()
    assert (cfg.qa_chunk_chars, cfg.qa_chunk_overlap_chars) == expected


def test_gliner_models_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIE_MCP_EXTRACT_MODEL", raising=False)
    monkeypatch.delenv("SIE_MCP_PII_MODEL", raising=False)
    cfg = MCPConfig.from_env()
    assert cfg.extract_model == DEFAULT_EXTRACT_MODEL
    assert cfg.pii_model == DEFAULT_PII_MODEL


def test_gliner_models_honor_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_MCP_EXTRACT_MODEL", "some/other-gliner")
    monkeypatch.setenv("SIE_MCP_PII_MODEL", "some/other-pii")
    cfg = MCPConfig.from_env()
    assert cfg.extract_model == "some/other-gliner"
    assert cfg.pii_model == "some/other-pii"


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_gliner_models_fall_back(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    monkeypatch.setenv("SIE_MCP_EXTRACT_MODEL", blank)
    monkeypatch.setenv("SIE_MCP_PII_MODEL", blank)
    cfg = MCPConfig.from_env()
    assert cfg.extract_model == DEFAULT_EXTRACT_MODEL
    assert cfg.pii_model == DEFAULT_PII_MODEL


_BLANK_FALLBACK_FIELDS = (
    ("SIE_BASE_URL", "sie_base_url", _DEFAULT_BASE_URL),
    ("SIE_MCP_DOCLING_MODEL", "docling_model", _DEFAULT_MODEL),
    ("SIE_MCP_GENERATE_MODEL", "generate_model", _DEFAULT_GENERATE_MODEL),
    ("SIE_MCP_ENCODE_MODEL", "encode_model", _DEFAULT_ENCODE_MODEL),
    ("SIE_MCP_RERANK_MODEL", "rerank_model", _DEFAULT_RERANK_MODEL),
)


@pytest.mark.parametrize("blank", ["", "   "])
@pytest.mark.parametrize(("env_var", "field", "default"), _BLANK_FALLBACK_FIELDS)
def test_blank_model_and_base_url_fall_back(
    monkeypatch: pytest.MonkeyPatch, blank: str, env_var: str, field: str, default: str
) -> None:
    # An empty value (e.g. ``SIE_MCP_ENCODE_MODEL=`` in a .env file) must not
    # replace the default with "" and send an empty model id to the cluster.
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    monkeypatch.setenv(env_var, blank)
    assert getattr(MCPConfig.from_env(), field) == default


def test_api_key_without_base_url_targets_sie_serverless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_API_KEY", "placeholder")
    monkeypatch.delenv("SIE_BASE_URL", raising=False)
    assert MCPConfig.from_env().sie_base_url == "https://api.superlinked.com"


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_base_url_with_an_api_key_is_a_startup_error(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    # ``docker run -e SIE_BASE_URL="$SIE_BASE_URL"`` passes an empty value when the
    # shell variable is unset. That must not send the key to SIE Serverless.
    monkeypatch.setenv("SIE_API_KEY", "placeholder")
    monkeypatch.setenv("SIE_BASE_URL", blank)
    with pytest.raises(ValueError, match="SIE_BASE_URL"):
        MCPConfig.from_env()


@pytest.mark.parametrize("blank", ["", "   "])
def test_whitespace_api_key_is_no_key(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    monkeypatch.setenv("SIE_API_KEY", blank)
    monkeypatch.delenv("SIE_BASE_URL", raising=False)
    cfg = MCPConfig.from_env()
    assert cfg.sie_api_key is None
    assert cfg.sie_base_url == "http://localhost:8080"


def test_api_key_is_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_API_KEY", "  placeholder\n")
    assert MCPConfig.from_env().sie_api_key == "placeholder"


def test_explicit_base_url_wins_over_the_api_key_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_API_KEY", "placeholder")
    monkeypatch.setenv("SIE_BASE_URL", "https://gateway.example.com")
    assert MCPConfig.from_env().sie_base_url == "https://gateway.example.com"


@pytest.mark.parametrize(("env_var", "field", "_default"), _BLANK_FALLBACK_FIELDS)
def test_explicit_model_and_base_url_are_honored(
    monkeypatch: pytest.MonkeyPatch, env_var: str, field: str, _default: str
) -> None:
    monkeypatch.setenv(env_var, "custom-value")
    assert getattr(MCPConfig.from_env(), field) == "custom-value"


_PER_TOOL_GPU_VARS = (
    "SIE_MCP_DOCS_GPU",
    "SIE_MCP_EXTRACT_GPU",
    "SIE_MCP_GENERATE_GPU",
    "SIE_MCP_IMAGE_GPU",
    "SIE_MCP_QA_GPU",
)


def test_per_tool_gpu_defaults_to_global(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _PER_TOOL_GPU_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SIE_MCP_GPU", "rtx6000")
    cfg = MCPConfig.from_env()
    assert cfg.gpu == "rtx6000"
    assert (cfg.docs_gpu, cfg.extract_gpu, cfg.generate_gpu, cfg.image_gpu, cfg.qa_gpu) == (("rtx6000",) * 5)


def test_per_tool_gpu_overrides_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_MCP_GPU", "l4")
    monkeypatch.setenv("SIE_MCP_GENERATE_GPU", "rtx6000")
    monkeypatch.setenv("SIE_MCP_EXTRACT_GPU", "rtx6000")
    cfg = MCPConfig.from_env()
    assert cfg.generate_gpu == "rtx6000"
    assert cfg.extract_gpu == "rtx6000"
    # untouched lanes fall back to the global SIE_MCP_GPU
    assert cfg.docs_gpu == "l4"
    assert cfg.image_gpu == "l4"
    assert cfg.qa_gpu == "l4"


def test_gpu_is_none_when_nothing_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("SIE_MCP_GPU", *_PER_TOOL_GPU_VARS):
        monkeypatch.delenv(var, raising=False)
    cfg = MCPConfig.from_env()
    assert cfg.gpu is None
    assert cfg.generate_gpu is None
