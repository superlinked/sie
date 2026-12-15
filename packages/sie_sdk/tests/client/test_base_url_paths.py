"""A base URL with a query, in both clients."""

from __future__ import annotations

from typing import Any

import pytest
from sie_sdk import SIEAsyncClient, SIEClient

# Neither client can use a query in its base URL: httpx puts it in place of
# the request path, and aiohttp drops it or refuses the URL. Both clients
# refuse one at construction, and the error does not repeat it.
_QUERY_BASES = [
    "https://gateway.test/?token=fake-query-secret",
    "https://gateway.test?token=fake-query-secret",
    "https://gateway.test/prefix?token=fake-query-secret",
    "https://u:p@gateway.test/?token=fake-query-secret",
    "https://gateway.test/?",
]


def _assert_refused_quietly(error: pytest.ExceptionInfo[ValueError]) -> None:
    for text in (str(error.value), repr(error.value)):
        assert "fake-query-secret" not in text
        assert "token" not in text
        assert "u:p" not in text
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ or error.value.__context__ is None


@pytest.mark.parametrize("base", _QUERY_BASES)
def test_sync_client_refuses_a_base_url_with_a_query(base: str) -> None:
    with pytest.raises(ValueError, match="must not have a query") as error:
        SIEClient(base)
    _assert_refused_quietly(error)


@pytest.mark.parametrize("base", _QUERY_BASES)
async def test_async_client_refuses_a_base_url_with_a_query(base: str) -> None:
    with pytest.raises(ValueError, match="must not have a query") as error:
        SIEAsyncClient(base)
    _assert_refused_quietly(error)


@pytest.mark.parametrize("client_class", [SIEClient, SIEAsyncClient])
def test_base_url_with_a_query_from_the_environment_is_refused(
    monkeypatch: pytest.MonkeyPatch, client_class: Any
) -> None:
    monkeypatch.setenv("SIE_BASE_URL", "https://gateway.test/?token=fake-query-secret")
    with pytest.raises(ValueError, match="must not have a query") as error:
        client_class()
    _assert_refused_quietly(error)
