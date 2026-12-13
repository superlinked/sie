import importlib

import meteorjson


def test_orjson_imports_resolve_to_meteorjson() -> None:
    """Engine dependencies that ``import orjson`` must get the maintained fork."""
    assert importlib.import_module("orjson") is meteorjson
