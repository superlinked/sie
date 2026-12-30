import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("entry_point", ["sie_server.cli", "sie_server.main"])
@pytest.mark.parametrize(("exported", "seen"), [(None, "NO"), ("YES", "YES")])
def test_downloaded_kernels_are_off_unless_exported(entry_point: str, exported: str | None, seen: str) -> None:
    env = {key: value for key, value in os.environ.items() if key != "USE_HUB_KERNELS"}
    if exported is not None:
        env["USE_HUB_KERNELS"] = exported
    shown = subprocess.run(  # noqa: S603
        [sys.executable, "-c", f"import os, {entry_point}; print(os.environ['USE_HUB_KERNELS'])"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert shown.stdout.strip() == seen
