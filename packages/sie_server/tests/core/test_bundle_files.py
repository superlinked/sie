"""Shared files of two installed distributions must come from one of them."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import pytest
from sie_server.bundle_files import main, mixed_files


def install(installed: Path, name: str, files: dict[str, str], *, write: tuple[str, ...]) -> None:
    info = installed / f"{name}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n")
    rows = [f"{name}-1.0.dist-info/RECORD,,"]
    for path, content in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content.encode()).digest()).rstrip(b"=").decode()
        rows.append(f"{path},sha256={digest},{len(content)}")
        if path in write:
            (installed / path).parent.mkdir(parents=True, exist_ok=True)
            (installed / path).write_text(content)
    (info / "RECORD").write_text("\n".join(rows) + "\n")


def two_wheels(installed: Path, *, base: tuple[str, ...], cu13: tuple[str, ...]) -> None:
    same = {"lib/same.py": "same"}
    install(installed, "libs-base", {"lib/a.py": "base a", "lib/b.py": "base b", **same}, write=(*base, *same))
    install(installed, "libs-cu13", {"lib/a.py": "cu13 a", "lib/b.py": "cu13 b", **same}, write=cu13)


@pytest.mark.parametrize("winner", ["base", "cu13"])
def test_shared_files_from_one_distribution_pass(tmp_path, winner):
    both = ("lib/a.py", "lib/b.py")
    two_wheels(tmp_path, base=both, cu13=both if winner == "cu13" else ())
    assert mixed_files(tmp_path) == []
    assert main([str(tmp_path)]) == 0


def test_a_mix_of_two_distributions_fails(tmp_path):
    two_wheels(tmp_path, base=("lib/a.py", "lib/b.py"), cu13=("lib/a.py",))
    with pytest.raises(SystemExit, match=r"2 files differ between libs-base and libs-cu13; installed: 1 from .*1 from"):
        main([str(tmp_path)])


@pytest.mark.parametrize("change", ["other content", "missing"])
def test_a_shared_file_that_neither_distribution_wrote_fails(tmp_path, change):
    two_wheels(tmp_path, base=("lib/a.py", "lib/b.py"), cu13=())
    if change == "missing":
        (tmp_path / "lib/b.py").unlink()
    else:
        (tmp_path / "lib/b.py").write_text(change)
    assert mixed_files(tmp_path) == [
        "2 files differ between libs-base and libs-cu13; installed: 1 from libs-base, 0 from libs-cu13"
    ]


def test_the_winner_must_win_where_it_is_installed(tmp_path):
    both = ("lib/a.py", "lib/b.py")
    two_wheels(tmp_path, base=both, cu13=())
    assert main([str(tmp_path), "--winner", "libs-base"]) == 0
    assert main([str(tmp_path), "--winner", "not-installed"]) == 0
    with pytest.raises(SystemExit, match="installed: 2 from libs-base, 0 from libs-cu13"):
        main([str(tmp_path), "--winner", "libs-cu13"])


def test_a_file_of_only_one_distribution_is_not_compared(tmp_path):
    install(tmp_path, "alone", {"lib/a.py": "a"}, write=())
    assert mixed_files(tmp_path) == []
