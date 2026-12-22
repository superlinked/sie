from __future__ import annotations

import io
import json
import os
import tarfile
from email.message import Message
from pathlib import Path

import pytest
import yaml

from tools.ci import sbom

ROOT = Path(__file__).resolve().parents[3]


def document(*components: sbom.Component) -> dict:
    result = sbom.package_document("demo", "1.2.3", "a" * 40, "2026-01-01T00:00:00Z")
    sbom.add_components(result, components)
    return result


def metadata(**fields: str) -> Message:
    message = Message()
    for name, value in fields.items():
        message[name.replace("_", "-")] = value
    return message


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("MIT", "MIT"),
        ("(MIT OR Apache-2.0) AND BSD-3-Clause", "(MIT OR Apache-2.0) AND BSD-3-Clause"),
        ("Apache-2.0 WITH LLVM-exception", "Apache-2.0 WITH LLVM-exception"),
        ("((MIT))", "((MIT))"),
        ("Apache License 2.0", "NOASSERTION"),
        ("MIT Apache-2.0", "NOASSERTION"),
        ("MIT OR", "NOASSERTION"),
        ("OR MIT", "NOASSERTION"),
        ("(MIT", "NOASSERTION"),
        ("MIT)", "NOASSERTION"),
        ("()", "NOASSERTION"),
        ("", "NOASSERTION"),
    ],
)
def test_only_an_spdx_expression_is_declared(value, expected):
    assert sbom.spdx_license(value) == expected


def test_a_licence_that_is_not_spdx_is_kept_as_the_package_states_it():
    result = document(sbom.Component("a", "1", "pypi", "Apache License 2.0"), sbom.Component("b", "2", "pypi"))
    by_name = {package["name"]: package for package in result["packages"]}
    assert by_name["a"]["licenseDeclared"] == "NOASSERTION"
    assert sbom.license_label(by_name["a"]) == "Apache License 2.0"
    assert sbom.license_label(by_name["b"]) == "not stated"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"License_Expression": "MIT", "License": "other"}, "MIT"),
        ({"License": "BSD"}, "BSD"),
        ({"License": "UNKNOWN", "Classifier": "License :: OSI Approved :: MIT License"}, "MIT License"),
        ({"License": "Full text\nof a licence"}, ""),
        ({}, ""),
    ],
)
def test_python_metadata_licence(fields, expected):
    assert sbom.metadata_license(metadata(**fields)) == expected


@pytest.mark.parametrize(
    ("requirement", "expected"),
    [
        ("demo==1.2", ("demo", "1.2")),
        ("demo[a,b]==1.2", ("demo", "1.2")),
        ("demo @ https://host/demo-1.2+cpu-py3-none-any.whl", ("demo", "1.2+cpu")),
    ],
)
def test_exported_requirement(requirement, expected):
    assert sbom.parse_requirement(requirement) == expected


def test_an_unreadable_requirement_is_refused():
    with pytest.raises(ValueError, match="cannot read"):
        sbom.parse_requirement("demo>=1.2")


def test_only_linked_crates_are_listed(tmp_path):
    def package(name: str, source: str | None = "registry") -> dict:
        (tmp_path / name).mkdir()
        (tmp_path / name / "LICENSE").write_text(f"{name} licence")
        return {
            "id": name,
            "name": name,
            "version": "1.0.0",
            "license": "MIT/Apache-2.0",
            "source": source,
            "manifest_path": str(tmp_path / name / "Cargo.toml"),
        }

    def dep(name: str, kind: str | None) -> dict:
        return {"pkg": name, "dep_kinds": [{"kind": kind}]}

    packages = [
        package("app", None),
        package("lib", None),
        *(package(name) for name in ("used", "deep", "test", "gen")),
    ]
    nodes = {
        "app": [dep("lib", None), dep("test", "dev"), dep("gen", "build")],
        "lib": [dep("used", None)],
        "used": [dep("deep", None)],
    }
    crates = sbom.linked_crates(
        {
            "packages": packages,
            "workspace_members": ["app", "lib"],
            "resolve": {"nodes": [{"id": item["id"], "deps": nodes.get(item["id"], [])} for item in packages]},
        },
        "app",
    )
    assert {crate.name for crate in crates} == {"used", "deep"}
    assert {crate.license for crate in crates} == {"MIT OR Apache-2.0"}
    assert next(crate for crate in crates if crate.name == "used").notices == (("LICENSE", "used licence"),)


def test_notices_list_every_component_and_print_a_shared_text_once():
    shared = (("LICENSE", "the same text\n"),)
    components = [
        sbom.Component("a", "1", "npm", "MIT", shared),
        sbom.Component("b", "2", "npm", "ISC", shared),
        sbom.Component("c", "3", "npm"),
    ]
    text = sbom.render_notices(document(*components), sbom.component_texts(components))
    assert "a 1: MIT\nb 2: ISC\nc 3: not stated\n" in text
    assert text.count("the same text") == 1
    assert "a 1: LICENSE\nb 2: LICENSE" in text
    assert "demo 1.2.3: " not in text


def test_image_licences_are_read_from_the_exported_filesystem():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, text in {
            "app/lib/demo-1.0.dist-info/METADATA": "Name: De_mo\nVersion: 1.0\nLicense: BSD\n\n",
            "app/lib/demo-1.0.dist-info/licenses/LICENSE": "demo licence",
            "app/lib/demo/license.py": "code",
            "usr/share/doc/libc6/copyright": "libc licence",
            "usr/share/doc/libc6/changelog": "changes",
        }.items():
            member = tarfile.TarInfo(name)
            member.size = len(text)
            archive.addfile(member, io.BytesIO(text.encode()))
        link = tarfile.TarInfo("usr/share/doc/libc-bin/copyright")
        link.type, link.linkname = tarfile.LNKTYPE, "usr/share/doc/libc6/copyright"
        archive.addfile(link)
    stream.seek(0)
    texts, stated = sbom.image_licenses(stream)
    assert dict(texts) == {
        "/app/lib/demo-1.0.dist-info/licenses/LICENSE": "demo licence",
        "/usr/share/doc/libc6/copyright": "libc licence",
        "/usr/share/doc/libc-bin/copyright": "libc licence",
    }
    assert stated == {("de-mo", "1.0"): "BSD"}


def test_npm_without_third_party_packages(monkeypatch):
    monkeypatch.setattr(sbom, "capture", lambda *_args, **_kwargs: b"No licenses in packages found\n")
    assert sbom.npm_components("demo") == []


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(sbom, "package_names", lambda _version: {"npm": ["@superlinked/sie-sdk"]})
    (tmp_path / "images.txt").write_text("ghcr.io/superlinked/sie-gateway:v1.2.3\n")
    files = tmp_path / "in"
    (files / "images").mkdir(parents=True)
    (files / "images/provenance.json").write_text("{}")
    for name in ("images/sie-gateway-v1.2.3", "npm-superlinked-sie-sdk"):
        for suffix in (".spdx.json", ".notices.txt"):
            path = files / f"{name}{suffix}"
            path.write_text(name)

    def bundle(out: str) -> bytes:
        arguments = ["sbom", "bundle", "--input", str(files), "--images", str(tmp_path / "images.txt")]
        monkeypatch.setattr("sys.argv", [*arguments, "--version", "1.2.3", "--out", str(tmp_path / out)])
        sbom.main()
        return (tmp_path / out / "sie-sbom-v1.2.3.tar.gz").read_bytes()

    return files, bundle


def test_the_archive_has_every_file_and_the_same_bytes_each_time(release):
    files, bundle = release
    first = bundle("one")
    for path in files.rglob("*.spdx.json"):
        os.utime(path, (1, 1))
        path.chmod(0o600)
    assert first == bundle("two")
    with tarfile.open(fileobj=io.BytesIO(first)) as archive:
        assert sorted(archive.getnames()) == [
            "sie-sbom-v1.2.3/npm-superlinked-sie-sdk.notices.txt",
            "sie-sbom-v1.2.3/npm-superlinked-sie-sdk.spdx.json",
            "sie-sbom-v1.2.3/sie-gateway-v1.2.3.notices.txt",
            "sie-sbom-v1.2.3/sie-gateway-v1.2.3.spdx.json",
        ]


def test_a_missing_or_unexpected_file_stops_the_archive(release):
    files, bundle = release
    extra = files / "extra.spdx.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="extra"):
        bundle("one")
    extra.unlink()
    (files / "images/sie-gateway-v1.2.3.notices.txt").unlink()
    with pytest.raises(ValueError, match="sie-gateway"):
        bundle("two")


def test_every_rust_image_and_its_features_match_the_dockerfiles():
    dockerfiles = {
        "sie-gateway": "packages/sie_gateway/Dockerfile",
        "sie-server-sidecar": "packages/sie_server_sidecar/Dockerfile",
        "sie-server-rust": "packages/sie_server_rust/Dockerfile.candle",
    }
    assert set(sbom.IMAGE_CRATES) == {*dockerfiles, "sie-server"}
    for service, path in dockerfiles.items():
        manifest, crate, features = sbom.IMAGE_CRATES[service]
        assert (ROOT / manifest).is_file()
        text = (ROOT / path).read_text()
        assert crate in text
        assert all(feature in text for feature in features), service


def test_each_image_job_keeps_its_sbom_before_the_image_it_describes():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release-docker.yml").read_text())["jobs"]
    count = 0
    for job in jobs.values():
        names = [
            step.get("with", {}).get("name", "") for step in job["steps"] if "upload-artifact" in step.get("uses", "")
        ]
        images = [name for name in names if name.startswith(("docker-server-", "docker-service-"))]
        for image in images:
            described = image.replace("docker-", "sbom-image-", 1)
            assert names.index(described) < names.index(image)
            count += 1
    assert count == 2


def test_file_entries_are_dropped_with_their_relationships():
    result = document(sbom.Component("a", "1", "npm"))
    expected = json.loads(json.dumps(result))
    package = result["packages"][1]["SPDXID"]
    result["files"] = [{"SPDXID": "SPDXRef-File-a"}]
    result["relationships"].append(
        {"spdxElementId": package, "relatedSpdxElement": "SPDXRef-File-a", "relationshipType": "CONTAINS"}
    )
    assert sbom.without_files(result) == expected


def test_documents_are_valid_json_with_unique_identifiers():
    result = json.loads(json.dumps(document(sbom.Component("@a/b", "1", "npm"), sbom.Component("@a/b", "2", "npm"))))
    identifiers = [package["SPDXID"] for package in result["packages"]]
    assert len(identifiers) == len(set(identifiers)) == 3
    assert result["packages"][1]["externalRefs"][0]["referenceLocator"] == "pkg:npm/%40a/b@1"
