#!/usr/bin/env python3
"""Write an SPDX SBOM and the third-party notices for each released image and package.

An image is scanned from the inside with a pinned Syft, so the scan needs no copy of
the image on disk. Syft cannot see the crates linked into SIE's Rust binaries, so
those come from the crate's locked dependency graph. The packages come from the
checked-in locks: they list the versions SIE is built and tested with, which an
installer may resolve differently.
"""

from __future__ import annotations

import argparse
import email
import gzip
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any
from urllib.parse import quote

if __package__:
    from tools.ci import distributions, release_artifact
else:
    # As a script, import from this directory only, never from the repository root.
    import distributions
    import release_artifact

ROOT = Path(__file__).resolve().parents[2]
# v1.58.0
SYFT_IMAGE = "ghcr.io/anchore/syft@sha256:1be4f32a53fdf0e20751603b88a26853044648089a017cc5cad7f5778a9fda03"
WORKSPACE = "Cargo.toml"
RUST_WORKER = "packages/sie_server_rust/Cargo.toml"
AUDIO_CRATE = (WORKSPACE, "sie-audio-prep", ("python",))
# The crates linked into the SIE binaries of each image, with the features its Dockerfile builds.
IMAGE_CRATES = {
    "sie-gateway": (WORKSPACE, "sie-gateway", ("cloud-storage",)),
    "sie-server-sidecar": (WORKSPACE, "sie-server-sidecar", ("cloud-storage",)),
    "sie-server-rust": (RUST_WORKER, "sie-server-rust", ("cuda",)),
    "sie-server": AUDIO_CRATE,
}
NOTICE_NAME = re.compile(r"(licen[cs]e|copying|copyright|notice)", re.IGNORECASE)
# Files with a licence-like name that hold code, not a licence.
NOT_NOTICE_SUFFIXES = {".py", ".pyc", ".pyi", ".js", ".ts", ".json", ".h", ".hpp", ".so", ".rs", ".html", ".xml"}
MAX_NOTICE_BYTES = 2 * 1024 * 1024
STATED = "Stated by the package: "
# The SPDX identifiers and exceptions that the dependencies in the locks use.
SPDX_LICENSES = frozenset(
    {
        "0BSD",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "Apache-2.0",
        "Artistic-2.0",
        "BSD-1-Clause",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "BlueOak-1.0.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC0-1.0",
        "CDLA-Permissive-2.0",
        "EPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "HPND",
        "ISC",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "LLVM-exception",
        "MIT",
        "MIT-0",
        "MIT-CMU",
        "MPL-1.1",
        "MPL-2.0",
        "NCSA",
        "OpenSSL",
        "PSF-2.0",
        "Python-2.0",
        "Unicode-3.0",
        "Unicode-DFS-2016",
        "Unlicense",
        "WTFPL",
        "Zlib",
        "bzip2-1.0.6",
    }
)
LICENSE_TOKEN = re.compile(r"\(|\)|[^\s()]+")


@dataclass(frozen=True)
class Component:
    name: str
    version: str
    ecosystem: str
    license: str = ""
    # (file name, text) of each licence or notice file the component ships.
    notices: tuple[tuple[str, str], ...] = field(default=(), compare=False)

    @property
    def purl(self) -> str:
        name = "/".join(quote(part, safe="") for part in self.name.split("/"))
        return f"pkg:{self.ecosystem}/{name}@{quote(self.version, safe='')}"


def capture(command: list[str], *, cwd: Path = ROOT) -> bytes:
    return subprocess.run(command, cwd=cwd, check=True, stdout=subprocess.PIPE).stdout  # noqa: S603


def is_notice(path: str) -> bool:
    name = Path(path).name
    return bool(NOTICE_NAME.search(name)) and Path(name).suffix.lower() not in NOT_NOTICE_SUFFIXES


def notice_files(directory: Path) -> tuple[tuple[str, str], ...]:
    """Read the licence files at the top of a package directory and in its licence folders."""
    candidates = [path for path in directory.iterdir() if path.is_file()]
    for folder in ("licenses", "LICENSES", "license"):
        if (directory / folder).is_dir():
            candidates += [path for path in (directory / folder).rglob("*") if path.is_file()]
    found = {
        path.relative_to(directory).as_posix(): path.read_text(encoding="utf-8", errors="replace")
        for path in candidates
        if (is_notice(path.name) or path.parent != directory) and path.stat().st_size <= MAX_NOTICE_BYTES
    }
    return tuple(sorted(found.items()))


# --- Components from the checked-in locks ---------------------------------------------


def rust_components(manifest: str, crate: str, features: Iterable[str], target: str) -> list[Component]:
    """List the crates linked into ``crate``: its normal dependencies on ``target``, from the lock."""
    metadata = json.loads(
        capture(
            [
                "cargo",
                "metadata",
                "--locked",
                "--format-version",
                "1",
                "--filter-platform",
                target,
                "--manifest-path",
                manifest,
                "--features",
                ",".join(f"{crate}/{feature}" if manifest == WORKSPACE else feature for feature in features),
            ]
        )
    )
    return linked_crates(metadata, crate)


def linked_crates(metadata: dict[str, Any], crate: str) -> list[Component]:
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    roots = [identity for identity in metadata["workspace_members"] if packages[identity]["name"] == crate]
    if len(roots) != 1:
        raise ValueError(f"expected exactly one workspace crate named {crate}")
    pending, seen = list(roots), set(roots)
    while pending:
        for dependency in nodes[pending.pop()]["deps"]:
            linked = any(kind["kind"] is None for kind in dependency["dep_kinds"])
            if linked and dependency["pkg"] not in seen:
                seen.add(dependency["pkg"])
                pending.append(dependency["pkg"])
    return [
        Component(
            name=packages[identity]["name"],
            version=packages[identity]["version"],
            ecosystem="cargo",
            # Cargo used "/" for OR before it read SPDX expressions.
            license=(packages[identity]["license"] or "").replace("/", " OR "),
            notices=notice_files(Path(packages[identity]["manifest_path"]).parent),
        )
        for identity in seen
        # A crate without a source is part of this repository.
        if packages[identity]["source"] is not None or "/vendor/" in packages[identity]["manifest_path"]
    ]


def python_components(package: str) -> list[Component]:
    """List what ``package`` installs by default, at the versions in uv.lock.

    Licences come from the environment this runs in, so run it in the synced workspace.
    A dependency for another platform is not installed there and has no licence here.
    """
    lines = capture(
        [
            "uv",
            "export",
            "--frozen",
            "--quiet",
            "--no-dev",
            "--no-hashes",
            "--no-header",
            "--no-emit-workspace",
            "--package",
            package,
        ]
    ).decode()
    components = []
    for line in lines.splitlines():
        requirement = line.partition(" ;")[0].strip()
        if not requirement or requirement.startswith(("#", "-")):
            continue
        name, version = parse_requirement(requirement)
        components.append(installed_distribution(name, version))
    return components


def parse_requirement(requirement: str) -> tuple[str, str]:
    """Read a pinned requirement: ``name[extra]==version`` or ``name @ url``."""
    match = re.fullmatch(r"([A-Za-z0-9._-]+)(?:\[[^\]]*\])?\s*(?:==\s*(\S+)|@\s*(\S+))", requirement)
    if match is None:
        raise ValueError(f"cannot read the exported requirement: {requirement}")
    name, version, url = match.groups()
    if version is None:
        wheel = re.search(r"/[^/]+?-(\d[^-/]*)(?:-[^/]*\.whl|\.tar\.gz|\.zip)", url)
        version = wheel.group(1) if wheel else url
    return name, version


def installed_distribution(name: str, version: str) -> Component:
    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return Component(name, version, "pypi")
    if distribution.version != version:
        return Component(name, version, "pypi")
    notices = {
        str(path): Path(str(path.locate())).read_text(encoding="utf-8", errors="replace")
        for path in distribution.files or []
        if ".dist-info/" in str(path) and is_notice(str(path)) and Path(str(path.locate())).is_file()
    }
    return Component(name, version, "pypi", metadata_license(distribution.metadata), tuple(sorted(notices.items())))


def metadata_license(metadata: Any) -> str:
    """Read the licence a Python distribution states: the expression, a short name, or its classifiers."""
    declared = str(metadata.get("License-Expression") or metadata.get("License") or "").strip()
    if declared and "\n" not in declared and declared.upper() != "UNKNOWN":
        return declared
    classifiers = metadata.get_all("Classifier") or []
    return "; ".join(str(item).rpartition(" :: ")[2] for item in classifiers if str(item).startswith("License :: "))


def npm_components(package: str) -> list[Component]:
    # The trailing dots include the workspace packages it depends on, such as the SDK.
    output = capture(["pnpm", "--filter", f"{package}...", "licenses", "list", "--prod", "--json"])
    if output.startswith(b"No licenses in packages found"):
        return []
    listing = json.loads(output)
    components = []
    for entries in listing.values():
        for entry in entries:
            for version, path in zip(entry["versions"], entry["paths"], strict=True):
                license_name = "" if entry["license"] == "Unknown" else entry["license"]
                notices = notice_files(Path(path))
                components.append(Component(entry["name"], version, "npm", license_name, notices))
    return components


def helm_components() -> list[Component]:
    """List the charts packaged in sie-cluster, from the lock that packaging uses."""
    lines = (ROOT / "deploy/helm/sie-cluster/Chart.lock").read_text().splitlines()
    names = [line.removeprefix("- name: ") for line in lines if line.startswith("- name: ")]
    versions = [line.removeprefix("  version: ") for line in lines if line.startswith("  version: ")]
    if not names or len(names) != len(versions):
        raise ValueError("cannot read the chart lock")
    return [Component(name, version, "helm") for name, version in zip(names, versions, strict=True)]


# --- SPDX -----------------------------------------------------------------------------


def is_expression(tokens: list[str]) -> bool:
    """Whether identifiers and operators alternate and the parentheses match."""
    depth, expect_name = 0, True
    for token in tokens:
        if token == "(" and expect_name:
            depth += 1
        elif token == ")" and not expect_name and depth:
            depth -= 1
        elif token not in {"(", ")"} and (token in {"AND", "OR", "WITH"}) is not expect_name:
            expect_name = not expect_name
        else:
            return False
    return depth == 0 and not expect_name


def spdx_license(value: str) -> str:
    """Return ``value`` if it is an SPDX expression of known identifiers, else NOASSERTION."""
    tokens = LICENSE_TOKEN.findall(value)
    names = [token for token in tokens if token not in {"(", ")", "AND", "OR", "WITH"}]
    return (
        " ".join(tokens).replace("( ", "(").replace(" )", ")")
        if set(names) <= SPDX_LICENSES and is_expression(tokens)
        else "NOASSERTION"
    )


def spdx_packages(components: Iterable[Component]) -> list[dict[str, Any]]:
    packages = []
    for item in sorted(set(components), key=lambda item: (item.ecosystem, item.name, item.version)):
        declared = spdx_license(item.license)
        package = {
            "name": item.name,
            "SPDXID": f"SPDXRef-{item.ecosystem}-{hashlib.sha256(item.purl.encode()).hexdigest()[:16]}",
            "versionInfo": item.version,
            "downloadLocation": "NOASSERTION",
            "filesAnalyzed": False,
            "licenseConcluded": "NOASSERTION",
            "licenseDeclared": declared,
            "copyrightText": "NOASSERTION",
            "externalRefs": [
                {
                    "referenceCategory": "PACKAGE-MANAGER",
                    "referenceType": "purl",
                    "referenceLocator": item.purl,
                }
            ],
        }
        if item.license and declared == "NOASSERTION":
            package["licenseComments"] = f"{STATED}{item.license}"
        packages.append(package)
    return packages


def described_package(document: dict[str, Any]) -> str:
    described = [
        item["relatedSpdxElement"]
        for item in document["relationships"]
        if item["spdxElementId"] == "SPDXRef-DOCUMENT" and item["relationshipType"] == "DESCRIBES"
    ]
    if len(described) != 1:
        raise ValueError("the SBOM must describe exactly one component")
    return described[0]


def add_components(document: dict[str, Any], components: Iterable[Component]) -> None:
    root = described_package(document)
    for package in spdx_packages(components):
        document["packages"].append(package)
        document["relationships"].append(
            {"spdxElementId": root, "relatedSpdxElement": package["SPDXID"], "relationshipType": "CONTAINS"}
        )


def package_document(name: str, version: str, source_revision: str, created: str) -> dict[str, Any]:
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": name,
        "documentNamespace": f"https://github.com/superlinked/sie/sbom/{source_revision}/{quote(name, safe='')}",
        "creationInfo": {"created": created, "creators": ["Organization: Superlinked", "Tool: sie-sbom"]},
        "packages": [
            {
                "name": name,
                "SPDXID": "SPDXRef-Root",
                "versionInfo": version,
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": False,
                "licenseConcluded": "NOASSERTION",
                "licenseDeclared": "Apache-2.0",
                "copyrightText": "NOASSERTION",
            }
        ],
        "relationships": [
            {
                "spdxElementId": "SPDXRef-DOCUMENT",
                "relatedSpdxElement": "SPDXRef-Root",
                "relationshipType": "DESCRIBES",
            }
        ],
    }


# --- Third-party notices --------------------------------------------------------------


def render_notices(document: dict[str, Any], texts: Iterable[tuple[str, str]]) -> str:
    """List every component with its licence, then each distinct licence text once."""
    root = described_package(document)
    subject = next(package for package in document["packages"] if package["SPDXID"] == root)
    rows = sorted(
        {
            (
                package["name"],
                package.get("versionInfo", ""),
                license_label(package),
            )
            for package in document["packages"]
            if package["SPDXID"] != root
        }
    )
    lines = [
        f"Third-party notices for {subject['name']} {subject.get('versionInfo', '')}".rstrip(),
        "",
        "SIE is licensed under Apache-2.0. It is distributed with, or installs, the",
        "components below, each under its own licence.",
        "",
        "COMPONENTS",
        "",
        *(f"{name} {version}: {label}" for name, version, label in rows),
        "",
        "LICENCE TEXTS",
    ]
    grouped: dict[str, list[str]] = {}
    for owner, text in texts:
        if text.strip():
            grouped.setdefault(text.strip(), []).append(owner)
    for text, owners in sorted(grouped.items(), key=lambda item: sorted(item[1])):
        lines += ["", "-" * 80, *sorted(set(owners)), "-" * 80, "", text]
    return "\n".join(lines) + "\n"


def license_label(package: dict[str, Any]) -> str:
    if package.get("licenseComments", "").startswith(STATED):
        return package["licenseComments"].removeprefix(STATED)
    declared = package.get("licenseDeclared", "NOASSERTION")
    return "not stated" if declared in {"NOASSERTION", "NONE"} else declared


def component_texts(components: Iterable[Component]) -> Iterator[tuple[str, str]]:
    for item in set(components):
        for name, text in item.notices:
            yield f"{item.name} {item.version}: {name}", text


def image_licenses(stream: IO[bytes]) -> tuple[list[tuple[str, str]], dict[tuple[str, str], str]]:
    """Read the installed packages of an exported image filesystem.

    Returns the (path, text) of each licence file, and the licence each Python
    distribution states, by its normalized name and version.
    """
    links: list[tuple[str, str]] = []
    texts: dict[str, str] = {}
    stated: dict[tuple[str, str], str] = {}
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            path = member.name.removeprefix("./")
            debian = re.fullmatch(r"usr/share/doc/([^/]+)/copyright", path)
            python = re.search(r"\.dist-info/.+", path)
            if member.isfile() and path.endswith(".dist-info/METADATA"):
                source = archive.extractfile(member)
                if source is not None:
                    metadata = email.message_from_bytes(source.read())
                    name = distributions.normalize(metadata["Name"] or "")
                    stated[name, metadata["Version"] or ""] = metadata_license(metadata)
                continue
            if not debian and not (python and is_notice(path)):
                continue
            if member.islnk():
                links.append((path, member.linkname.removeprefix("./")))
            elif member.isfile() and member.size <= MAX_NOTICE_BYTES:
                source = archive.extractfile(member)
                if source is not None:
                    texts[path] = source.read().decode("utf-8", errors="replace")
    for path, target in links:
        if target in texts:
            texts[path] = texts[target]
    return [(f"/{path}", text) for path, text in texts.items()], stated


def add_stated_licenses(document: dict[str, Any], stated: dict[tuple[str, str], str]) -> None:
    """Note the licence a Python package states where Syft found no SPDX identifier for it."""
    for package in document["packages"]:
        declared = package.get("licenseDeclared", "NOASSERTION")
        is_python = any(
            item.get("referenceLocator", "").startswith("pkg:pypi/") for item in package.get("externalRefs", [])
        )
        key = (distributions.normalize(package["name"]), package.get("versionInfo", ""))
        if is_python and stated.get(key) and (declared == "NOASSERTION" or "LicenseRef-" in declared):
            package["licenseComments"] = f"{STATED}{stated[key]}"


# --- Commands -------------------------------------------------------------------------


def write(directory: Path, name: str, document: dict[str, Any], notices: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for suffix, text in (
        (".spdx.json", json.dumps(document, indent=1, sort_keys=True) + "\n"),
        (".notices.txt", notices),
    ):
        path = directory / f"{name}{suffix}"
        if path.exists():
            raise ValueError(f"refusing to overwrite {path}")
        path.write_text(text, encoding="utf-8")


@contextmanager
def container(image: str) -> Iterator[str]:
    identity = capture(["docker", "create", image]).decode().strip()
    try:
        yield identity
    finally:
        capture(["docker", "rm", "--force", identity])


def image_file_name(image: str) -> str:
    """Name the files of an image after its reference: ``sie-server-v1.2.3-cpu-default-amd64``."""
    return image.rpartition("/")[2].replace(":", "-")


def without_files(document: dict[str, Any]) -> dict[str, Any]:
    """Drop Syft's file entries: SPDX allows them only for packages whose files were analyzed."""
    files = {item["SPDXID"] for item in document.pop("files", [])}
    document["relationships"] = [
        item
        for item in document["relationships"]
        if files.isdisjoint({item["spdxElementId"], item["relatedSpdxElement"]})
    ]
    return document


def scan_image(image: str, name: str, version: str) -> dict[str, Any]:
    architecture = capture(["docker", "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", image])
    capture(["docker", "pull", "--quiet", "--platform", architecture.decode().strip(), SYFT_IMAGE])
    with tempfile.TemporaryDirectory(prefix="sie-syft-") as temporary, container(SYFT_IMAGE) as syft:
        capture(["docker", "cp", "--quiet", f"{syft}:/syft", f"{temporary}/syft"])
        output = capture(
            [
                "docker",
                "run",
                "--rm",
                "--pull",
                "never",
                "--network",
                "none",
                "--user",
                "0",
                "--tmpfs",
                "/tmp",  # noqa: S108
                "--volume",
                f"{temporary}:/.sbom:ro",
                "--env",
                "SYFT_CHECK_FOR_APP_UPDATE=false",
                "--env",
                "SYFT_FILE_METADATA_SELECTION=none",
                "--entrypoint",
                "/.sbom/syft",
                image,
                "scan",
                "dir:/",
                "--override-default-catalogers",
                "image",
                "--exclude",
                "./proc/**",
                "--exclude",
                "./sys/**",
                "--exclude",
                "./.sbom/**",
                "--source-name",
                name,
                "--source-version",
                version,
                "--quiet",
                "--output",
                "spdx-json",
            ]
        )
    document = json.loads(output)
    if len(document["packages"]) < 2:  # noqa: PLR2004 -- the image itself is one package
        raise ValueError(f"the scan of {image} found no packages")
    return without_files(document)


def image_command(args: argparse.Namespace) -> None:
    service, _, tag = args.image.rpartition("/")[2].partition(":")
    document = scan_image(args.image, service, tag)
    crates: list[Component] = []
    if service in IMAGE_CRATES:
        machine = capture(["docker", "image", "inspect", "--format", "{{.Architecture}}", args.image]).decode().strip()
        target = {"amd64": "x86_64", "arm64": "aarch64"}[machine]
        crates = rust_components(*IMAGE_CRATES[service], f"{target}-unknown-linux-gnu")
        add_components(document, crates)
    with container(args.image) as identity:
        export = subprocess.Popen(["docker", "export", identity], stdout=subprocess.PIPE)  # noqa: S603, S607
        if export.stdout is None:
            raise RuntimeError("docker export has no output")
        texts, stated = image_licenses(export.stdout)
        export.stdout.read()
        if export.wait():
            raise RuntimeError(f"docker export of {args.image} failed")
    add_stated_licenses(document, stated)
    write(args.out, image_file_name(args.image), document, render_notices(document, [*texts, *component_texts(crates)]))


def package_names(version: str) -> dict[str, list[str]]:
    return {
        "python": list(distributions.manifests("python", version)),
        "npm": list(distributions.manifests("npm", version)),
        "audio": ["sie-audio-prep"],
        "helm": ["sie-cluster"],
    }


def package_file_name(family: str, name: str) -> str:
    return f"{family}-{name.removeprefix('@').replace('/', '-')}"


def package_components(family: str, name: str) -> list[Component]:
    if family == "python":
        return python_components(name)
    if family == "npm":
        return npm_components(name)
    return helm_components() if family == "helm" else rust_components(*AUDIO_CRATE, "x86_64-unknown-linux-gnu")


def packages_command(args: argparse.Namespace) -> None:
    timestamp = int(capture(["git", "log", "-1", "--format=%ct"]))
    created = datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    revision = capture(["git", "rev-parse", "HEAD"]).decode().strip()
    names = package_names(args.version)
    for family in args.family or names:
        for name in names[family]:
            components = package_components(family, name)
            document = package_document(name, args.version, revision, created)
            add_components(document, components)
            notices = render_notices(document, component_texts(components))
            write(args.out, package_file_name(family, name), document, notices)


def sbom_files(names: Iterable[str]) -> set[str]:
    return {f"{name}{suffix}" for name in names for suffix in (".spdx.json", ".notices.txt")}


def image_names(path: Path) -> list[str]:
    names = [image_file_name(image) for image in path.read_text().split()]
    if not names:
        raise ValueError("the image list is empty")
    return names


def check_images_command(args: argparse.Namespace) -> None:
    """Require one complete download for each image: a directory with its files and provenance."""
    for name in image_names(args.images):
        directories = [path.parent for path in args.input.glob(f"*/{name}.spdx.json")]
        if len(directories) != 1:
            raise ValueError(f"expected one SBOM download for {name}, found {len(directories)}")
        manifest = release_artifact.validate_manifest(
            directories[0],
            kind="sbom-image",
            version=args.version,
            tag_name=f"v{args.version}",
            source_revision=args.source_revision,
            run_id=args.run_id,
        )
        if {item["name"] for item in manifest["files"]} != sbom_files([name]):
            raise ValueError(f"unexpected files in the SBOM download for {name}")


def bundle_command(args: argparse.Namespace) -> None:
    """Pack every SBOM and notice file into one archive with the same bytes on every run."""
    names = image_names(args.images) + [
        package_file_name(family, name) for family, items in package_names(args.version).items() for name in items
    ]
    expected = sbom_files(names)
    files = [path for path in args.input.rglob("*") if path.is_file() and path.name != release_artifact.MANIFEST]
    files.sort(key=lambda path: path.name)
    found = [path.name for path in files]
    if len(set(found)) != len(found) or set(found) != expected:
        raise ValueError(f"SBOM files differ from the release: {sorted(set(found) ^ expected)}")
    args.out.mkdir(parents=True, exist_ok=False)
    prefix = f"sie-sbom-v{args.version}"
    with (
        (args.out / f"{prefix}.tar.gz").open("wb") as output,
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for path in files:
            member = tarfile.TarInfo(f"{prefix}/{path.name}")
            member.size, member.mode = path.stat().st_size, 0o644
            with path.open("rb") as source:
                archive.addfile(member, source)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    image = commands.add_parser("image", help="scan one loaded image")
    image.add_argument("--image", required=True)
    packages = commands.add_parser("packages", help="read the packages from the locks")
    packages.add_argument("--family", choices=["python", "npm", "audio", "helm"], action="append")
    packages.add_argument("--version", required=True)
    for command in (image, packages):
        command.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("check-images", help="check the downloaded image SBOMs")
    check.add_argument("--source-revision", required=True)
    check.add_argument("--run-id", required=True)
    bundle = commands.add_parser("bundle", help="pack all files into the release archive")
    bundle.add_argument("--out", type=Path, required=True)
    for command in (check, bundle):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--images", type=Path, required=True, help="file that lists every released image")
        command.add_argument("--version", required=True)
    args = parser.parse_args()
    {
        "image": image_command,
        "packages": packages_command,
        "check-images": check_images_command,
        "bundle": bundle_command,
    }[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
