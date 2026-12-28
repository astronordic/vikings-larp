"""Writes licenses/THIRD-PARTY.txt: the licence texts of the libraries built into both programs.

Run from anywhere, after a change of dependencies: python scripts/release/third-party-licenses.py
It asks Cargo which crates are linked for Windows, takes their texts from Cargo's own copies and
those of the launcher's npm packages from launcher/node_modules. No network. Packages that come
without one have it in licenses/upstream, copied from their repositories; others are listed by name.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "licenses" / "THIRD-PARTY.txt"
TARGET = "x86_64-pc-windows-msvc"
NPM = ["@tauri-apps/api", "@tauri-apps/plugin-dialog"]
# Nothing is asked for a program made with these.
FREE = {"0BSD", "BSL-1.0", "CC0-1.0", "MIT-0", "Unlicense", "Zlib"}
UPSTREAM = {
    "alloc-stdlib": "rust-alloc-no-stdlib",
    "iced-x86": "iced",
    "webview2-com": "webview2-rs",
    "webview2-com-sys": "webview2-rs",
    "@tauri-apps/plugin-dialog": "tauri-plugins-workspace",
}
TEXT = re.compile(r"^(licen[cs]e|copying|copyright|notice|third[-_]party)(?!.*\.(rs|toml|json|spdx)$)", re.I)
# The other side of a choice that has MIT's text.
OTHER = re.compile(r"apache|unlicense|bsl|boost|zlib|isc|cc0|^licen[cs]e(\.\w+)?$", re.I)


def cargo(*args):
    return subprocess.run(["cargo", *args, "--offline", "--locked"], cwd=ROOT, check=True, capture_output=True, encoding="utf-8").stdout


def linked():
    """Every crate of others that is linked into a program: {(name, version): package}."""
    found = {}
    for manifest, package in ((ROOT / "Cargo.toml", "larp"), (ROOT / "launcher/src-tauri/Cargo.toml", "vikings-larp-launcher")):
        where = ["--manifest-path", str(manifest)]
        known = json.loads(cargo("metadata", *where, "--format-version", "1", "--filter-platform", TARGET))["packages"]
        by_name = {(p["name"], p["version"]): p for p in known if p["source"]}
        tree = cargo("tree", *where, "-p", package, "--target", TARGET, "-e", "normal,no-proc-macro", "--prefix", "none", "-f", "{p}")
        for line in tree.splitlines():
            name, version = line.split()[:2]
            if (name, version[1:]) in by_name:
                found[name, version[1:]] = by_name[name, version[1:]]
    return found


def texts(folder, licence):
    """The texts to pass on, those of C sources in the package too: of a choice of licences only
    MIT's, when it has a file of its own."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and TEXT.match(p.name) and "node_modules" not in p.relative_to(folder).parts)
    choice = (" OR " in licence or "/" in licence) and " AND " not in licence
    if choice and any("mit" in p.name.lower() for p in files):
        files = [p for p in files if not OTHER.search(p.name)]
    return list(dict.fromkeys(p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip() for p in files))


def main():
    users, missing, sources = {}, [], []
    packages = [(f"{n} {v}", p["license"] or "", Path(p["manifest_path"]).parent, p) for (n, v), p in sorted(linked().items())]
    for name in NPM:
        folder = ROOT / "launcher/node_modules" / name
        info = json.loads((folder / "package.json").read_text(encoding="utf-8"))
        packages.append((f"{name} {info['version']}", info["license"], folder, info))
    for title, licence, folder, info in packages:
        if set(re.split(r" OR |/", licence)) & FREE:
            continue
        if "MPL" in licence:
            sources.append(f"{title}: https://crates.io/crates/{title.split()[0]}/{title.split()[1]}")
        found = texts(folder, licence)
        if not found and (name := UPSTREAM.get(title.split()[0])):
            found = [(ROOT / "licenses/upstream" / f"{name}.txt").read_text(encoding="utf-8").strip()]
        if not found:
            missing.append(f"{title}: {licence}, {info.get('repository')}")
        for text in found:
            users.setdefault(text, []).append(f"{title} ({licence})")
    rule = "=" * 80
    head = "Licence texts of the libraries built into vikings-larp.exe and vikings-larp-launcher.exe.\nMade by scripts/release/third-party-licenses.py."
    if sources:
        head += "\n\nThe unchanged sources of the libraries under the Mozilla Public License 2.0:\n" + "\n".join(sources)
    if missing:
        head += "\n\nThese come without a licence text; their licence is the one named here:\n" + "\n".join(missing)
    body = "".join(f"\n\n{rule}\n" + "\n".join(names) + f"\n{rule}\n\n{text}" for text, names in users.items())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(head + body + "\n", encoding="utf-8", newline="\n")
    print(f"{len(packages)} libraries, {len(users)} texts, {OUT.stat().st_size // 1024} KiB, {len(missing)} without a text")


if __name__ == "__main__":
    main()
