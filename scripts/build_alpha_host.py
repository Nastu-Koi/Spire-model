"""Build the pinned AlphaDefect headless host against a local Steam installation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = "800db3039162647bf0ad13ed379f155cc5806f5f"
VERSION = "v0.114.0"
GAME_SHA256 = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"
SOURCE_URL = "https://github.com/hmty-CHEN/AlphaDefect-Public.git"
PATHS = ("LICENSE", "NOTICE.md", "engine/Sts2Headless", "engine/catalog/vocab.txt",
         "engine/catalog/aliases.txt", "engine/catalog/no_downside_relics.txt",
         "engine/game_version.txt", "tools/extract_pck.py")


def stage_sources(source, destination):
    entries = subprocess.check_output(["git", "-C", source, "ls-tree", "-r", "-z",
                                       REVISION, "--", *PATHS])
    if not entries:
        raise ValueError(f"Pinned sources missing at {source}")
    for record in entries.rstrip(b"\0").split(b"\0"):
        meta, name = record.decode().split("\t", 1)
        oid = meta.split()[2]
        local = source / name
        content = local.read_bytes() if local.is_file() else b""
        if hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest() != oid:
            content = subprocess.check_output(["git", "-C", source, "cat-file", "blob", oid])
        output = destination / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
    for name in ("run-session.patch", "game-v114.patch"):
        patch = ROOT / "alpha_host" / name
        subprocess.run(["patch", "--batch", "-p1", "-i", patch],
                       cwd=destination, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", required=True, type=Path)
    parser.add_argument("--source", type=Path, help="Existing AlphaDefect Git checkout containing the pinned revision")
    args = parser.parse_args()
    install = args.game_dir.resolve()
    info = json.loads((install / "release_info.json").read_text())
    if info["version"] != VERSION:
        parser.error(f"Expected {VERSION}, found {info['version']}")
    cache = ROOT / "build/alpha-native"
    cache.mkdir(parents=True, exist_ok=True)
    source = args.source or cache / "source"
    if not args.source and not (source / ".git").exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", SOURCE_URL, source], check=True)
    upstream = cache / "upstream"
    stage_sources(source, upstream)
    dll, = install.glob("data_*/sts2.dll")
    if hashlib.sha256(dll.read_bytes()).hexdigest() != GAME_SHA256:
        parser.error("Installed game assembly does not match the verified v0.114.0 build")
    game = ROOT / "build/alpha-game"
    game.mkdir(exist_ok=True)
    english = game / "res/localization/eng"
    archive = ROOT / "build/alpha-game-v113/res/localization/eng"
    cards = english / "cards.json"
    if not archive.exists() and cards.is_file() and hashlib.sha256(cards.read_bytes()).hexdigest() == (
        "160985235f6305efd5f7c64cecf129380019d519e19e7276109be1ffa9505acc"
    ):
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=archive.parent) as staged:
            saved = Path(staged) / "eng"
            shutil.copytree(english, saved)
            saved.rename(archive)
    for assembly in dll.parent.glob("*.dll"):
        # A host can start between waves, long after Steam has updated its install.
        # Each process must load the version against which this adapter was built.
        target = game / assembly.name
        with tempfile.NamedTemporaryFile(dir=game, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copyfile(assembly, temporary)
            temporary.chmod(0o644)
            if assembly == dll and hashlib.sha256(temporary.read_bytes()).hexdigest() != GAME_SHA256:
                raise ValueError("Steam changed sts2.dll during staging")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    pck, = install.glob("*.pck")
    subprocess.run([sys.executable, "-I", upstream / "tools/extract_pck.py", pck,
                    game / "res", "localization/eng/", "localization/zhs/",
                    "localization/completion.json"], check=True)
    subprocess.run(["dotnet", "build", "-c", "Release", ROOT / "alpha_host"], check=True)


if __name__ == "__main__":
    main()
