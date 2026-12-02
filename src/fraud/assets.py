"""SHA256 manifest for the reference artifact set.

The exact v59 score depends on the exact pool of OOF files, so the artifact tree
is frozen: ``reference/assets_manifest.sha256`` lists every file the pipeline
reads. ``verify`` reports missing/modified files before a reproduction run.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

MANIFEST_NAME = "assets_manifest.sha256"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def iter_asset_files(artifacts: Path):
    """Yield every file the stack reads, sorted for a stable manifest."""
    for sub in ("public_oofs", "oof_and_preds", "public_frontier"):
        root = artifacts / sub
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in {".npy", ".npz", ".csv", ".json"}:
                yield p


def write_manifest(artifacts: Path, out_path: Path) -> int:
    lines = []
    for p in iter_asset_files(artifacts):
        lines.append(f"{sha256(p)}  {p.relative_to(artifacts).as_posix()}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def read_manifest(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        entries[rel] = digest
    return entries


def verify_assets(artifacts: Path, manifest: Path, strict: bool = False) -> list[str]:
    """Return a list of problems (empty when everything matches)."""
    if not manifest.exists():
        return [f"manifest not found: {manifest}"]
    expected = read_manifest(manifest)
    problems = []
    for rel, digest in expected.items():
        p = artifacts / rel
        if not p.exists():
            problems.append(f"missing: {rel}")
            continue
        if sha256(p) != digest:
            problems.append(f"modified: {rel}")
    if strict:
        for p in iter_asset_files(artifacts):
            rel = p.relative_to(artifacts).as_posix()
            if rel not in expected:
                problems.append(f"unexpected: {rel}")
    return problems


def cli(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[2]
    artifacts = root / "artifacts"
    manifest = root / "reference" / MANIFEST_NAME
    cmd = argv[0] if argv else "verify"

    if cmd == "write":
        n = write_manifest(artifacts, manifest)
        print(f"wrote {n} entries -> {manifest}")
        return 0
    if cmd == "verify":
        problems = verify_assets(artifacts, manifest)
        if not problems:
            print("assets OK")
            return 0
        print(f"{len(problems)} problem(s):")
        for p in problems[:50]:
            print(f"  {p}")
        return 1
    print("usage: python -m fraud.assets [write|verify]")
    return 2


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
