#!/usr/bin/env python3
"""Download and SHA256-verify the four pinned Table III checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_path(folder, relative):
    path = (folder / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(folder.resolve()) or path == folder.resolve():
        raise ValueError(f"Unsafe checkpoint path: {relative}")
    return path


def verify(folder, artifact):
    if not artifact.get("files"):
        raise ValueError("Checkpoint manifest does not pin any files")
    for relative, spec in artifact["files"].items():
        path = safe_path(folder, relative)
        if not path.is_file() or path.stat().st_size != spec["size_bytes"]:
            raise ValueError(f"Missing or truncated checkpoint file: {path}")
        if sha256(path) != spec["sha256"]:
            raise ValueError(f"SHA256 mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["baseline", "ricl", "victr", "vfe", "all"])
    parser.add_argument("--work-dir", type=Path, default=HERE / "local")
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    names = list(manifest["artifacts"]) if args.model == "all" else [args.model]
    for name in names:
        artifact = manifest["artifacts"][name]
        target = safe_path(args.work_dir.resolve() / "checkpoints", artifact["path"])
        folder = target.parent if name == "vfe" else target
        if not args.verify_only:
            if artifact.get("status") != "published" or not artifact.get("revision"):
                parser.error(f"{name}: checkpoint upload is not complete")
            # Check every remote path before passing it to the downloader.
            for relative in artifact["files"]:
                safe_path(folder, relative)
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=artifact["repo_id"], revision=artifact["revision"], local_dir=folder,
                allow_patterns=list(artifact["files"]) + ["README.md", "SHA256SUMS", "FILES.json", "release.json"],
            )
        verify(folder, artifact)
        print(f"Verified {name}: {target}", flush=True)


if __name__ == "__main__":
    main()
