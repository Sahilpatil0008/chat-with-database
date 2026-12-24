"""Download and locate the trained language model. No account, login or API key is involved.

    python -m app.services.model_store   # download the model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import DATA_DIR, Settings, get_settings

REGISTRY = "https://registry-1.docker.io/v2"
CHUNK = 1 << 20


@dataclass(frozen=True)
class ModelFile:
    label: str
    repository: str      # public repository on Docker Hub
    digest: str          # SHA-256 of the weights; the download is refused if it differs
    size: int
    memory: str

    @property
    def path(self) -> Path:
        return DATA_DIR / "models" / f"{self.label.lower().replace(' ', '-')}.gguf"


MODELS = {
    "qwen3.5-4b": ModelFile("Qwen3.5 4B", "ai/qwen3.5", "sha256:00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4", 2740937888, "5 GB"),
}


def model_path(settings: Settings) -> Path | None:
    """The model file to load, or None when it has not been downloaded."""
    path = Path(settings.model_path) if settings.model_path else MODELS[settings.model_name].path
    return path if path.is_file() else None


def download(name: str, progress: Callable[[int, int], None] | None = None) -> Path:
    """Fetch the weights, resuming a partial download, and verify them before use."""
    model = MODELS[name]
    if model.path.is_file():
        return model.path
    model.path.parent.mkdir(parents=True, exist_ok=True)
    partial = model.path.with_suffix(".part")
    done = partial.stat().st_size if partial.exists() else 0
    if done < model.size:
        with urllib.request.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{model.repository}:pull", timeout=30) as r:
            token = json.load(r)["token"]      # anonymous token that the registry gives to everyone
        request = urllib.request.Request(f"{REGISTRY}/{model.repository}/blobs/{model.digest}", headers={"Authorization": f"Bearer {token}"})
        if done:
            request.add_header("Range", f"bytes={done}-")
        with urllib.request.urlopen(request, timeout=60) as source:
            resumed = done > 0 and source.status == 206
            done = done if resumed else 0
            with open(partial, "ab" if resumed else "wb") as target:
                while block := source.read(CHUNK):
                    target.write(block)
                    done += len(block)
                    if progress:
                        progress(min(done, model.size), model.size)
    if partial.stat().st_size < model.size:
        raise RuntimeError("The download stopped early. Run it again to continue where it left off.")
    with open(partial, "rb") as f:
        actual = "sha256:" + hashlib.file_digest(f, "sha256").hexdigest()
    if actual != model.digest:
        partial.unlink()
        raise RuntimeError("The downloaded file failed its integrity check and was deleted. Try again.")
    partial.replace(model.path)
    return model.path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    name = get_settings().model_name
    last = -1

    def show(done: int, total: int) -> None:
        nonlocal last
        if (pct := 100 * done // total) != last:
            last = pct
            print(f"\rDownloading {MODELS[name].label}: {pct}% of {total / 1e9:.1f} GB", end="", flush=True)
    try:
        path = download(name, show)
    except (OSError, RuntimeError) as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        return 1
    print(f"\nReady: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
