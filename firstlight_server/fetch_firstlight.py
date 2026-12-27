"""Downloads and extracts ONLY native_runner/ + the 2 pretrained FirstLight_CR checkpoints
(HOF26 hog26-specialist1.pt + General checkpoint-step-00000460.pt) during Docker build.
Zero git dependency, zero BuildKit heredoc syntax required.
"""
from __future__ import annotations

import ssl
import tarfile
import urllib.request
from pathlib import Path

URL = "https://github.com/Jaasssoooonnnnn/FirstLight_CR/archive/refs/heads/main.tar.gz"
OUT_ROOT = Path("/app/FirstLight_CR")
KEEP_EXACT = {
    "checkpoints/2_6hog_expert/hog26-specialist1.pt",
    "checkpoints/General/checkpoint-step-00000460.pt",
}


def main() -> None:
    print(f"Streaming FirstLight_CR archive from {URL}...", flush=True)
    ctx = ssl.create_default_context()
    req = urllib.request.Request(URL, headers={"User-Agent": "CRFirstLightV5/1.0"})
    with urllib.request.urlopen(req, timeout=240, context=ctx) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            count = 0
            for m in tf:
                if not m.isfile():
                    continue
                parts = m.name.split("/", 1)
                if len(parts) < 2:
                    continue
                rel = parts[1]
                if rel.startswith("native_runner/") or rel in KEEP_EXACT:
                    dest = OUT_ROOT / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(m)
                    if src is None:
                        continue
                    with src, open(dest, "wb") as dst:
                        while True:
                            buf = src.read(1 << 16)
                            if not buf:
                                break
                            dst.write(buf)
                    count += 1
    print(f"Extracted {count} FirstLight_CR files cleanly.", flush=True)
    for req_rel in KEEP_EXACT:
        p = OUT_ROOT / req_rel
        assert p.exists() and p.stat().st_size > 10_000_000, f"Missing checkpoint: {p}"
        print(f"  Verified {req_rel}: {p.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
