"""
Download GPT-2-tokenized FineWeb-10B shards (100M tokens each) from the Hugging Face
dataset kjj0/fineweb10B-gpt2, as used by nanoGPT / modded-nanogpt.

    python download_fineweb.py --num_train_shards 10  # 7500-step runs (983M tokens)
    python download_fineweb.py --num_train_shards 20  # 15000-step runs (1.97B tokens)

Uses only the standard library; set HTTPS_PROXY if your network needs a proxy.
"""

import argparse
import os
import struct
import urllib.request

URL = "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main/{}"


def valid(path: str) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) < 1024:
        return False
    magic, version, ntok = struct.unpack("<3i", open(path, "rb").read(12))
    return (
        magic == 20240520
        and version == 1
        and os.path.getsize(path) == 1024 + 2 * ntok
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_train_shards", type=int, default=10)
    ap.add_argument("--out_dir", default="data/fineweb10B")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    names = ["fineweb_val_000000.bin"] + [
        f"fineweb_train_{i:06d}.bin"
        for i in range(1, args.num_train_shards + 1)
    ]
    for name in names:
        path = os.path.join(args.out_dir, name)
        if valid(path):
            print(f"have {name}")
            continue
        print(f"downloading {name}", flush=True)
        urllib.request.urlretrieve(URL.format(name), path + ".part")
        os.replace(path + ".part", path)
        assert valid(path), f"corrupt download: {path}"


if __name__ == "__main__":
    main()
