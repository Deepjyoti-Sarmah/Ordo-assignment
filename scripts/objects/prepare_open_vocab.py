#!/usr/bin/env python3
"""Bake a text vocabulary into YOLOE weights once, so detection runs offline.

YOLOE needs a MobileCLIP text encoder (and the CLIP tokenizer package) only to
embed class prompts. This one-time step embeds the prompts and saves new
weights; `ordo objects --weights <out>` then needs neither. Run it with the
tokenizer as a throwaway extra (not part of the lock):

    uv run --group detect --with "clip @ git+https://github.com/ultralytics/CLIP.git" \\
        python scripts/objects/prepare_open_vocab.py \\
        --weights .cache/models/yoloe-11s-seg.pt --vocabulary store \\
        --output .cache/models/yoloe-11s-seg-store.pt

`mobileclip_blt.ts` must sit next to the input weights (see docs/objects.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# Prompt -> inventory label. "person" is required: it drives blurring.
VOCABULARIES: dict[str, dict[str, str]] = {
    "store": {
        "person": "person",
        "store shelf with products": "shelf section",
        "fire extinguisher": "fire extinguisher",
        "shopping cart": "shopping cart",
        "shopping basket": "shopping basket",
        "refrigerator glass door": "fridge/freezer door",
        "chest freezer": "fridge/freezer door",
        "aisle sign": "sign",
        "hanging sign board": "sign",
        "price tag": "price tag",
        "door": "door",
        "produce crate": "produce crate",
        "cash register": "checkout",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--vocabulary", choices=sorted(VOCABULARIES), default="store")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    weights = args.weights.resolve()
    output = args.output.resolve()
    prompts = VOCABULARIES[args.vocabulary]
    from ultralytics import YOLOE

    os.chdir(weights.parent)  # attempt_download_asset finds mobileclip_blt.ts here
    model = YOLOE(str(weights))
    names = list(prompts)
    model.set_classes(names, model.get_text_pe(names))
    model.save(str(output))
    sidecar = output.with_suffix(".labels.json")
    sidecar.write_text(
        json.dumps(
            {
                "base_weights": weights.name,
                "base_weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                "prompt_to_label": prompts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(output, hashlib.sha256(output.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
