"""Profile exact ZipBurger segment sizes. Usage: python gguf_profile.py MODEL [--segment-blocks N]
Requires the gguf package from llama.cpp (pip install gguf).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType


def profile(path, segment_blocks):
    if not 1 <= segment_blocks <= 0xffffffff:
        raise ValueError("segment size must fit a nonzero u32")
    if "-partial" in path.name:
        raise ValueError("an Ollama download is incomplete")
    total = Counter()
    tensors = []
    for tensor in GGUFReader(path).tensors:
        if tensor.tensor_type != GGMLQuantizationType.MXFP4:
            continue
        blocks = tensor.data.reshape(-1, 17)
        counts = Counter()
        for start in range(0, len(blocks), segment_blocks):
            chunk = blocks[start:start + segment_blocks]
            if np.any(chunk[:, 0] == 255):
                raise ValueError(f"{tensor.name}: invalid E8M0 scale")
            bases = np.ascontiguousarray(chunk[:, 1:]).view("V16").ravel()
            unique = len(np.unique(bases))
            width = 1 if unique <= 256 else 2 if unique <= 65536 else 4
            dictionary_bytes = 16 * unique + (width + 1) * len(chunk)
            counts.update(blocks=len(chunk), repeated_bases=len(chunk) - unique,
                          segments=1, dictionary_segments=int(dictionary_bytes < chunk.nbytes),
                          raw_bytes=chunk.nbytes, segment_bytes=9 + min(chunk.nbytes, dictionary_bytes))
        tensors.append(dict(name=tensor.name, **counts))
        total.update(counts)
    return dict(segment_blocks=segment_blocks, mxfp4_tensors=tensors, totals=dict(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--segment-blocks", type=int, default=4096)
    args = parser.parse_args()
    print(json.dumps(profile(args.model, args.segment_blocks), indent=2))
