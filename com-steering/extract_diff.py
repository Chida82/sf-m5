#!/usr/bin/env python3
"""Recover a published abliteration's edit subspace from its weights, by range reads.

A derivative that ships only weights (no edit file) still carries W' = W - s B B^T W
in its residual writers, so the left singular vectors of W' - W span B. Only the
pure-BF16 writers are read: `attention.wo` of the GDP mixers and
`routed_expert_up_proj` of the MoE blocks. The other writers carry an MXFP8
`qscale_weight` and their published values sit on the FP8 grid, whose rounding
noise would swamp the edit in a difference. Every block has at least one BF16
writer, so every block gets a basis. Base tensors are cached once (every
mistralai revision after 9cd610c3 changed only README and metadata).

  extract_diff.py REPO OUT.npz [--rank 3]

OUT holds `rows` (40 x 3072, the dominant direction per block, zero where the
block is unedited), `B<b>` (3072 x rank), `sv<b>` (top singular values),
`s<b>` (per-column strength estimate 1 - |u^T W'| / |u^T W|).
"""

import argparse
import json
import os
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BASE = 'mistralai/NemoChonk-Nano-95B-A7B-Preview'
CACHE = Path(os.path.expanduser('~/.sf/m5/steering-eval/vectors/base-bf16'))


def get(repo, path, rng=None):
    req = urllib.request.Request(f'https://huggingface.co/{repo}/resolve/main/{path}',
                                 headers={'Range': f'bytes={rng[0]}-{rng[1] - 1}'} if rng else {})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise


class Repo:
    def __init__(self, repo):
        self.repo = repo
        self.index = json.loads(get(repo, 'consolidated.safetensors.index.json'))['weight_map']
        self.heads = {}

    def head(self, shard):
        if shard not in self.heads:
            n = struct.unpack('<Q', get(self.repo, shard, (0, 8)))[0]
            self.heads[shard] = (8 + n, json.loads(get(self.repo, shard, (8, 8 + n))))
        return self.heads[shard]

    def tensor(self, name):
        shard = self.index[name]
        base, h = self.head(shard)
        t = h[name]
        assert t['dtype'] == 'BF16', (self.repo, name, t['dtype'])
        lo, hi = t['data_offsets']
        raw = get(self.repo, shard, (base + lo, base + hi))
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t['shape'])


def writers(pattern):
    """[(block, checkpoint tensor)] for the BF16 writers, blocks counted by mixers."""
    out, pos, block = [], 0, -1
    while pos < len(pattern):
        ch = pattern[pos]
        if ch in 'M*':
            block += 1
            if ch == 'M':
                out.append((block, f'layers.{pos}.attention.wo.weight'))
            if pos + 1 < len(pattern) and pattern[pos + 1] == 'E':
                out.append((block, f'layers.{pos}.routed_expert_up_proj.weight'))
                pos += 2
                continue
        pos += 1
    return out


def base_tensor(base, name):
    p = CACHE / f'{name}.npy'
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(p.with_suffix('.tmp.npy'), base.tensor(name))
        p.with_suffix('.tmp.npy').rename(p)
    return np.load(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('repo')
    ap.add_argument('out')
    ap.add_argument('--rank', type=int, default=3)
    a = ap.parse_args()
    pattern = json.loads(get(BASE, 'params.json'))['hybrid_layer_pattern']
    base, der = Repo(BASE), Repo(a.repo)
    wl = writers(pattern)
    missing = [n for _, n in wl if n not in der.index]
    if missing:
        sys.exit(f'{a.repo}: {len(missing)} writers missing, e.g. {missing[0]}')

    def pair(item):
        b, n = item
        w = base_tensor(base, n)
        return b, n, w, der.tensor(n)
    blocks = {}
    with ThreadPoolExecutor(8) as ex:
        for b, n, w, w2 in ex.map(pair, wl):
            d = (w2 - w).astype(np.float64)
            rel = np.linalg.norm(d) / np.linalg.norm(w)
            print(f'{a.repo} {n}: block {b} |dW|/|W| {rel:.4f}', flush=True)
            if rel > 1e-6:
                blocks.setdefault(b, []).append((d, w.astype(np.float64), w2.astype(np.float64)))
    rows = np.zeros((40, 3072))
    out = {}
    for b, items in sorted(blocks.items()):
        u, sv, _ = np.linalg.svd(np.concatenate([d for d, _, _ in items], axis=1), full_matrices=False)
        basis = u[:, :a.rank]
        s = [1 - np.linalg.norm(np.concatenate([basis[:, i] @ w2 for _, _, w2 in items])) /
             np.linalg.norm(np.concatenate([basis[:, i] @ w for _, w, _ in items])) for i in range(a.rank)]
        rows[b] = basis[:, 0]
        out[f'B{b}'], out[f'sv{b}'], out[f's{b}'] = basis, sv[:8], np.array(s)
        print(f'block {b}: sv {np.round(sv[:5] / sv[0], 3)} s {np.round(s, 3)}', flush=True)
    np.savez(a.out, rows=rows, **out)
    print(f'{a.out}: {len(blocks)} edited blocks')


if __name__ == '__main__':
    main()
