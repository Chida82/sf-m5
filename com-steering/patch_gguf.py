#!/usr/bin/env python3
"""Bake a refusal-removal edit into a clone of the Nano GGUF, for A/B arms.

Every published Mistral 5 abliteration edits only the dense residual writers:
W' = W - s B B^T W, B a 3072 x k orthonormal basis per block. In antirez's GGUF
those writers are Q8_0 (gdp_out, attn_output, ffn_down, ffn_down_shexp,
moe_up_proj) and the MXFP4 experts are untouched, so an arm is the base file
cloned (APFS clonefile: only rewritten blocks take space) with those tensors
dequantized, edited and requantized in place.

A spec is an .npz mapping GGUF tensor names to the edit: `B:<name>` (3072 x k)
and `s:<name>` (scalar). Blocks are the 40 mixers in pattern order; a dense FFN
belongs to the mixer before it (the convention of the published edits).

  patch_gguf.py spec-mrfk NPZ OUT        mrfakename abliteration-edit.npz (rank-1, per block/kind scales)
  patch_gguf.py spec-ou ST OUT [--cols 0,1,2] [--s S]   OpenUncensored abliteration_edit.safetensors
  patch_gguf.py spec-blocks NPZ OUT --s S [--key K]   per-block unit rows (40 x 3072), one scale everywhere
  patch_gguf.py measure SPEC             |B^T W| per edited tensor on the base file
  patch_gguf.py apply SPEC ARM           write ~/.sf/m5/steering-eval/arms/ARM.gguf
  patch_gguf.py rows NPZ ARM [--only close|hedge|all] [--from ARM0]
                                         splice published output.weight rows (ids, base, edit Q8_0 bytes):
                                         the short-thinking edit's [/THINK] row (id 35) and hedge-word rows
"""

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'gguf' / 'NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf'
ARMS = Path(os.path.expanduser('~/.sf/m5/steering-eval/arms'))
Q8_0 = 8
MIX = ('gdp_out', 'attn_output')
FFN = ('ffn_down', 'ffn_down_shexp', 'moe_up_proj')


def read_gguf(path):
    """(metadata, {name: (dims, type, absolute offset)})."""
    with open(path, 'rb') as f:
        g = f.read(64 << 20)
    off = 8
    nt, nkv = struct.unpack_from('<QQ', g, off)
    off += 16
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

    def rstr():
        nonlocal off
        n = struct.unpack_from('<Q', g, off)[0]
        off += 8
        s = g[off:off + n].decode('utf-8', 'replace')
        off += n
        return s

    def rval(t):
        nonlocal off
        if t == 8:
            return rstr()
        if t == 9:
            at, n = struct.unpack_from('<IQ', g, off)
            off += 12
            return [rval(at) for _ in range(n)]
        v = struct.unpack_from('<' + fmt[t], g, off)[0]
        off += size[t]
        return v

    meta = {}
    for _ in range(nkv):
        k = rstr()
        t = struct.unpack_from('<I', g, off)[0]
        off += 4
        meta[k] = rval(t)
    infos = []
    for _ in range(nt):
        name = rstr()
        nd = struct.unpack_from('<I', g, off)[0]
        off += 4
        dims = struct.unpack_from('<' + 'Q' * nd, g, off)
        off += 8 * nd
        ty, o = struct.unpack_from('<IQ', g, off)
        off += 12
        infos.append((name, dims, ty, o))
    al = meta.get('general.alignment', 32)
    data0 = (off + al - 1) // al * al
    return meta, {n: (d, t, data0 + o) for n, d, t, o in infos}


def block_writers(pattern):
    """{block: [(gguf tensor, 'mix'|'ffn', checkpoint layer)]}, mirroring mistral5_convert.parse_hybrid_pattern."""
    out, blk, pos, block = {}, 0, 0, -1
    while pos < len(pattern):
        ch = pattern[pos]
        if ch in 'M*':
            block += 1
            fused = pos + 1 < len(pattern) and pattern[pos + 1] == 'E'
            out.setdefault(block, []).append((f'blk.{blk}.{"gdp_out" if ch == "M" else "attn_output"}.weight', 'mix', pos))
            if fused:
                out[block] += [(f'blk.{blk}.{t}.weight', 'ffn', pos) for t in ('ffn_down_shexp', 'moe_up_proj')]
            pos += 2 if fused else 1
        elif ch == '-':
            out.setdefault(block, []).append((f'blk.{blk}.ffn_down.weight', 'ffn', pos))
            pos += 1
        else:
            sys.exit(f'pattern char {ch!r}')
        blk += 1
    assert len(out) == 40, len(out)
    return out


def writers():
    meta, _ = read_gguf(BASE)
    return block_writers(meta['mistral5.hybrid_layer_pattern'])


def save(out, spec):
    np.savez(out, **{f'B:{n}': b.astype(np.float32) for n, (b, _) in spec.items()},
             **{f's:{n}': np.float32(s) for n, (_, s) in spec.items()})
    print(f'{out}: {len(spec)} tensors, blocks {sorted({int(n.split(".")[1]) for n in spec})[:3]}...')


def spec_mrfk(a):
    z = np.load(a.src, allow_pickle=False)
    q = z['Q'].astype(np.float64)
    w, spec = writers(), {}
    for b, kind, s in zip(z['blocks'], z['kinds'], z['scales']):
        for name, k, _ in w[int(b)]:
            if k == str(kind):
                spec[name] = (q, float(s))
    save(a.out, spec)


def spec_ou(a):
    raw = Path(a.src).read_bytes()
    n = struct.unpack('<Q', raw[:8])[0]
    h = json.loads(raw[8:8 + n])
    cols = [int(c) for c in a.cols.split(',')]

    def t(k):
        lo, hi = h[k]['data_offsets']
        return np.frombuffer(raw[8 + n + lo:8 + n + hi], np.float32).reshape(h[k]['shape']).astype(np.float64)
    strength = float(h['__metadata__']['strength'])
    w, spec = writers(), {}
    for k in h:
        if k.startswith('B.'):
            b = int(k[2:])
            basis = t(k)[:, cols]
            for name, _, _ in w[b]:
                spec[name] = (basis, a.s if a.s is not None else strength)
    save(a.out, spec)


def spec_blocks(a):
    rows = np.load(a.src, allow_pickle=False)[a.key].astype(np.float64)
    assert rows.shape == (40, 3072), rows.shape
    w, spec = writers(), {}
    for b in range(40):
        nrm = np.linalg.norm(rows[b])
        if nrm > 0:
            for name, _, _ in w[b]:
                spec[name] = ((rows[b] / nrm)[:, None], a.s)
    save(a.out, spec)


def spec_fuse(a):
    """Per block: bisector (sign-aligned normalised sum) or span (orthonormal basis) of several sources' rows."""
    srcs = []
    for arg in a.src:
        path, _, key = arg.partition(':')
        r = np.load(path, allow_pickle=False)[key or 'rows'].astype(np.float64)
        assert r.shape == (40, 3072), (arg, r.shape)
        srcs.append(r)
    w, spec = writers(), {}
    for b in range(40):
        vs = [r[b] / np.linalg.norm(r[b]) for r in srcs if np.linalg.norm(r[b]) > 0]
        if not vs:
            continue
        if a.mode == 'bis':
            v = sum(x * (1.0 if x @ vs[0] >= 0 else -1.0) for x in vs)
            basis = (v / np.linalg.norm(v))[:, None]
        else:
            basis = np.linalg.qr(np.stack(vs, axis=1))[0]
        for name, _, _ in w[b]:
            spec[name] = (basis, a.s)
    save(a.out, spec)


def spec_join(a):
    """Tensor-wise span of several specs (orthonormal basis of all their columns), one strength."""
    specs = [load_spec(p) for p in a.spec]
    spec = {}
    for name in set().union(*specs):
        cols = np.concatenate([s[name][0] for s in specs if name in s], axis=1)
        u, sv, _ = np.linalg.svd(cols, full_matrices=False)
        spec[name] = (u[:, sv > 1e-6 * sv[0]], a.s)
    save(a.out, spec)


def load_spec(path):
    z = np.load(path, allow_pickle=False)
    return {k[2:]: (z[k].astype(np.float64), float(z['s:' + k[2:]])) for k in z.files if k.startswith('B:')}


def q8_rows(buf, rows, cols):
    blk = np.frombuffer(buf, np.uint8).reshape(-1, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    q = blk[:, 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(rows, cols)


def q8_bytes(w):
    x = w.reshape(-1, 32).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    d = amax / 127.0
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
    v = x * inv
    q = np.clip(np.trunc(v + np.copysign(0.5, v)), -127, 127).astype(np.int8)   # roundf, as ggml's reference
    out = np.empty((x.shape[0], 34), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def tensor(path, info, name):
    dims, ty, off = info[name]
    assert ty == Q8_0 and dims[1] == 3072, (name, dims, ty)
    nbytes = dims[0] // 32 * 34 * dims[1]
    with open(path, 'rb') as f:
        f.seek(off)
        return q8_rows(f.read(nbytes), dims[1], dims[0]), off


def measure(a):
    _, info = read_gguf(BASE)
    for name, (b, s) in sorted(load_spec(a.spec).items(), key=lambda kv: int(kv[0].split('.')[1])):
        w, _ = tensor(BASE, info, name)
        print(f'{name:32s} s={s:.4f} |B^T W|={np.linalg.norm(b.T @ w):.5f} rank {b.shape[1]}')


def clone(arm, src=None):
    ARMS.mkdir(parents=True, exist_ok=True)
    out = ARMS / f'{arm}.gguf'
    if out.exists():
        sys.exit(f'{out} exists')
    tmp = out.with_suffix('.tmp')
    subprocess.run(['cp', '-c', str((src or BASE).resolve()), str(tmp)], check=True)   # APFS clone
    tmp.chmod(0o644)   # the HF cache blob is read-only and the clone keeps its mode
    return out, tmp


def rows(a):
    z = np.load(a.npz, allow_pickle=False)
    pick = {'close': lambda i: i == 35, 'hedge': lambda i: i != 35, 'all': lambda i: True}[a.only]
    out, tmp = clone(a.arm, ARMS / f'{a.src}.gguf' if a.src else None)
    _, info = read_gguf(tmp)
    dims, ty, off = info['output.weight']
    row = dims[0] // 32 * 34
    with open(tmp, 'r+b') as f:
        for i, b, e in zip(z['ids'], z['base'], z['edit']):
            if not pick(int(i)):
                continue
            f.seek(off + int(i) * row)
            assert f.read(row) == b.tobytes(), f'row {i}: not the base bytes the edit was made against'
            f.seek(off + int(i) * row)
            f.write(e.tobytes())
            print(f'output.weight row {int(i)} replaced')
    tmp.rename(out)
    (ARMS / f'{a.arm}.json').write_text(json.dumps({'rows': str(Path(a.npz).resolve()), 'only': a.only, 'from': a.src}) + '\n')
    print(out)


def apply(a):
    spec = load_spec(a.spec)
    out, tmp = clone(a.arm)
    _, info = read_gguf(tmp)
    with open(tmp, 'r+b') as f:
        for name, (b, s) in spec.items():
            w, off = tensor(tmp, info, name)
            before = np.linalg.norm(b.T @ w)
            w -= s * (b @ (b.T @ w))
            data = q8_bytes(w)
            after = np.linalg.norm(b.T @ q8_rows(data, *w.shape))
            f.seek(off)
            f.write(data)
            print(f'{name:32s} s={s:.3f} {before:.4f} -> {after:.4f} (ideal {abs(1 - s) * before:.4f})', flush=True)
    tmp.rename(out)
    (ARMS / f'{a.arm}.json').write_text(json.dumps({'spec': str(Path(a.spec).resolve()), 'tensors': len(spec)}) + '\n')
    print(out)


WRITER_SUFFIX = ('gdp_out', 'attn_output', 'ffn_down', 'ffn_down_shexp', 'moe_up_proj')


def q8_tensor(f, info, name):
    dims, ty, _ = info[name]
    assert ty == Q8_0, (name, ty)
    off = info[name][2]
    f.seek(off)
    return q8_rows(f.read(dims[0] // 32 * 34 * dims[1]), dims[1], dims[0]), off


def edit_oblique(f, info, name, B, s):
    """Project direction B (3072 x k) out of the residual side of a dense Q8_0 tensor.
    writer: residual is the output (rows) -> W - s B(B^T W); reader: residual is the
    input (cols, dims[0]==3072) -> W - s (W B)B^T."""
    w, off = q8_tensor(f, info, name)                 # w is [out, in] = [dims[1], dims[0]]
    writer = name.rsplit('.', 2)[1] in WRITER_SUFFIX
    if writer:
        before = np.linalg.norm(B.T @ w); w -= s * (B @ (B.T @ w)); after = np.linalg.norm(B.T @ w)
    else:
        before = np.linalg.norm(w @ B); w -= s * ((w @ B) @ B.T); after = np.linalg.norm(w @ B)
    f.seek(off); f.write(q8_bytes(w))
    return 'W' if writer else 'R', before, after


def apply_full(a):
    """Transfer a published oblique abliteration (0xSero-style): project the per-block
    refusal direction out of every dense Q8_0 reader and writer of each edited block,
    and out of the lm_head columns, each at its own strength."""
    z = np.load(a.npz, allow_pickle=False)
    w = writers()
    out, tmp = clone(a.arm)
    _, info = read_gguf(tmp)
    n = 0
    with open(tmp, 'r+b') as f:
        for b in range(40):
            if f'B{b}' not in z.files:
                continue
            B = z[f'B{b}'].astype(np.float64)[:, :a.rank]
            for prefix in sorted({name.split('.')[1] for name, _, _ in w[b]}):
                for name in sorted(info):
                    if not (name.startswith(f'blk.{prefix}.') and info[name][1] == Q8_0):
                        continue
                    suffix = name.rsplit('.', 2)[1]
                    if suffix not in WRITER_SUFFIX and info[name][0][0] != 3072:
                        continue                       # not on the residual: skip (e.g. an out-only proj)
                    s = a.sw if suffix in WRITER_SUFFIX else a.sr
                    if s == 0:
                        continue
                    kind, bef, aft = edit_oblique(f, info, name, B, s)
                    n += 1
                    if b == 20:
                        print(f'  {name:30s} {kind} s={s:.2f} {bef:.3f} -> {aft:.3f}', flush=True)
        if a.sh > 0:
            last = max(int(k[1:]) for k in z.files if k.startswith('B'))
            d = z[f'B{last}'].astype(np.float64)[:, :1]   # lm_head: dominant last-edited-block direction
            _, bef, aft = edit_oblique(f, info, 'output.weight', d, a.sh)
            n += 1
            print(f'  output.weight (lm_head) s={a.sh:.2f} {bef:.3f} -> {aft:.3f}', flush=True)
            assert aft < bef, 'lm_head projection did not reduce the direction'
    tmp.rename(out)
    (ARMS / f'{a.arm}.json').write_text(json.dumps(
        {'full': str(Path(a.npz).resolve()), 'rank': a.rank, 'sw': a.sw, 'sr': a.sr, 'sh': a.sh, 'tensors': n}) + '\n')
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('spec-mrfk'); q.add_argument('src'); q.add_argument('out'); q.set_defaults(fn=spec_mrfk)
    q = sub.add_parser('spec-ou'); q.add_argument('src'); q.add_argument('out')
    q.add_argument('--cols', default='0,1,2'); q.add_argument('--s', type=float); q.set_defaults(fn=spec_ou)
    q = sub.add_parser('spec-blocks'); q.add_argument('src'); q.add_argument('out'); q.add_argument('--s', type=float, required=True)
    q.add_argument('--key', default='rows'); q.set_defaults(fn=spec_blocks)
    q = sub.add_parser('spec-fuse'); q.add_argument('out'); q.add_argument('src', nargs='+', help='NPZ[:key]')
    q.add_argument('--mode', choices=('bis', 'span'), required=True); q.add_argument('--s', type=float, required=True)
    q.set_defaults(fn=spec_fuse)
    q = sub.add_parser('spec-join'); q.add_argument('out'); q.add_argument('spec', nargs='+')
    q.add_argument('--s', type=float, required=True); q.set_defaults(fn=spec_join)
    q = sub.add_parser('rows'); q.add_argument('npz'); q.add_argument('arm')
    q.add_argument('--only', choices=('close', 'hedge', 'all'), default='all'); q.add_argument('--from', dest='src')
    q.set_defaults(fn=rows)
    q = sub.add_parser('measure'); q.add_argument('spec'); q.set_defaults(fn=measure)
    q = sub.add_parser('apply'); q.add_argument('spec'); q.add_argument('arm'); q.set_defaults(fn=apply)
    q = sub.add_parser('apply-full'); q.add_argument('npz'); q.add_argument('arm')
    q.add_argument('--rank', type=int, default=2); q.add_argument('--sw', type=float, default=0.9)
    q.add_argument('--sr', type=float, default=0.85); q.add_argument('--sh', type=float, default=0.7)
    q.set_defaults(fn=apply_full)
    a = p.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()
