#!/usr/bin/env python3
"""A whole GGUF of Flash for ds4, which does not read flash-live.

  python3 speed-bench/readme-20261228/whole.py FLASH-live.gguf OUT.gguf

OUT has the size and the layout of flash-best, 243 GB, without its download. Zeros
take the place of the weights that flash-live leaves out: they cannot matter, so the
output is the same.
"""

import fcntl
import os
import re
import struct
import sys
from multiprocessing import get_context
from operator import itemgetter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gguf-tools'))
from mistral5_single_file import CHUNK, LIVE, VISION, header, read_header, up

BLOCK = {0: (1, 4), 8: (32, 34), 39: (32, 17)}  # F32, Q8_0, MXFP4: weights and bytes


def unpack(fe, ld, group, rows, down):
    """The two whole matrices of an expert, from what m5_live_pack() in ds4.c kept of them"""
    row, blocks, live = ld // 32 * 17, fe // 32, len(rows) // (ld // 32 * 17)
    order = [g // 4 * 32 + g % 4 * 4 + j % 4 + j // 4 * 16 for g, w in enumerate(group) for j in range(8) if w >> j & 1]
    assert len(order) == live
    a, d = bytearray(fe * row), bytearray(ld * blocks * 17)
    for n, c in enumerate(order):
        a[c * row:(c + 1) * row] = rows[n * row:(n + 1) * row]
    # A dead column takes the zero after the live ones.
    place = dict(zip(order, range(live)))
    low, high = (itemgetter(*[place.get(b * 32 + h + i, live) for b in range(blocks) for i in range(16)]) for h in (0, 16))
    nibble, stride = int.from_bytes(b'\x0f\0' * live, 'little'), blocks * 4 + 2 * live
    for r in range(ld):
        at, to = r // 4 * stride, r * blocks * 17
        end, scales = to + blocks * 17, at + blocks * 4
        v = int.from_bytes(down[scales:at + stride], 'little') >> r % 4 * 4 & nibble
        v = v.to_bytes(2 * live, 'little')[::2] + b'\0'
        v = int.from_bytes(bytes(low(v)), 'little') | int.from_bytes(bytes(high(v)), 'little') << 4
        v = v.to_bytes(blocks * 16, 'little')
        d[to:end:17] = down[at + r % 4:scales:4]
        for i in range(16):
            d[to + 1 + i:end:17] = v[i::16]
    return a, d


def work(job):
    read = lambda n, at: os.pread(src, n, at)
    if len(job) == 3:
        a, b, n = job
        assert os.pwrite(out, read(n, a), b) == n
        return
    a, b, index, live, offset = job
    row = ld // 32 * 17
    down = up(offset + live * row, 16384)  # m5_live_down()
    group = struct.unpack(f'<{fe // 8}I', read(fe // 2, base + 48 + 16 * count + index * (fe // 2)))
    for at, m in zip((a, b), unpack(fe, ld, group, read(live * row, base + offset),
                                    read(ld // 4 * (fe // 8 + 2 * live), base + down))):
        assert os.pwrite(out, m, at) == len(m)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src = os.open(sys.argv[1], os.O_RDONLY)
    nkv, kv, tensors, end = read_header(os.pread(src, 64 << 20, 0))
    data = up(end, 32)
    if tensors[-1][0] != LIVE:
        sys.exit(f'{sys.argv[1]}: not flash-live')
    base, live_size = data + tensors[-1][3], tensors.pop()[1][0]
    ne, fe, ld, count = struct.unpack('<4I', os.pread(src, 16, base + 32))
    entries = [struct.unpack('<IIQ', os.pread(src, 16, base + 48 + 16 * i)) for i in range(count)]
    packed = {divmod(key, 65536): i for i, (key, _, _) in enumerate(entries)}
    blocks = 1 + max(int(m[1]) for t in tensors if (m := re.match(r'blk\.(\d+)\.', t[0])))
    bank, first = fe * ld // 32 * 17, len(header(nkv, kv, tensors))

    # The new directory, and what goes where: (from, to, bytes), or the places of the two matrices of an expert.
    copies, places, at = [], {}, first
    for i in sorted(range(len(tensors)), key=lambda i: tensors[i][3]):
        name, dims, ty, off = tensors[i]
        at, a = up(at, 32), data + off
        if m := re.fullmatch(r'(?:blk\.(\d+)|mtp)\.ffn_(?:up|down)_exps\.weight', name):
            dims = (*dims[:2], ne)
        tensors[i] = (name, dims, ty, at - first)
        if not m:
            n = BLOCK[ty][1]
            for d in dims:
                n *= d
            copies.append((a, at, n // BLOCK[ty][0]))
            at += n // BLOCK[ty][0]
            continue
        for e in range(ne):
            p = packed.get((int(m[1]) if m[1] else blocks, e))
            if p is None:
                copies.append((a, at, bank))
                a += bank
            else:
                places.setdefault(p, []).append((name.split('_')[1], at))
            at += bank
    vision = up(base + live_size, VISION)
    copies.append((vision, up(at, VISION), os.fstat(src).st_size - vision))
    jobs = [(a + o, b + o, min(CHUNK, n - o)) for a, b, n in copies for o in range(0, n, CHUNK)]
    jobs += [(dict(p)['up'], dict(p)['down'], i, *entries[i][1:]) for i, p in places.items()]

    out = os.open(sys.argv[2], os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    for fd in (src, out):
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    os.ftruncate(out, copies[-1][1] + copies[-1][2])
    head = header(nkv, kv, tensors)
    assert len(head) == first and len(places) == count and os.pwrite(out, head, 0) == first
    with get_context('fork').Pool() as pool:
        for _ in pool.imap_unordered(work, sorted(jobs, key=lambda j: j[1] if len(j) == 3 else j[0])):
            pass
    os.fsync(out)
    print(f'{sys.argv[2]}: {os.fstat(out).st_size} bytes, {count} experts made whole')
