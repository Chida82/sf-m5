#!/usr/bin/env python3
"""Flash as one GGUF without the expert weights that cannot matter.

  sf-m5 -m FLASH.gguf --write-live-experts           writes ~/.sf/m5/models/live-*.experts
  mistral5_single_file.py FLASH.gguf LIVE.experts OUT.gguf

OUT has every tensor of FLASH.gguf, byte for byte, but the experts that are in
LIVE.experts are taken out of the `*_exps.weight` banks, whose last dimension
becomes the number of experts left. LIVE.experts itself is the last tensor,
`live.experts`. The vision encoder after the tensors is copied too. Only sf-m5
reads the result, and only with --ssd-streaming; upstream ds4 refuses the shape
of the banks. OUT is read back and compared before it gets its name.
"""

import fcntl
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

MXFP4, I8 = 39, 24
LIVE = 'live.experts'
PAGE = 16384        # M5_LIVE_ALIGN
VISION = 65536      # model_take_mistral5_vision
CHUNK = 16 << 20
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def up(n, a):
    return (n + a - 1) // a * a


def read_header(b):
    """(tensor count, metadata bytes, [(name, dims, type, offset)], end of the directory)"""
    def skip(t, o):
        if t == 8:
            return o + 8 + struct.unpack_from('<Q', b, o)[0]
        if t != 9:
            return o + SIZE[t]
        at, n = struct.unpack_from('<IQ', b, o)
        if at in SIZE:
            return o + 12 + n * SIZE[at]
        o += 12
        for _ in range(n):
            o = skip(at, o)
        return o
    magic, version, nt, nkv = struct.unpack_from('<4sIQQ', b, 0)
    if magic != b'GGUF' or version != 3:
        sys.exit('not a GGUF v3 file')
    o = 24
    for _ in range(nkv):
        n = struct.unpack_from('<Q', b, o)[0]
        if b[o + 8:o + 8 + n] == b'general.alignment':
            sys.exit('only the default alignment is supported')
        o += 8 + n
        o = skip(struct.unpack_from('<I', b, o)[0], o + 4)
    kv, tensors = b[24:o], []
    for _ in range(nt):
        n = struct.unpack_from('<Q', b, o)[0]
        name = b[o + 8:o + 8 + n].decode()
        o += 8 + n
        nd = struct.unpack_from('<I', b, o)[0]
        dims = struct.unpack_from(f'<{nd}Q', b, o + 4)
        o += 4 + 8 * nd
        tensors.append((name, dims, *struct.unpack_from('<IQ', b, o)))
        o += 12
    return nkv, kv, tensors, o


def header(nkv, kv, tensors):
    out = [struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), nkv), kv]
    for name, dims, ty, off in tensors:
        n = name.encode()
        out.append(struct.pack(f'<Q{len(n)}sI{len(dims)}QIQ', len(n), n, len(dims), *dims, ty, off))
    b = b''.join(out)
    return b.ljust(up(len(b), 32), b'\0')


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    src_path, live_path, out_path = sys.argv[1:]
    src, live = os.open(src_path, os.O_RDONLY), os.open(live_path, os.O_RDONLY)
    src_size, live_size = os.fstat(src).st_size, os.fstat(live).st_size
    nkv, kv, tensors, end = read_header(os.pread(src, 64 << 20, 0))
    data = up(end, 32)
    magic, _, file_bytes, _, ne, fe, ld, count = struct.unpack('<8s3Q4I', os.pread(live, 48, 0))
    if magic != b'SFLVEV02' or file_bytes != live_size:
        sys.exit(f'{live_path}: not a live-expert file of this version')
    if any(t[0] == LIVE for t in tensors):
        sys.exit(f'{src_path} already holds its live experts')
    gone = {}
    for i in range(count):
        key = struct.unpack_from('<I', os.pread(live, 4, 48 + 16 * i))[0]
        gone.setdefault(key >> 16, set()).add(key & 0xffff)
    blocks = 1 + max(int(m[1]) for t in tensors if (m := re.match(r'blk\.(\d+)\.', t[0])))
    row = ld // 32 * 17
    bank = fe * row

    # What goes where: the new directory, and (source, from, to, bytes) for each copy.
    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    new, copies, at, src_end = list(tensors), [], 0, data
    first = len(header(nkv, kv, tensors + [(LIVE, (live_size,), I8, 0)]))
    for k, i in enumerate(order):
        name, dims, ty, off = tensors[i]
        limit = tensors[order[k + 1]][3] if k + 1 < len(order) else None
        m = re.fullmatch(r'(?:blk\.(\d+)|mtp)\.ffn_(?:up|down)_exps\.weight', name)
        if m:
            if ty != MXFP4 or dims[2] != ne or sorted(dims[:2]) != sorted((ld, fe)):
                sys.exit(f'{name}: not the experts {live_path} was made from')
            dead = gone.get(int(m[1]) if m[1] else blocks, ())
            keep = [e for e in range(ne) if e not in dead] or [0]  # an empty tensor hides the vision encoder
            at = up(first + at, PAGE) - first
            new[i] = (name, (*dims[:2], len(keep)), ty, at)
            for e in keep:
                copies.append((src, data + off + e * bank, first + at, bank))
                at += bank
            src_end = max(src_end, data + off + ne * bank)
        else:
            if limit is None:
                sys.exit(f'{name}: the last tensor is not an expert bank')
            at = up(at, 32)
            new[i] = (name, dims, ty, at)
            copies.append((src, data + off, first + at, limit - off))
            at += limit - off
    at = up(first + at, PAGE) - first
    new.append((LIVE, (live_size,), I8, at))
    copies.append((live, 0, first + at, live_size))
    total = first + at + live_size
    vision = up(src_end, VISION)
    if vision < src_size:
        copies.append((src, vision, up(total, VISION), src_size - vision))
        total = up(total, VISION) + src_size - vision
    head = header(nkv, kv, new)
    assert len(head) == first

    st = os.statvfs(os.path.dirname(os.path.abspath(out_path)))
    if os.path.exists(out_path) or st.f_bavail * st.f_frsize < total + (20 << 30):
        sys.exit(f'{out_path} exists, or its disk has not {total / 1e9:.0f} GB and 20 GiB to spare')
    tmp = out_path + '.tmp'
    out = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    for fd in (src, live, out):
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    jobs = [(fd, a + o, b + o, min(CHUNK, n - o)) for fd, a, b, n in copies for o in range(0, n, CHUNK)]

    def copy(job):
        fd, a, b, n = job
        d = os.pread(fd, n, a)
        assert len(d) == n and os.pwrite(out, d, b) == n, job

    def same(job):
        fd, a, b, n = job
        assert os.pread(fd, n, a) == os.pread(out, n, b), job

    try:
        os.ftruncate(out, total)
        assert os.pwrite(out, head, 0) == len(head)
        with ThreadPoolExecutor(8) as pool:
            for step in (copy, same):
                for _ in pool.map(step, jobs):
                    pass
                os.fsync(out)
        assert os.pread(out, len(head), 0) == head
    except BaseException:
        os.unlink(tmp)
        raise
    os.rename(tmp, out_path)
    print(f'{out_path}: {total / 1e9:.1f} GB instead of {(src_size + live_size) / 1e9:.1f}, '
          f'{sum(map(len, gone.values()))} experts without dead weights, read back and equal')


if __name__ == '__main__':
    main()
