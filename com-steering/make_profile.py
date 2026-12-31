#!/usr/bin/env python3
"""Build or show a steering profile (.sfsteer), the file --steering-profile loads.

  com-steering/make_profile.py OUT.sfsteer --name NAME --spec SPEC.npz [--description TEXT]
  com-steering/make_profile.py --show FILE.sfsteer

SPEC is a rank-1 spec of patch_gguf.py: the same edit that `apply` bakes into the
weights, W' = W - s B B^T W, done at runtime on what those matrices write. Every
matrix of a block must share one direction, and all of them one strength.

Layout: b"SFSTEER1", the JSON header length (uint32 little-endian), the JSON
header, then one float32 row per GGUF block, zero where nothing is steered. The
engine reads "site", "layers", "width" and the slot's "scale" and "phase"; the
other keys are provenance. Stdlib only.
"""
import argparse
import array
import hashlib
import json
import math
import os
import struct
import sys
import zipfile

MAGIC = b"SFSTEER1"
SITE = "m5_residual_write"
LAYERS, WIDTH = 44, 3072  # Mistral 5 Nano
# every matrix that writes to the wide residual (metal graph and CPU reference project them all)
MIXERS = {"gdp_out", "attn_output"}
FFN = [{"ffn_down"}, {"ffn_down_shexp", "moe_up_proj"}]


def read_npz(path):
    """{name: float32 values} for the small float32 arrays of a spec."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            raw = z.read(n)
            hlen = struct.unpack_from("<H", raw, 8)[0]
            if raw[:7] != b"\x93NUMPY\x01" or b"'<f4'" not in raw[10:10 + hlen]:
                sys.exit(f"{path}: {n} is not a float32 array")
            a = array.array("f")
            a.frombytes(raw[10 + hlen:])
            out[n.removesuffix(".npy")] = a
    return out


def build(args):
    npz = read_npz(args.spec)
    scales, rows, kinds = set(), {}, {}
    for key, b in npz.items():
        if not key.startswith("B:"):
            continue
        _, block, kind, _ = key[2:].split(".")
        block = int(block)
        if len(b) != WIDTH or not block < LAYERS:
            sys.exit(f"{key}: need one direction of {WIDTH} values in a block under {LAYERS}")
        if abs(math.sqrt(sum(v * v for v in b)) - 1.0) > 1e-4:
            sys.exit(f"{key}: not a unit direction")
        if block in rows and max(abs(x - y) for x, y in zip(rows[block], b)) > 1e-6:
            sys.exit(f"{key}: another matrix of block {block} has a different direction")
        rows[block] = b
        kinds.setdefault(block, set()).add(kind)
        scales.add(npz["s:" + key[2:]][0])
    if len(scales) != 1:
        sys.exit(f"need one strength for all matrices, found {sorted(scales)}")
    for block, k in kinds.items():
        rest = k - MIXERS
        if len(k & MIXERS) > 1 or (rest and rest not in FFN):
            sys.exit(f"block {block}: edits only {sorted(k)}, the engine steers every write of a block")
    data = b"".join((rows.get(i) or array.array("f", bytes(WIDTH * 4))).tobytes() for i in range(LAYERS))
    header = {"name": args.name, "site": SITE, "layers": LAYERS, "width": WIDTH,
              "slots": [{"vector": os.path.basename(args.spec), "sha256": hashlib.sha256(data).hexdigest(),
                         "scale": round(scales.pop(), 6), "phase": "both"}]}
    if args.description:
        header["description"] = args.description
    js = json.dumps(header, indent=1).encode()
    with open(args.out, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(js)) + js + data)
    print(f"{args.out}: {os.path.getsize(args.out)} bytes, blocks {min(rows)}..{max(rows)} ({len(rows)})")


def show(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != MAGIC:
        sys.exit(f"{path}: not a steering profile")
    n = struct.unpack_from("<I", raw, 8)[0]
    header, data = json.loads(raw[12:12 + n]), raw[12 + n:]
    if len(data) != header["layers"] * header["width"] * 4 * len(header["slots"]):
        sys.exit(f"{path}: size does not match the header")
    if len(header["slots"]) == 1 and hashlib.sha256(data).hexdigest() != header["slots"][0]["sha256"]:
        sys.exit(f"{path}: sha256 mismatch")
    print(json.dumps(header, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?")
    ap.add_argument("--name")
    ap.add_argument("--spec")
    ap.add_argument("--description")
    ap.add_argument("--show", metavar="FILE")
    args = ap.parse_args()
    if args.show:
        show(args.show)
    elif args.out and args.name and args.spec:
        build(args)
    else:
        ap.error("give OUT --name NAME --spec SPEC.npz, or --show FILE")


if __name__ == "__main__":
    main()
