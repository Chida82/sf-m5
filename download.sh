#!/bin/sh
set -eu

NANO_REPO=antirez/mistral-5-nano-gguf
FLASH_REPO=antirez/mistral-5-flash-gguf
LIVE_REPO=chida82/mistral-5-flash-live-gguf
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT_DIR=${DS4_GGUF_DIR:-"$ROOT/gguf"}
case "$OUT_DIR" in /*) ;; *) OUT_DIR="$ROOT/$OUT_DIR" ;; esac
TOKEN=${HF_TOKEN:-}

usage() {
    cat <<'EOF'
Mistral 5 GGUF downloader (Nano and Flash)

Usage: ./download.sh <component> [--token TOKEN]

Nano (95B, 7B active):
  nano-best        54.49 GiB, the default model. Both expert matrices in
                   Mistral's MXFP4. Start here with 128 GB of RAM. Links
                   ./mistral5.gguf to it.
  nano-balanced    45.66 GiB. MXFP4 up, Q2_K down: almost 9 GiB less with
                   little loss in quality. For a 64 GB Mac.
  nano-compact     36.82 GiB. Q2_K on both matrices; a bigger loss on code.
  nano-tq2         33.76 GiB. Trellis two-bit experts: the smallest size, with
                   lower perplexity than nano-smallest.
  nano-smallest    33.76 GiB. IQ2_XXS up, Q2_K down; slightly worse than
                   compact.

Flash (422B, 24B active; needs --ssd-streaming below ~256 GB of RAM):
  flash-live       197.43 GiB. flash-best without the expert weights that
                   cannot matter: same output, smaller and about 18% faster.
                   Start here. Only sf-m5 reads it, with --ssd-streaming.
  flash-best       226.32 GiB. Both expert matrices in MXFP4: antirez's
                   original, needed to compare with upstream ds4.
  flash-balanced   147.41 GiB. Calibrated Q2_K: 79 GiB less than best,
                   at some cost to quality, especially on code.
  flash-tq2        133.75 GiB. Trellis two-bit experts: the size of
                   flash-smallest, with lower perplexity.
  flash-smallest   133.75 GiB. IQ2_XXS up, Q2_K down: 14 GiB less than
                   balanced with a small further loss in quality.

Nano with refusal steering (local, not on the Hub):
  nano-steered     54.49 GiB. nano-best with the xylolabs-s130 direction baked
                   into the weights. Links ~/.sf/m5/models/<file>, built as in
                   com-steering/README.md.

Every file has the built-in MTP layer (--mtp) and the BF16 vision encoder.
Only nano-best moves ./mistral5.gguf; run the others with -m gguf/<file>.
Downloads resume through the Hugging Face CLI. DS4_GGUF_DIR defaults to
./gguf.
EOF
}

[ $# -gt 0 ] || { usage; exit 1; }
LINK=0
case "$1" in
    nano-best)      REPO=$NANO_REPO; FILE=NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf; LINK=1
                    EXPECTED_BYTES=58510837120; EXPECTED_SHA=e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b ;;
    nano-balanced)  REPO=$NANO_REPO; FILE=NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf
                    EXPECTED_BYTES=49023321472; EXPECTED_SHA=e935991be58f1984d767266063a83bf953249ddfc07d1a5d473ca23afb7dd42a ;;
    nano-compact)   REPO=$NANO_REPO; FILE=NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf
                    EXPECTED_BYTES=39535805824; EXPECTED_SHA=24db6b0a66070b27be69cdd73a6a8604e86de53a7bc2af3f26129d45223ba2b2 ;;
    nano-tq2)       REPO=$NANO_REPO; FILE=NemoChonk-Nano-95B-A7B-Preview-Q8_0-TQ2-TQ2_5-block.gguf
                    EXPECTED_BYTES=36251665792; EXPECTED_SHA=f7a93bd187730be9dc06eb809030b7d6fa70901f02431083f95b95ebf1770101 ;;
    nano-smallest)  REPO=$NANO_REPO; FILE=NemoChonk-Nano-95B-A7B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf
                    EXPECTED_BYTES=36251665792; EXPECTED_SHA=9c5a7cecf1d1e9fa289a086d7d9408991cb4bfe457b981a2d6983582dfe2d6cb ;;
    flash-live)     REPO=$LIVE_REPO; FILE=NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf
                    EXPECTED_BYTES=211983762816; EXPECTED_SHA=37cafdd696bfd5af7a528f1656a64a92f03e176310838b11e3590521009beb70 ;;
    flash-best)     REPO=$FLASH_REPO; FILE=NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf
                    EXPECTED_BYTES=243008308608; EXPECTED_SHA=2014790432c82d61df1ee5089be0dfc91ac8685097d6c4e8cdfa54726241b519 ;;
    flash-balanced) REPO=$FLASH_REPO; FILE=NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf
                    EXPECTED_BYTES=158274979200; EXPECTED_SHA=83381daff64de58265787abe2f41cb5ce6aac0e5bd5daba342931fcb008ea470 ;;
    flash-tq2)      REPO=$FLASH_REPO; FILE=NemoChonk-Flash-422B-A24B-Preview-Q8_0-TQ2-TQ2_5-layer.gguf
                    EXPECTED_BYTES=143609595264; EXPECTED_SHA=95aef41ac83616e5e6bc51611539b3a4a114448b9f9ac4dbfef3e16db35a45c2 ;;
    flash-smallest) REPO=$FLASH_REPO; FILE=NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf
                    EXPECTED_BYTES=143609595264; EXPECTED_SHA=82751e3a9b1fb5b5f7520e633ebb6ec414adb2e40539d7017aecdfc0e2b7e5f6 ;;
    nano-steered)   REPO=; FILE=NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-xylolabs-s130.gguf
                    EXPECTED_BYTES=58510837120; EXPECTED_SHA=3b3d8c48dda9e063bdc8108e11863afccfe9fcfbe314b672e13ddb48756d35ed ;;
    -h|--help|help) usage; exit 0 ;;
    *) echo "Unknown component: $1" >&2; usage >&2; exit 1 ;;
esac
shift
while [ $# -gt 0 ]; do
    case "$1" in
        --token) shift; [ $# -gt 0 ] || { echo "Missing value after --token" >&2; exit 1; }; TOKEN=$1 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
    shift
done

find_hf() {
    command -v hf 2>/dev/null && return
    for dir in "$HOME"/Library/Python/*/bin "$HOME"/.local/bin; do
        [ -x "$dir/hf" ] && { printf '%s\n' "$dir/hf"; return; }
    done
    return 1
}

verify() {
    [ "$(wc -c < "$1")" -eq "$EXPECTED_BYTES" ] || {
        echo "Incorrect file size: $1. Move it aside and retry." >&2; exit 1;
    }
    echo "Verifying SHA-256: $1"
    ACTUAL=$(shasum -a 256 < "$1")
    ACTUAL=${ACTUAL%% *}
    [ "$ACTUAL" = "$EXPECTED_SHA" ] || {
        echo "Checksum mismatch: $1. The file was not accepted." >&2; exit 1;
    }
}

mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/$FILE"
if [ -L "$OUT" ] && [ -s "$OUT" ]; then
    verify "$OUT"
    echo "Already downloaded: $OUT -> $(readlink "$OUT")"
elif [ -z "$REPO" ]; then
    BUILT="$HOME/.sf/m5/models/$FILE"
    [ -s "$BUILT" ] || { echo "Missing $BUILT: build it as in com-steering/README.md" >&2; exit 1; }
    verify "$BUILT"
    ln -sfn "$BUILT" "$OUT"
    echo "Linked $OUT -> $BUILT"
else
    HF=$(find_hf || true)
    [ -n "$HF" ] || {
        echo "Install the Hugging Face CLI: python3 -m pip install -U huggingface_hub hf_xet" >&2
        exit 1
    }
    echo "Downloading $FILE from https://huggingface.co/$REPO"
    echo "Run this command again to resume an interrupted download."
    # The CLI owns the shared Hub cache: it deduplicates, resumes and verifies
    # there. Without --local-dir it prints the cached path instead of copying
    # the file, so this repository only ever gains symlinks (SPEC.md §C).
    # The token goes through the environment, never argv (visible in ps); with
    # none, hf reads its own login (~/.cache/huggingface/token).
    if [ -n "$TOKEN" ]; then
        CACHED=$(HF_TOKEN=$TOKEN "$HF" download "$REPO" "$FILE" --repo-type model)
    else
        CACHED=$("$HF" download "$REPO" "$FILE" --repo-type model)
    fi
    # hf prints the cached path last: bare before 2.4, "path=<file>" under an AI
    # agent, "  path: <file>" in a terminal from 2.5 on.
    CACHED=$(printf '%s\n' "$CACHED" | tail -n 1 | sed 's/^[[:space:]]*path[=:][[:space:]]*//')
    [ -n "$CACHED" ] && [ -s "$CACHED" ] || {
        echo "Download finished but the Hugging Face CLI reported no cached file" >&2
        exit 1
    }
    ln -sfn "$CACHED" "$OUT"
    verify "$OUT"
    echo "Linked $OUT -> $CACHED"
fi

if [ "$LINK" -eq 1 ]; then
    ln -sfn "$OUT" "$ROOT/mistral5.gguf"
    echo "Linked ./mistral5.gguf -> $OUT"
    echo "Run ./sf-m5; add --mtp for speculative decoding."
else
    case "$FILE" in
        *-live.gguf) echo "Run ./sf-m5 -m $OUT --ssd-streaming; ./mistral5.gguf is left as it was." ;;
        *Flash*) echo "Run ./sf-m5 -m $OUT --ssd-streaming (below ~256 GB of RAM); ./mistral5.gguf is left as it was." ;;
        *) echo "Run ./sf-m5 -m $OUT; ./mistral5.gguf is left as it was." ;;
    esac
fi
