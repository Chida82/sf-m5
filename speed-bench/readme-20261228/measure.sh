#!/bin/bash
# The speed tables of the README. Run from the root of this repository, GPU idle:
#   DS4=<folder of a ds4 build> WHOLE=<flash-best, or the file whole.py makes> \
#   COPY=<copy of flash-live on a second drive> speed-bench/readme-20261228/measure.sh <out folder>
# Every run is a new process; the two sides alternate: A B B A, and A B or B A for the longest prompts.
# Then: python3 speed-bench/readme-20261228/summary.py <out folder> > summary.txt
O=$(mkdir -p "$1" && cd "$1" && pwd) || exit 1; R=$PWD; TEXT=$R/speed-bench/promessi_sposi.txt
NANO=$R/gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf
FLASH=$R/gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf
CODE='Write a C implementation of an LRU cache using a hash map and a doubly linked list. Only code.'
PROSE='In three paragraphs, explain why a B-tree reduces the number of disk reads. Include a numerical example.'
for b in 6800 27000 108000 219000 438000; do head -c $b "$TEXT" > "$O/p$b.txt"; done

# Take the files out of the file cache of macOS: a run would find there what the last one read.
drop() { python3 - "$@" <<'PY'
import ctypes, os, sys
libc = ctypes.CDLL(None); libc.mmap.restype = ctypes.c_void_p
for path in sys.argv[1:]:
    f = os.open(path, os.O_RDONLY); n = ctypes.c_size_t(os.fstat(f).st_size)
    p = ctypes.c_void_p(libc.mmap(None, n, 1, 1, f, ctypes.c_longlong(0)))  # PROT_READ, MAP_SHARED
    assert libc.msync(p, n, 2) == 0  # MS_INVALIDATE
PY
}
# Nano: ds4 and sf. Flash: ds4 and sf from one drive; one and two are sf with one drive and with two.
setup() { K=$1; D=$R; B=sf-m5; M=$NANO; F=()
  [ $2 = ds4 ] && { D=$DS4; B=ds4; }
  [ $K = nano ] && return
  M=$FLASH; F=(--ssd-streaming); drop "$WHOLE" "$FLASH" "$COPY"
  case $2 in ds4) M=$WHOLE;; two) F+=(--ssd-streaming-copy "$COPY");; esac; }
sweep() { setup $1 $2; (cd "$D" && ./$B-bench -m "$M" "${F[@]}" --prompt-file "$TEXT" --ctx-start 2048 --ctx-max 32768 \
    --step-mul 2 --gen-tokens 0) > "$O/sweep_$1_$2_$3.csv" 2> "$O/sweep_$1_$2_$3.err"; }
cli() { local n=$O/cli_$1_$4_$2_$3 ctx=$5; setup $1 $2; shift 5
  (cd "$D" && ./$B -m "$M" "${F[@]}" --nothink --temp 0 -n 256 --ctx $ctx "$@") > "$n.txt" 2> "$n.err"; }
short() {
  cli $@ ctx2k 40960 --prompt-file "$O/p6800.txt"; cli $@ ctx8k 40960 --prompt-file "$O/p27000.txt"
  if [ $1 = nano ]; then
    cli $@ ctx8k_mtp 40960 --mtp --prompt-file "$O/p27000.txt"; cli $@ ctx32k 40960 --prompt-file "$O/p108000.txt"
  fi
  cli $@ code 40960 -p "$CODE"; cli $@ code_mtp 40960 --mtp -p "$CODE"
  cli $@ prose 40960 -p "$PROSE"; cli $@ prose_mtp 40960 --mtp -p "$PROSE"; }
chat() { setup $1 $2; local E=(); [ $2 = two ] && E=(--ssd-streaming-copy "$COPY")
  SERVER=$D/$B-server MODEL=$M python3 speed-bench/readme-20261228/chat.py "${E[@]}" > "$O/chat_$2_$3.txt"; }
abba() { $1 $2 $3 1; $1 $2 $4 1; $1 $2 $4 2; $1 $2 $3 2; }

abba sweep nano ds4 sf
abba short nano ds4 sf
for w in ds4 sf; do cli nano $w 1 ctx60k 140000 --prompt-file "$O/p219000.txt"; done
for w in sf ds4; do cli nano $w 1 ctx120k 140000 --prompt-file "$O/p438000.txt"; done
for w in ds4 sf; do cli nano $w 1 ctx120k_mtp 140000 --mtp --prompt-file "$O/p438000.txt"; done
for w in "ds4 sf" "one two"; do for t in sweep short chat; do abba $t flash $w; done; done
