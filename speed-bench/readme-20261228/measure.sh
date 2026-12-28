#!/bin/bash
# The speed tables of the README. Run from the root of this repository, GPU idle:
#   DS4=<folder of a ds4 build> COPY=<copy of flash-live on a second drive> speed-bench/readme-20261228/measure.sh <out folder>
# Every run is a new process; the two sides alternate: A B B A, and A B or B A for the longest prompts.
# Then: python3 speed-bench/readme-20261228/summary.py <out folder> > summary.txt
O=$(mkdir -p "$1" && cd "$1" && pwd) || exit 1; R=$PWD; TEXT=$R/speed-bench/promessi_sposi.txt
NANO=$R/gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf
FLASH=$R/gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf
CODE='Write a C implementation of an LRU cache using a hash map and a doubly linked list. Only code.'
PROSE='In three paragraphs, explain why a B-tree reduces the number of disk reads. Include a numerical example.'
for b in 6800 27000 108000 219000 438000; do head -c $b "$TEXT" > "$O/p$b.txt"; done

# ds4 and sf run Nano; one and two run Flash here, with one or two drives
setup() { D=$R; B=sf-m5; K=flash; M=$FLASH; F=(--ssd-streaming)
  case $1 in ds4) D=$DS4; B=ds4;; two) F+=(--ssd-streaming-copy "$COPY");; esac
  case $1 in ds4|sf) K=nano; M=$NANO; F=();; esac; }
sweep() { setup $1; (cd "$D" && ./$B-bench -m "$M" "${F[@]}" --prompt-file "$TEXT" --ctx-start 2048 --ctx-max 32768 \
    --step-mul 2 --gen-tokens 0) > "$O/sweep_${K}_$1_$2.csv" 2> "$O/sweep_${K}_$1_$2.err"; }
cli() { local who=$1 n=$2 key=$3 ctx=$4; shift 4; setup $who
  (cd "$D" && ./$B -m "$M" "${F[@]}" --nothink --temp 0 -n 256 --ctx $ctx "$@") \
    > "$O/cli_${K}_${key}_${who}_$n.txt" 2> "$O/cli_${K}_${key}_${who}_$n.err"; }
short() {
  cli $1 $2 ctx2k 40960 --prompt-file "$O/p6800.txt"; cli $1 $2 ctx8k 40960 --prompt-file "$O/p27000.txt"
  if [ $K = nano ]; then
    cli $1 $2 ctx8k_mtp 40960 --mtp --prompt-file "$O/p27000.txt"; cli $1 $2 ctx32k 40960 --prompt-file "$O/p108000.txt"
  fi
  cli $1 $2 code 40960 -p "$CODE"; cli $1 $2 code_mtp 40960 --mtp -p "$CODE"
  cli $1 $2 prose 40960 -p "$PROSE"; cli $1 $2 prose_mtp 40960 --mtp -p "$PROSE"; }
abba() { $1 $2 1; $1 $3 1; $1 $3 2; $1 $2 2; }

abba sweep ds4 sf
abba short ds4 sf
for w in ds4 sf; do cli $w 1 ctx60k 140000 --prompt-file "$O/p219000.txt"; done
for w in sf ds4; do cli $w 1 ctx120k 140000 --prompt-file "$O/p438000.txt"; done
for w in ds4 sf; do cli $w 1 ctx120k_mtp 140000 --mtp --prompt-file "$O/p438000.txt"; done
abba sweep one two
abba short one two
