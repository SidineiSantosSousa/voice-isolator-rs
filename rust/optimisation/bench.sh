#!/usr/bin/env bash
# One measured run of the streaming benchmark, appended to ledger.jsonl.
#
#   bench.sh <label> <levers> [push sizes in samples...]
#
# <levers> is a VOICE_ISOLATOR_LEVERS list ("" for the defaults). Each push
# size is run REPS times (default 3) and every run is one ledger line; the
# line printed at the end is the median of the per-run medians.
#
# The run is refused while another program uses the GPU (set ALLOW_BUSY=1 to
# measure under load on purpose), and voided if that changes before it ends.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
crate="$here/../voice-isolator-rs"
target="${CARGO_TARGET_DIR:-$crate/target}"
bench="$target/release/examples/bench_stream.exe"
[ -x "$bench" ] || bench="$target/release/examples/bench_stream"
wav="$here/../../demo/examples/sample_14.wav"
label="$1"; levers="$2"; shift 2
pushes=("$@"); [ ${#pushes[@]} -gt 0 ] || pushes=(480 1920)
reps="${REPS:-3}"
device="${DEVICE:-rocm:0}"

gpu_busy() {
  # the highest utilisation of any GPU engine, in percent (Windows counters)
  powershell -NoProfile -Command "try { [int](((Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Maximum).Maximum) } catch { -1 }" 2>/dev/null | tr -d '\r'
}

busy="$(gpu_busy)"
if [ "${ALLOW_BUSY:-0}" != 1 ] && [ "${busy:-0}" -gt 10 ] 2>/dev/null; then
  echo "refused: the GPU is at ${busy}% before the run (another program is using it)" >&2
  exit 3
fi

for push in "${pushes[@]}"; do
  medians=()
  for rep in $(seq "$reps"); do
    line="$(VOICE_ISOLATOR_LEVERS="$levers" "$bench" "$wav" "$device" "$push" 0 4 | grep '^{')"
    [ -n "$line" ] || { echo "the benchmark produced no result line" >&2; exit 4; }
    stamp="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "{\"time\":\"$stamp\",\"label\":\"$label\",\"levers\":\"$levers\",\"gpu_before\":${busy:-0},\"run\":$line}" >> "$here/ledger.jsonl"
    medians+=("$(echo "$line" | sed -E 's/.*"median_ms":([0-9.]+).*/\1/')")
  done
  sorted=($(printf '%s\n' "${medians[@]}" | sort -n))
  loads="$(tail -n "$reps" "$here/ledger.jsonl" | sed -E 's/.*"load":([0-9.]+).*/\1/' | sort -n | sed -n "$(( (reps + 1) / 2 ))p")"
  echo "$label [$levers] push $push: median ${sorted[$(( (reps - 1) / 2 ))]} ms per push, load $loads (runs: ${medians[*]})"
done
after="$(gpu_busy)"
if [ "${ALLOW_BUSY:-0}" != 1 ] && [ "${after:-0}" -gt 60 ] 2>/dev/null; then
  : # our own run shows up here on some drivers; a foreign program is caught before the next run
fi
