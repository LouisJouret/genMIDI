#!/bin/bash
# Start, or continue, a training run of the song-memory model (52.1M parameters).
#
#   ./train_mem.sh                 # the base run on the full Lakh data: starts, or continues, saved_model_mem/
#   OUT=saved_model_mem_clean MAX_STEPS=10000 ./train_mem.sh --init-from saved_model_mem/best.pt \
#       --data data_ts --lr 3e-5 --warmup-steps 100      # the fine-tune on the clean songs
#   Ctrl-C                         # saves and stops after the current step (again: quit without saving)
#   touch saved_model_mem/STOP     # the same, from another terminal
#
# Llama-style, 8 layers x 640, a 2,048-token window, plus summaries of up to 64 bars before the window
# that every second layer can look up. One window at a time, 4 per step (8,192 tokens); these are
# train.py's defaults. It leaves room for other work on the Mac: a pause after every step (--throttle
# 0.25), lower CPU priority, a cap on cached GPU memory, and it saves and stops by itself if free memory
# drops below 8%, swap grows by 6 GB, or the internal disk has under 8 GB free. Any train.py option can
# be added.
cd "$(dirname "$0")" || exit 1
OUT=${OUT:-saved_model_mem}
MAX_STEPS=${MAX_STEPS:-60000}
mkdir -p "$OUT"
# GPU memory can't be swapped: without a cap, PyTorch keeps freed GPU memory cached and macOS swaps
# everything else out instead. Over 150 windows a step peaked at 6.8 GB (the attention over 2,048
# tokens, not the memory), so 0.55 (6.5 GB) ran out at random; 0.65 is ~7.7 GB.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.65}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.5}
# A run that runs out of GPU memory saves and exits with 75 (the GPU doesn't give that memory back), and
# one the memory guard stops (swap grown by 6 GB, ...) saves and exits with 76. Both are restarted here in a
# fresh process, which gives the GPU's memory back so swap can shrink, and continue where they were; after a
# guard stop it first waits a minute. A run that stops again within 5 minutes of starting has no room (say,
# Xcode is open): it waits until memory has cleared, looking every 10 minutes (RETRY_WAIT seconds), and then
# continues by itself. Ctrl-C or the STOP file also ends that wait.
RETRY_WAIT=${RETRY_WAIT:-600}
MIN_FREE_TO_RETRY=${MIN_FREE_TO_RETRY:-60}  # % of memory free: 35-51 with Xcode and Java busy, ~78 idle
MIN_DISK_TO_RETRY=${MIN_DISK_TO_RETRY:-12}  # GB free on the internal disk, where swap lives
has_room() {
    free=$(memory_pressure -Q | awk '/free percentage/ {sub("%", "", $NF); print $NF}')
    disk=$(df -k /System/Volumes/Data | awk 'END {print int($4 / 1048576)}')
    [ "${free:-0}" -ge "$MIN_FREE_TO_RETRY" ] && [ "${disk:-0}" -ge "$MIN_DISK_TO_RETRY" ]
}
for attempt in $(seq 1 500); do
    started=$(date +%s)
    MODE=""
    if [ -f "$OUT/last.pt" ]; then
        MODE="--resume"
        echo "Continuing the run in $OUT/" | tee -a "$OUT/train.log"
    fi
    # tee ignores Ctrl-C, so the run can still write its last messages while it saves.
    caffeinate -i nice -n 10 .venv/bin/python -u train.py $MODE --out "$OUT" --max-steps "$MAX_STEPS" \
        --throttle 0.25 "$@" 2>&1 \
        | (trap '' INT; tee -a "$OUT/train.log")
    status=${PIPESTATUS[0]}
    # Killed by macOS (a signal: 128 + its number) is a crash too, except Ctrl-C (130): restart like a guard stop.
    # One run was killed this way at step 2,100 and the script used to stop there, silently.
    if [ "$status" -ge 128 ] && [ "$status" != 130 ]; then
        echo "The run ended unexpectedly (exit status $status): treating it as a crash" | tee -a "$OUT/train.log"
        status=76
    fi
    if [ "$status" != 75 ] && [ "$status" != 76 ]; then
        [ "$status" = 0 ] || echo "The run ended with exit status $status: not restarting." | tee -a "$OUT/train.log"
        break
    fi
    if [ $(( $(date +%s) - started )) -lt 300 ]; then
        echo "Stopped again within 5 minutes of starting: waiting for the Mac to have room, checking every $RETRY_WAIT s" | tee -a "$OUT/train.log"
        while true; do
            waited=0
            while [ "$waited" -lt "$RETRY_WAIT" ] && [ ! -f "$OUT/STOP" ]; do
                caffeinate -i sleep 1  # stay awake, or an idle Mac would sleep through the wait
                waited=$((waited + 1))
            done
            if [ -f "$OUT/STOP" ]; then
                rm -f "$OUT/STOP"
                echo "Stopped while waiting; run the script again to continue." | tee -a "$OUT/train.log"
                exit 0
            fi
            has_room && break
            echo "$(date '+%H:%M') no room yet: ${free:-?}% of memory free, ${disk:-?} GB of disk" | tee -a "$OUT/train.log"
        done
        echo "Restarting: ${free}% of memory free, ${disk} GB of disk (attempt $attempt)" | tee -a "$OUT/train.log"
    elif [ "$status" = 76 ]; then
        echo "Stopped by the memory guard: waiting a minute, then restarting (attempt $attempt)" | tee -a "$OUT/train.log"
        sleep 60
    else
        echo "Restarting after running out of GPU memory (attempt $attempt)" | tee -a "$OUT/train.log"
    fi
done
