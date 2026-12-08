"""Tokenize the full Lakh MIDI collection for training, with the vocabulary of an existing dataset.

    python download.py --source lakh-full --out midi_files_full
    python prepare_full.py --tokenizer data_ts/tokenizer.json --val-from data_ts --out data_full

The full collection (178,561 files, named by MD5) is ten times the "clean" subset but rougher, so:
- files whose title (from md5_to_paths.json) matches a validation song of --val-from are left out,
  and the validation set is --val-from's own, so validation losses compare with earlier runs;
- files that tokenize to exactly the same tokens are kept once;
- a file must have at least 8 bars and a pitched part, and at least 60% of its notes within 1/32 of a
  beat of the sixteenth-note grid. On 2,000 files, half had 90% or more there and 11% were at the 25% that
  random timing gives: played in without a click, so their bars don't line up with the music (see
  Generating in the README). Played in against a click, a few ticks off, is fine: the tokenizer's grid
  snaps those notes back. An exact-grid test would have dropped 40% of the files.
No transposed copies: with ten times the songs a 52M model sees each song about once anyway.

The tokens go to <out>/train_tokens.bin (uint16, all songs one after the other) with
<out>/train_index.npy (start of every song, and the end), which train.py reads from disk on demand,
so the data does not have to fit in memory.
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from miditok import REMI
from tqdm import tqdm

import preparation
from preparation import MIN_TOKENS, encode, load_score

MIN_BARS = 8
MIN_NEAR_GRID = 0.6


def title_of(path):
    """A song title from a Lakh path, comparable across "Artist/Title.mid" and "Artist - Title.mid"."""
    name = re.sub(r"(\.\d+)?\.midi?$", "", os.path.basename(path), flags=re.IGNORECASE)
    if " - " in name:
        name = name.split(" - ", 1)[1]
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def tokenize(path):
    """Token ids of one file (with BOS/EOS), or a reason it was left out."""
    tok = preparation._tokenizer
    try:
        score = load_score(path)
        if score is None:
            return "unreadable"
        tracks = [t for t in score.tracks if len(t.notes)]
        if not any(not t.is_drum for t in tracks):
            return "no pitched part"
        step = max(1, score.ticks_per_quarter // 4)
        onsets = np.concatenate([t.notes.numpy()["time"] for t in tracks if not t.is_drum]).astype(np.int64)
        to_grid = np.minimum(onsets % step, step - onsets % step)  # ticks to the nearest sixteenth
        if np.mean(to_grid <= score.ticks_per_quarter / 32) < MIN_NEAR_GRID:
            return "off the beat"
        ids = encode(tok, score)
    except Exception:
        return "unreadable"
    if len(ids) < MIN_TOKENS or sum(1 for i in ids if OPENS[i]) < MIN_BARS:
        return "too short"
    return np.array([tok["BOS_None"], *ids, tok["EOS_None"]], dtype=np.uint16)


OPENS = None


def _init(tokenizer_path):
    global OPENS
    preparation._init_worker(tokenizer_path)
    OPENS = preparation.bar_opening_tokens(preparation._tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--midi-dir", default="midi_files_full")
    parser.add_argument("--tokenizer", required=True, help="the vocabulary to use, e.g. data_ts/tokenizer.json")
    parser.add_argument("--val-from", required=True, help="dataset folder whose validation songs to reuse")
    parser.add_argument("--out", default="data_full")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=None, help="for quick tests")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    shutil.copy(args.tokenizer, os.path.join(args.out, "tokenizer.json"))
    with open(os.path.join(args.val_from, "dataset.pkl"), "rb") as f:
        old = pickle.load(f)
    val_titles = {title_of(p) for p in old["val_files"]}
    with open(os.path.join(args.out, "val.pkl"), "wb") as f:
        pickle.dump({"val": old["val"], "val_files": old["val_files"]}, f)
    del old

    paths = json.load(open(os.path.join(args.midi_dir, "md5_to_paths.json")))
    files = sorted(Path(args.midi_dir).glob("*/*.mid"))
    if args.max_files:
        files = files[: args.max_files]
    keep, left_out = [], {"same title as a validation song": 0}
    for f in files:
        if any(title_of(p) in val_titles for p in paths.get(f.stem, [])):
            left_out["same title as a validation song"] += 1
        else:
            keep.append(str(f))
    print(f"{len(files)} files, {len(keep)} after leaving out validation titles")

    seen, kept_files, offsets = set(), [], [0]
    with open(os.path.join(args.out, "train_tokens.bin"), "wb") as out, \
            ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.tokenizer,)) as pool:
        for path, result in zip(keep, tqdm(pool.map(tokenize, keep, chunksize=16), total=len(keep), desc="tokenize")):
            if isinstance(result, str):
                left_out[result] = left_out.get(result, 0) + 1
                continue
            digest = hashlib.blake2b(result.tobytes(), digest_size=16).digest()
            if digest in seen:
                left_out["duplicate"] = left_out.get("duplicate", 0) + 1
                continue
            seen.add(digest)
            out.write(result.tobytes())
            offsets.append(offsets[-1] + len(result))
            kept_files.append(path)
    np.save(os.path.join(args.out, "train_index.npy"), np.array(offsets, dtype=np.int64))
    with open(os.path.join(args.out, "train_files.json"), "w") as f:
        json.dump(kept_files, f)
    print(f"Kept {len(kept_files)} songs, {offsets[-1]:,} tokens. Left out: {left_out}")


if __name__ == "__main__":
    main()
