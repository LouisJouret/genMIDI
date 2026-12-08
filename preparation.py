"""Turn MIDI files into token sequences for training.

Every file becomes one sequence of REMI events:

    BOS  Bar TimeSig_4/4 Position_0 Tempo_120 Program_33 Pitch_40 Velocity_71 Duration_1.0.8 ...  EOS

so where a note starts, how long it lasts, how loud it is and which instrument plays it are all
part of what the model learns. Each file stays its own sequence (training windows never span two
songs), and the train/val split is done per song: Lakh often has several versions of a song
(Title.mid, Title.1.mid ...), and they all land on the same side.

- Every instrument and the drums are kept, all interleaved in time, and each note is preceded by
  its instrument (Program_33 Pitch_40 ... is a bass note).
- Instrument families: every instrument plays with one sound per General MIDI family (three for
  guitars), so the model learns "a guitar part" instead of spreading guitars over 8 program numbers.
- Melody: the part that carries the tune gets its own instrument (a flute), so it no longer merges
  with the accompaniment.
- Time signatures: bars follow the song's signature (3/4, 6/8 ...) instead of always 4 beats.
- BPE (--bpe-vocab, as for text) merges frequent token combinations into single tokens, so a bar
  takes ~2x fewer tokens and the model's context covers more music.

    python preparation.py                                  # midi_files/ -> data_ts/ with a new tokenizer
    python preparation.py --tokenizer saved_model_mem_clean/tokenizer.json   # with the released model's vocabulary
"""
import argparse
import glob
import os
import pickle
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from miditok import REMI, TokenizerConfig
from miditok.tokenizer_training_iterator import TokTrainingIterator
from symusic import Note, Score
from tqdm import tqdm

MIN_TOKENS = 64

# The sound every General MIDI family is played with, the family's most common
# program in Lakh. Guitars are 35% of all notes, so acoustic, clean and distorted guitar
# stay apart. Sound effects (120-127: gunshots, seashore, ...) are dropped.
FAMILY_PROGRAMS = (
    [0] * 8  # piano
    + [11] * 8  # chromatic percussion: vibraphone
    + [18] * 8  # organ: rock organ
    + [25] * 2 + [27] * 3 + [30] * 3  # guitar: acoustic, clean electric, distorted
    + [33] * 8  # bass: finger bass
    # solo strings: violin and viola. Cello, tremolo and pizzicato join the string section,
    # double bass the bass, harp the acoustic guitar and timpani the taiko.
    + [40] * 2 + [48, 33, 48, 48, 25, 116]
    + [48] * 8  # string ensembles and choirs
    + [61] * 8  # brass: brass section
    + [65] * 8  # reed: alto sax
    + [73] * 8  # pipe: flute
    + [81] * 8  # synth lead: sawtooth
    + [90] * 8  # synth pad: polysynth
    + [99] * 8  # synth effects: atmosphere
    + [105] * 8  # ethnic: banjo
    + [116] * 8  # percussive: taiko
)

# The part that carries the tune always plays as a flute, the pipe family's sound
# (other pipes play as a sax instead). Most Lakh files have it as its own track, but it
# often shares a sound with other parts (vocals become "string ensemble", a piano melody
# merges with the piano chords), so the model never learned that a song has a melody.
MELODY_PROGRAM, OTHER_PIPES = 73, 65
MELODY_NAME = re.compile(r"melod|vocal|voice|vox|sing|lead", re.IGNORECASE)
NOT_MELODY_NAME = re.compile(r"back|bass|harm|choir|pad", re.IGNORECASE)


def one_note_share(track):
    """Share of the moments a track starts notes where it starts only one."""
    return (np.unique(track.notes.numpy()["time"], return_counts=True)[1] == 1).mean()


def find_melody(tracks):
    """Index of the track that carries the tune, or None.

    That is a track named like a melody or vocal line, else the busiest part above middle C
    that plays one note at a time. Either way not a bass, and mostly one note at a time.
    """
    total = sum(len(t.notes) for t in tracks if not t.is_drum)
    named, unnamed = [], []
    for i, t in enumerate(tracks):
        if t.is_drum or 32 <= t.program < 40 or len(t.notes) < 0.02 * total:
            continue
        if MELODY_NAME.search(t.name) and not NOT_MELODY_NAME.search(t.name) and one_note_share(t) >= 0.7:
            named.append(i)
        elif len(t.notes) >= 0.05 * total and np.median(t.notes.numpy()["pitch"]) >= 60 and one_note_share(t) >= 0.8:
            unnamed.append(i)
    candidates = named or unnamed
    return max(candidates, key=lambda i: len(tracks[i].notes)) if candidates else None


# The bars the tokenizer knows. In x/8 the beat is an eighth note, so
# positions and durations count eighths there. Signatures with the same bar length as one
# of these are rewritten to it first (see normalise_time_signatures).
TIME_SIGNATURE_RANGE = {8: [3, 5, 6, 7, 9, 12], 4: [1, 2, 3, 4, 5, 6, 7]}


def normalise_time_signatures(score):
    """Rewrite time signatures to one the tokenizer knows with the same bar length.

    2/2 and 8/8 become 4/4, 4/8 becomes 2/4: same bars, but counted in quarter notes, so they
    keep the 32nd-note grid (as 2/2 they would get a 16th-note one). 8/4 becomes 4/4, two
    bars for one. Compound meters (6/8, 12/8 ...) keep their eighth-note beat. Anything else
    is left as it is; the tokenizer drops signatures outside its range.
    """
    for ts in score.time_signatures:
        num, den = ts.numerator, ts.denominator
        if den == 8 and num in TIME_SIGNATURE_RANGE[8]:
            continue
        quarters = num * 4 / den
        if quarters == 8:
            quarters = 4
        if quarters == int(quarters) and int(quarters) in TIME_SIGNATURE_RANGE[4]:
            ts.numerator, ts.denominator = int(quarters), 4
    return score


def build_tokenizer():
    config = TokenizerConfig(
        pitch_range=(21, 109),  # the 88 piano keys
        beat_res={(0, 4): 8, (4, 12): 4},  # 32nd-note grid; durations up to 3 bars
        num_velocities=16,
        use_tempos=True,
        # Every bar starts with its time signature, which BPE merges with the Bar token.
        use_time_signatures=True,
        time_signature_range=TIME_SIGNATURE_RANGE,
        use_programs=True,
        one_token_stream_for_programs=True,  # all instruments interleaved in time
        special_tokens=["PAD", "BOS", "EOS"],
        programs=[-1, *sorted(set(FAMILY_PROGRAMS))],  # only these Program tokens exist (-1 is drums)
        program_families=True,
        melody=True,
    )
    return REMI(config)


def apply_sustain_pedal(track):
    """Hold notes until the sustain pedal is released, like a real piano does.

    Played-in parts rely on the pedal, so their raw notes are short finger-down fragments.
    We don't model pedal events, so we bake their effect into the note durations instead.
    """
    notes = track.notes.numpy()
    if len(track.pedals) == 0 or len(notes["time"]) == 0:
        return track.notes

    pedals = track.pedals.numpy()
    by_time = np.argsort(pedals["time"], kind="stable")
    pedal_start = pedals["time"][by_time]
    pedal_end = pedal_start + pedals["duration"][by_time]
    start = notes["time"]
    end = start + notes["duration"]

    # A note released while the pedal is down keeps sounding until the pedal comes up.
    last_pedal = np.searchsorted(pedal_start, end, side="right") - 1
    held = (last_pedal >= 0) & (end < pedal_end[np.maximum(last_pedal, 0)])
    end = np.where(held, pedal_end[np.maximum(last_pedal, 0)], end)

    # ...unless the same key is struck again, which cuts the previous note off.
    order = np.lexsort((start, notes["pitch"]))
    pitch_sorted, start_sorted, end_sorted = notes["pitch"][order], start[order], end[order]
    restruck = pitch_sorted[1:] == pitch_sorted[:-1]
    end_sorted[:-1] = np.where(restruck, np.minimum(end_sorted[:-1], start_sorted[1:]), end_sorted[:-1])
    end[order] = end_sorted

    return Note.from_numpy(
        time=start, duration=np.maximum(end - start, 1), pitch=notes["pitch"], velocity=notes["velocity"]
    )


def load_score(path):
    """Load a MIDI file the way the tokenizer expects it: every instrument and the drums, each
    instrument mapped to its family's sound, the melody as a flute, time signatures normalised."""
    score = Score(path)
    score.tracks = [t for t in score.tracks if len(t.notes) > 0 and (t.is_drum or t.program < len(FAMILY_PROGRAMS))]
    if not score.tracks:
        return None
    melody_index = find_melody(score.tracks)
    for i, track in enumerate(score.tracks):
        track.notes = apply_sustain_pedal(track)
        if not track.is_drum:
            track.program = FAMILY_PROGRAMS[track.program]
            if track.program == MELODY_PROGRAM:
                track.program = OTHER_PIPES
            if i == melody_index:
                track.program = MELODY_PROGRAM
    return normalise_time_signatures(score)


def song_key(path):
    """Versions of one song share it: Lakh stores them as Title.mid, Title.1.mid, ... per artist."""
    title = re.sub(r"(\.\d+)?\.midi?$", "", os.path.basename(path), flags=re.IGNORECASE)
    return os.path.dirname(path), title.lower()


def bar_opening_tokens(tokenizer):
    """Boolean table over token ids: True for the tokens that start a new bar.

    With BPE a bar marker is always the first event of its token (merges never cross a bar line),
    so a song splits into bars exactly at these tokens.
    """
    from miditok import TokSequence

    opens = np.zeros(len(tokenizer), dtype=bool)
    for token_id in range(len(tokenizer)):
        if tokenizer.is_trained:
            sequence = TokSequence(ids=[token_id], are_ids_encoded=True)
            tokenizer.decode_token_ids(sequence)
            events = sequence.tokens
        else:
            events = [tokenizer[token_id]]
        opens[token_id] = bool(events) and events[0] == "Bar_None"
    return opens


def encode(tokenizer, score):
    """Token ids of a score, as one sequence."""
    return tokenizer.encode(score).ids


class TrainingScores(TokTrainingIterator):
    """Feeds BPE training the same scores we tokenize, not raw files."""

    def load_file(self, path):
        try:
            score = load_score(path)
        except Exception:
            return []
        if score is None:
            return []
        sequence = self.tokenizer.encode(score, encode_ids=False)
        bars = [bar for bar in sequence.split_per_bars() if len(bar) > 0]
        return self.tokenizer._ids_to_bytes([bar.ids for bar in bars], as_one_str=True)


_tokenizer = None


def _init_worker(tokenizer_path):
    global _tokenizer
    _tokenizer = REMI(params=tokenizer_path)


def tokenize_file(path):
    """Token ids of one file with BOS and EOS, or None."""
    try:
        score = load_score(path)
        ids = encode(_tokenizer, score) if score is not None else []
    except Exception as e:  # corrupt / unreadable files are common in MIDI collections
        print(f"Skipping {path}: {e}")
        return None
    if len(ids) < MIN_TOKENS:
        return None
    return np.array([_tokenizer["BOS_None"], *ids, _tokenizer["EOS_None"]], dtype=np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--midi-dir", default="midi_files")
    parser.add_argument("--out", default="data_ts")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--tokenizer", help="reuse this tokenizer and its vocabulary, e.g. to fine-tune a model trained with it")
    parser.add_argument("--bpe-vocab", type=int, default=2000, help="size of the BPE vocabulary to learn")
    parser.add_argument("--bpe-files", type=int, default=5000, help="training files used to learn BPE")
    parser.add_argument("--max-files", type=int, default=None, help="for quick experiments")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = sorted(
        glob.glob(os.path.join(args.midi_dir, "**", "*.mid"), recursive=True)
        + glob.glob(os.path.join(args.midi_dir, "**", "*.midi"), recursive=True)
    )
    random.Random(args.seed).shuffle(files)
    if args.max_files:
        files = files[: args.max_files]
    if len(files) < 2:
        raise SystemExit(f"Not enough MIDI files in {args.midi_dir}/ - run download.py first.")
    songs = sorted({song_key(f) for f in files})
    random.Random(args.seed).shuffle(songs)
    val_songs = set(songs[: max(1, int(len(songs) * args.val_fraction))])
    splits = {
        "val": [f for f in files if song_key(f) in val_songs],
        "train": [f for f in files if song_key(f) not in val_songs],
    }

    os.makedirs(args.out, exist_ok=True)
    tokenizer_path = os.path.join(args.out, "tokenizer.json")
    if args.tokenizer:
        tokenizer = REMI(params=args.tokenizer)
    else:
        tokenizer = build_tokenizer()
        bpe_files = [Path(f) for f in splits["train"][: args.bpe_files]]
        print(f"Learning a {args.bpe_vocab}-token BPE vocabulary from {len(bpe_files)} training files...")
        tokenizer.train(vocab_size=args.bpe_vocab, model="BPE", iterator=TrainingScores(tokenizer, bpe_files))
    tokenizer.save(tokenizer_path)

    dataset = {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(tokenizer_path,)) as pool:
        for split, paths in splits.items():
            results = pool.map(tokenize_file, paths, chunksize=4)
            pieces = [(f, seq) for f, seq in zip(paths, tqdm(results, total=len(paths), desc=split)) if seq is not None]
            dataset[split] = [seq for _, seq in pieces]
            dataset[f"{split}_files"] = [f for f, _ in pieces]
    if not dataset["train"] or not dataset["val"]:
        raise SystemExit("Not enough usable MIDI files to make a train/val split.")
    with open(os.path.join(args.out, "dataset.pkl"), "wb") as f:
        pickle.dump(dataset, f)

    num_tokens = sum(len(seq) for split in splits for seq in dataset[split])
    print(
        f"Kept {len(dataset['train']) + len(dataset['val'])}/{len(files)} files ({len(dataset['train'])} train, "
        f"{len(dataset['val'])} val), {num_tokens:,} tokens, vocabulary of {len(tokenizer)} tokens."
    )


if __name__ == "__main__":
    main()
