"""Generate a new piece with the trained model and save it as a MIDI file.

    python generate_music.py                              # from scratch, into output.mid
    python generate_music.py --max-tokens 4096 --out piece.mid
    python generate_music.py --prompt some_piece.mid      # continue the opening of a piece
"""
import argparse
import os

import torch
from miditok import REMI, TokSequence

from model import get_device, load_model
from preparation import MELODY_PROGRAM, bar_opening_tokens, encode, load_score


class SamplingGuard:
    """Keeps sampling out of the bad habits the model has picked up.

    Loops: every repeated bar makes the next repeat more likely, so a piece can lock into a
    loop for minutes. Real songs repeat a bar (or a 2- or 4-bar phrase) a few times at most,
    so once the last `max_repeats` bars were all near-copies of an earlier bar, logits are
    scaled by `heat` (a higher temperature) until a bar comes out different. Drums are
    ignored here: a steady drum pattern is not a loop problem.

    Silence: many songs open with a few empty bars, and every empty bar makes the next one
    more likely, until the piece is silent for good. Drums alone do the same (once the
    model's memory is full of drum-only bars, it writes nothing else). After `max_empty_bars`
    bars in a row without a pitched note, the next note must be a pitched one: no drums and no
    new bar until it plays. Banning only the bar's end let the model fill the bar with drums and
    squeeze the note in at the very end, off the beat, and the rest of the piece kept that timing.

    Endless bars: a bar can also go on forever, with the model jumping back in time instead
    of starting the next bar and piling up hundreds of notes. Time only moves forward inside
    a bar (a Position at or before the current one is banned), and a bar with
    `max_bar_notes` notes must end (99% of real bars have at most 128).

    Loose timing: 11% of the training songs were played in without a click, so their notes fall
    between the beats. Once a few notes land off the beat, the model takes the piece for one of
    those and the timing gets looser and looser. With `grid` (16 = sixteenth notes, where 89%
    of real notes start) notes can only start on that grid.

    Time signatures: positions count beats of the signature's lower number, so a 6/8 bar has 48 positions of a 64th note each. Notes can't
    start past the end of the current bar, the grid follows the beat, and a piece keeps the
    time signature it starts with (`time_signature`, e.g. "3/4", picks it), since a slip from
    4/4 into 3/4 halfway through would throw off everything after it.

    Instruments: `instruments` (Program numbers, -1 = drums) lets notes go to those only.
    """

    def __init__(self, tokenizer, device, heat=1.25, max_repeats=4, max_empty_bars=2, max_bar_notes=128,
                 grid=0, similarity=0.8, time_signature=None, instruments=None):
        self.heat, self.max_repeats, self.max_empty_bars, self.similarity = heat, max_repeats, max_empty_bars, similarity
        self.max_bar_notes, self.grid = max_bar_notes, grid
        self.instruments = frozenset(instruments) if instruments else None
        self.positions_per_beat = max(tokenizer.config.beat_res.values())
        self.device = device

        # The REMI events behind every token id (several per id once BPE is trained).
        self.base_tokens = []
        for token_id in range(len(tokenizer)):
            if tokenizer.is_trained:
                sequence = TokSequence(ids=[token_id], are_ids_encoded=True)
                tokenizer.decode_token_ids(sequence)
                self.base_tokens.append(sequence.tokens)
            else:
                self.base_tokens.append([tokenizer[token_id]])
        self.starts_bar = torch.tensor([t[:1] == ["Bar_None"] for t in self.base_tokens], device=device)
        # The first Position each token moves to (-1: none, or the token starts a new bar).
        first_position = [next((int(e.split("_")[1]) for e in t if e.startswith("Position_")), -1) for t in self.base_tokens]
        self.first_position = torch.tensor(first_position, device=device)
        self.first_position[self.starts_bar] = -1
        # The last Position a token moves to: it must still be inside the current bar.
        last_position = [max((int(e.split("_")[1]) for e in t if e.startswith("Position_")), default=-1) for t in self.base_tokens]
        self.last_position = torch.tensor(last_position, device=device)
        self.last_position[self.starts_bar] = -1
        self.time_sig_of = [next((e.split("_")[1] for e in t if e.startswith("TimeSig_")), None) for t in self.base_tokens]
        self.other_time_sig = {}  # signature -> mask of tokens that would switch to another one
        self.has_drums = torch.tensor(
            [any(e == "Program_-1" or e.startswith("PitchDrum_") for e in t) for t in self.base_tokens], device=device
        )
        self.off_grid = {}  # beat (4 = quarter, 8 = eighth) -> mask of tokens starting a note off the grid
        self.programs_of = [{int(e.split("_")[1]) for e in t if e.startswith("Program_")} for t in self.base_tokens]
        self.other_programs = {}  # allowed instruments -> mask of tokens that would play another one

        self.seen, self.streak, self.empty_bars, self.bar_has_pitch, self.bar_notes = 0, 0, 0, True, 0
        self.bars, self.notes, self.position, self.program = [], set(), -1, 0
        self.time_sig, self.locked_time_sig = (4, 4), time_signature

    def _off_grid(self, beat):
        if beat not in self.off_grid:
            step = self.positions_per_beat * beat // self.grid  # positions per grid step
            self.off_grid[beat] = torch.tensor(
                [any(e.startswith("Position_") and int(e.split("_")[1]) % max(1, step) for e in t) for t in self.base_tokens],
                device=self.device,
            )
        return self.off_grid[beat]

    def _other_time_sig(self, time_sig):
        if time_sig not in self.other_time_sig:
            self.other_time_sig[time_sig] = torch.tensor(
                [v is not None and v != time_sig for v in self.time_sig_of], device=self.device
            )
        return self.other_time_sig[time_sig]

    def _other_programs(self, allowed):
        if allowed not in self.other_programs:
            self.other_programs[allowed] = torch.tensor(
                [not programs <= allowed for programs in self.programs_of], device=self.device
            )
        return self.other_programs[allowed]

    def __call__(self, idx, logits):
        for token_id in idx[0, self.seen :].tolist():
            for token in self.base_tokens[token_id]:
                self._update(token)
        self.seen = idx.size(1)

        if self.streak >= self.max_repeats:
            logits = logits / self.heat
        logits[:, (self.first_position >= 0) & (self.first_position <= self.position)] = float("-inf")
        bar_positions = self.time_sig[0] * self.positions_per_beat
        logits[:, self.last_position >= bar_positions] = float("-inf")
        if self.locked_time_sig:
            logits[:, self._other_time_sig(self.locked_time_sig)] = float("-inf")
        if self.grid:
            logits[:, self._off_grid(self.time_sig[1])] = float("-inf")
        if self.bar_notes >= self.max_bar_notes:  # wins over the silence rule, or nothing would be left to sample
            logits[:, ~self.starts_bar] = float("-inf")
        elif self.empty_bars >= self.max_empty_bars and not self.bar_has_pitch:
            logits[:, self.starts_bar | self.has_drums] = float("-inf")
        if self.instruments is not None:
            limited = logits.masked_fill(self._other_programs(self.instruments), float("-inf"))
            if not torch.isinf(limited).all():  # e.g. drums alone allowed while the silence rule wants a pitched note
                logits = limited
        return logits

    def _update(self, token):
        if token == "Bar_None":
            self.empty_bars = 0 if self.bar_has_pitch else self.empty_bars + 1
            self.bar_has_pitch, self.bar_notes = False, 0
            if self.notes:
                bar = frozenset(self.notes)
                repeated = any(len(self.bars) >= k and self._similar(bar, self.bars[-k]) for k in (1, 2, 4))
                self.streak = self.streak + 1 if repeated else 0
                self.bars.append(bar)
            self.notes, self.position = set(), -1
        elif token.startswith("Position_"):
            self.position = int(token.split("_")[1])
        elif token.startswith("TimeSig_"):
            value = token.split("_")[1]
            self.time_sig = tuple(int(v) for v in value.split("/"))
            self.locked_time_sig = self.locked_time_sig or value
        elif token.startswith("Program_"):
            self.program = int(token.split("_")[1])
        elif token.startswith("Pitch"):
            self.bar_notes += 1
            if token.startswith("Pitch_"):  # not PitchDrum_*
                self.bar_has_pitch = True
                self.notes.add((self.position, self.program, int(token.split("_")[1])))

    def _similar(self, a, b):
        """Share of notes the two bars have in common."""
        return len(a & b) / len(a | b) >= self.similarity


# Names for --instruments: the sounds the tokenizer plays (see FAMILY_PROGRAMS in preparation.py).
INSTRUMENT_NAMES = {
    "drums": -1, "piano": 0, "vibraphone": 11, "organ": 18, "acoustic-guitar": 25, "guitar": 27,
    "distortion-guitar": 30, "bass": 33, "violin": 40, "strings": 48, "brass": 61, "sax": 65,
    "melody": MELODY_PROGRAM, "lead": 81, "pad": 90, "atmosphere": 99, "banjo": 105, "taiko": 116,
}


def parse_instruments(text, tokenizer):
    """'piano,bass,drums' (or Program numbers) -> the Program numbers, checked against the tokenizer."""
    known = {int(t.split("_")[1]) for t in tokenizer.vocab if t.startswith("Program_")}
    programs = set()
    for name in (n.strip().lower() for n in text.split(",") if n.strip()):
        program = INSTRUMENT_NAMES.get(name, int(name) if name.lstrip("-").isdigit() else None)
        if program not in known:
            names = ", ".join(n for n, p in INSTRUMENT_NAMES.items() if p in known)
            raise SystemExit(f"This model has no instrument '{name}'. It knows: {names}.")
        programs.add(program)
    if programs <= {-1}:
        raise SystemExit("--instruments needs at least one instrument besides drums.")
    return programs


def drop_brief_parts(score, min_notes):
    """Remove the parts that play fewer than `min_notes` notes in the whole piece (all of them stay
    if every part is that short). Returns the names of the parts removed.

    Every note picks its instrument, and a few unlikely picks add parts that play a handful of notes
    and vanish. Forbidding new instruments while sampling wrecked the pieces, so they go afterwards."""
    keep = [t for t in score.tracks if len(t.notes) >= min_notes]
    if not keep:
        return []
    dropped = [f"{t.name or t.program} ({len(t.notes)})" for t in score.tracks if len(t.notes) < min_notes]
    score.tracks = keep
    return dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="saved_model_mem_clean/best.pt")
    parser.add_argument("--tokenizer", help="defaults to tokenizer.json next to the checkpoint")
    parser.add_argument("--out", default="output.mid")
    parser.add_argument("--max-tokens", type=int, default=2048, help="length of the piece in tokens (~90 per bar)")
    parser.add_argument("--temperature", type=float, default=1.0, help="lower = loops sooner, higher = wilder")
    parser.add_argument("--loop-temperature", type=float, default=1.25, help="used while stuck in a loop")
    parser.add_argument("--max-repeats", type=int, default=4, help="repeated bars allowed before getting bolder")
    parser.add_argument("--max-empty-bars", type=int, default=2, help="bars in a row without a pitched note (silent or drums alone)")
    parser.add_argument("--max-bar-notes", type=int, default=128, help="notes after which a bar must end")
    parser.add_argument("--grid", type=int, default=16, help="notes start on this grid (16 = sixteenth notes, 0 = anywhere)")
    parser.add_argument("--time-signature", help="e.g. 3/4 or 6/8 (default: the model picks)")
    parser.add_argument("--min-part-notes", type=int, default=10,
                        help="remove parts that play fewer notes than this in the whole piece (0 = keep all)")
    parser.add_argument("--instruments", help="only these, e.g. piano,bass,drums,melody (names: "
                        + ", ".join(INSTRUMENT_NAMES) + "; or Program numbers, -1 = drums)")
    parser.add_argument("--no-guard", action="store_true", help="plain sampling, none of the rules above")
    parser.add_argument("--top-p", type=float, default=1.0, help="below 1 cuts unlikely tokens, which makes loops likelier")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--prompt", help="MIDI file whose beginning the model should continue")
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", help="cpu, mps or cuda (default: the fastest there is); cpu leaves the GPU to a training run")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()

    model, checkpoint = load_model(args.checkpoint, device)
    model.eval()
    tokenizer_path = args.tokenizer or os.path.join(os.path.dirname(args.checkpoint), "tokenizer.json")
    tokenizer = REMI(params=tokenizer_path)
    bos, eos = tokenizer["BOS_None"], tokenizer["EOS_None"]

    if args.time_signature and f"TimeSig_{args.time_signature}" not in tokenizer.vocab:
        known = sorted(t.split("_")[1] for t in tokenizer.vocab if t.startswith("TimeSig_"))
        raise SystemExit(f"This model knows no {args.time_signature} bars, only {', '.join(known)}.")

    prompt = [bos]
    if args.prompt:
        prompt += encode(tokenizer, load_score(args.prompt))[: args.prompt_tokens]

    guard = None
    if not args.no_guard:
        guard = SamplingGuard(
            tokenizer,
            device,
            heat=args.loop_temperature / args.temperature,
            max_repeats=args.max_repeats,
            max_empty_bars=args.max_empty_bars,
            max_bar_notes=args.max_bar_notes,
            grid=args.grid,
            time_signature=args.time_signature,
            instruments=parse_instruments(args.instruments, tokenizer) if args.instruments else None,
        )

    print(f"Generating up to {args.max_tokens} tokens on {device} (step {checkpoint['step']} checkpoint)...")
    ids = model.generate(torch.tensor([prompt], device=device), args.max_tokens, bar_opening_tokens(tokenizer),
                         temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                         banned_ids=(tokenizer.pad_token_id, bos), eos_id=eos, logits_hook=guard)[0].tolist()

    ids = [i for i in ids if i not in tokenizer.special_tokens_ids]
    score = tokenizer.decode(ids)
    for track in score.tracks:
        if track.program == MELODY_PROGRAM and not track.is_drum:
            track.name = "Melody"
    if args.min_part_notes:
        dropped = drop_brief_parts(score, args.min_part_notes)
        if dropped:
            print(f"Removed parts with fewer than {args.min_part_notes} notes: {', '.join(dropped)}")
    score.dump_midi(args.out)
    num_notes = sum(len(t.notes) for t in score.tracks)
    print(f"Wrote {args.out}: {num_notes} notes in {len(score.tracks)} tracks, {score.to('second').end():.0f} seconds")


if __name__ == "__main__":
    main()
