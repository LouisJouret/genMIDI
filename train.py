"""Train the song-memory model on the token sequences produced by prepare_full.py or preparation.py.

    ./train_mem.sh                                              # the base run on the full Lakh data
    OUT=saved_model_mem_clean MAX_STEPS=10000 ./train_mem.sh --init-from saved_model_mem/best.pt \\
        --data data_ts --lr 3e-5 --warmup-steps 100             # the fine-tune on the clean songs

train_mem.sh restarts the run when it stops for lack of memory; see there.
"""
import argparse
import ctypes
import math
import os
import pickle
import shutil
import signal
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import torch
from miditok import REMI

from model import GPTConfig, MusicGPT, get_device
from preparation import bar_opening_tokens


class WindowSampler:
    """Draws random training windows, each from inside a single song, plus the bars before each window.

    Songs are picked in proportion to their length, so every token is equally likely to be seen, and
    some windows start at the very beginning so the model also learns how songs open. The song memory
    gets up to `memory_bars` complete bars that end before the window starts, the newest in the last
    slot, each cut to `bar_tokens` tokens; bar_lengths is 0 where a song has fewer bars before the window.
    """

    def __init__(self, sequences, block_size, pad_id, opens_bar, memory_bars, bar_tokens, start_prob=0.1):
        self.sequences = sequences
        self.window_len = block_size + 1
        self.pad_id = pad_id
        self.start_prob = start_prob
        lengths = np.array([len(s) for s in sequences], dtype=np.float64)
        self.weights = lengths / lengths.sum()
        self.opens_bar, self.memory_bars, self.bar_tokens = opens_bar, memory_bars, bar_tokens
        self._starts = {}

    def bar_starts(self, piece):
        if piece not in self._starts:
            self._starts[piece] = np.flatnonzero(self.opens_bar[np.asarray(self.sequences[piece])])
        return self._starts[piece]

    def sample(self, batch_size, rng):
        batch = np.full((batch_size, self.window_len), self.pad_id, dtype=np.int64)
        M, P = self.memory_bars, self.bar_tokens
        bar_tokens = np.full((batch_size, M, P), self.pad_id, dtype=np.int64)
        bar_lengths = np.zeros((batch_size, M), dtype=np.int64)
        for row, piece in enumerate(rng.choice(len(self.sequences), size=batch_size, p=self.weights)):
            seq = self.sequences[piece]
            start = 0
            if rng.random() >= self.start_prob:
                start = rng.integers(0, max(1, len(seq) - self.window_len + 1))
            window = seq[start : start + self.window_len].astype(np.int64)
            batch[row, : len(window)] = window
            starts = self.bar_starts(piece)
            ends = np.append(starts[1:], len(seq))
            before = np.flatnonzero(ends <= start)[-M:]  # complete bars before the window
            for slot, k in zip(range(M - len(before), M), before):
                bar = seq[starts[k] : min(ends[k], starts[k] + P)]
                bar_tokens[row, slot, : len(bar)] = bar
                bar_lengths[row, slot] = len(bar)
        x = torch.from_numpy(batch[:, :-1])
        y = torch.from_numpy(batch[:, 1:].copy())
        y[y == self.pad_id] = -100  # no loss on padding
        width = max(1, int(bar_lengths.max()))
        return x, y, torch.from_numpy(bar_tokens[..., :width]), torch.from_numpy(bar_lengths)


class SongView:
    """The songs of a token file on disk (prepare_full.py), read on demand: song i is tokens[offsets[i]:offsets[i+1]]."""

    def __init__(self, tokens, offsets):
        self.tokens, self.offsets = tokens, offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.tokens[self.offsets[i] : self.offsets[i + 1]]

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def load_dataset(data_dir):
    """dataset.pkl (preparation.py), or train_tokens.bin + train_index.npy + val.pkl (prepare_full.py)."""
    path = os.path.join(data_dir, "dataset.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            dataset = pickle.load(f)
        if "train_shifts" in dataset:  # older datasets also held transposed copies: the original keys only
            dataset["train"] = [s for s, shift in zip(dataset["train"], dataset["train_shifts"]) if shift == 0]
        return dataset
    tokens = np.memmap(os.path.join(data_dir, "train_tokens.bin"), dtype=np.uint16, mode="r")
    offsets = np.load(os.path.join(data_dir, "train_index.npy"))
    with open(os.path.join(data_dir, "val.pkl"), "rb") as f:
        val = pickle.load(f)["val"]
    return {"train": SongView(tokens, offsets), "val": val}


@torch.no_grad()
def evaluate(model, sampler, num_batches, batch_size, device, autocast):
    model.eval()
    rng = np.random.default_rng(1234)  # same windows every time, so val losses are comparable
    losses = []
    for _ in range(num_batches):
        x, y, *bars = sampler.sample(batch_size, rng)
        with autocast:
            _, loss = model(x.to(device), y.to(device), bars=tuple(b.to(device) for b in bars))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def lr_at(step, args):
    """Linear warmup, then cosine decay down to a tenth of the peak learning rate."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    min_lr = args.lr / 10
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
    return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data_full")
    parser.add_argument("--out", default="saved_model_mem")
    parser.add_argument("--block-size", type=int, default=2048, help="context length in tokens")
    parser.add_argument("--n-layer", type=int, default=8)
    parser.add_argument("--n-head", type=int, default=10)
    parser.add_argument("--d-model", type=int, default=640)
    parser.add_argument("--memory-bars", type=int, default=64, help="song memory: bars before the window")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4,
                        help="split each step into this many passes of --batch-size windows: same step, less memory")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    parser.add_argument("--init-from", help="start a new run (a fine-tune) from this checkpoint's weights")
    parser.add_argument("--throttle", type=float, default=0.0,
                        help="pause after every step for this fraction of its time, to leave the GPU to other apps "
                             "(0.25: training takes ~25%% longer)")
    parser.add_argument("--save-minutes", type=float, default=10, help="also save last.pt this often")
    parser.add_argument("--max-swap-growth", type=float, default=6, help="stop when swap has grown by this many GB")
    parser.add_argument("--min-disk", type=float, default=8, help="stop when the internal disk (where swap lives) has less GB free")
    parser.add_argument("--min-free", type=int, default=8,
                        help="stop (resume with --resume) when macOS reports less than this %% of memory free; 0 = never")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


STOP = threading.Event()  # set by Ctrl-C, a STOP file or the memory guard: save and exit after this step
GUARD_STOP = threading.Event()  # set by the memory guard only: exit with 76, so train_mem.sh restarts the run


class _SwapUsage(ctypes.Structure):  # struct xsw_usage (sys/sysctl.h)
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_bool)]


def _sysctl(name, value):
    """Read a sysctl into `value` directly. The guard runs in a thread, and starting a helper program
    (sysctl, memory_pressure) from a multithreaded process once killed a run on macOS: fork() aborted
    in the memory allocator's lock (crash report: _os_unfair_lock_unowned_abort in _malloc_fork_parent)."""
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if _libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), f"sysctl {name}")
    return value


_libc = ctypes.CDLL(None, use_errno=True)


def swap_used_gb():
    try:
        return _sysctl("vm.swapusage", _SwapUsage()).used / 2**30
    except OSError:
        return 0.0


def memory_free_percent():
    """What `memory_pressure -Q` reports as the system-wide memory free percentage."""
    try:
        return _sysctl("kern.memorystatus_level", ctypes.c_int()).value
    except OSError:
        return 100


def guard_memory(min_free, max_swap_growth, min_disk):
    """Stop the run before macOS runs out of memory or of disk for swap: resume with --resume.

    Free memory alone is not enough: macOS keeps ~20% free by swapping, and one run pushed swap from
    6 to 26 GB until the internal disk had 3 GB left (a 16 GB Mac froze that way once). So the run
    also stops when swap has grown by `max_swap_growth` GB or the internal disk has under `min_disk` GB.
    """
    low = 0
    start_swap = swap_used_gb()
    system_disk = "/System/Volumes/Data" if os.path.exists("/System/Volumes/Data") else "/"
    while True:
        free = memory_free_percent()
        swap_growth = swap_used_gb() - start_swap
        disk = shutil.disk_usage(system_disk).free / 1e9
        problem = (f"only {free}% of memory free" if free < min_free else
                   f"swap has grown by {swap_growth:.1f} GB" if swap_growth > max_swap_growth else
                   f"only {disk:.1f} GB left on the internal disk" if disk < min_disk else None)
        low = low + 1 if problem else 0
        if low == 3:
            print(f"Stopping: {problem}. Saving after this step; continue later with --resume.", flush=True)
            GUARD_STOP.set()
            STOP.set()
        if low >= 30:  # a minute later and still no room: don't wait for the save
            print("Still no memory free: stopping without saving.", flush=True)
            os._exit(3)
        time.sleep(2)


def on_interrupt(signum, frame):
    if STOP.is_set():  # second Ctrl-C: quit now
        os._exit(130)
    print("\nSaving and stopping after this step (Ctrl-C again to quit without saving).", flush=True)
    STOP.set()


def main():
    args = parse_args()
    if args.min_free and sys.platform == "darwin":
        threading.Thread(target=guard_memory, args=(args.min_free, args.max_swap_growth, args.min_disk),
                         daemon=True).start()
    signal.signal(signal.SIGINT, on_interrupt)
    signal.signal(signal.SIGTERM, on_interrupt)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = get_device()
    os.makedirs(args.out, exist_ok=True)

    dataset = load_dataset(args.data)
    tokenizer_path = os.path.join(args.data, "tokenizer.json")
    tokenizer = REMI(params=tokenizer_path)
    shutil.copy(tokenizer_path, os.path.join(args.out, "tokenizer.json"))  # generate_music.py looks for it here

    checkpoint = init = None
    last_path = os.path.join(args.out, "last.pt")
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu")
        cfg = GPTConfig.from_dict(checkpoint["config"])
    elif args.init_from:
        init = torch.load(args.init_from, map_location="cpu")
        cfg = GPTConfig.from_dict(init["config"])
        if cfg.vocab_size != len(tokenizer):
            raise SystemExit(f"{args.init_from} was trained with another tokenizer than {tokenizer_path}.")
    else:
        cfg = GPTConfig(vocab_size=len(tokenizer), block_size=args.block_size, n_layer=args.n_layer,
                        n_head=args.n_head, d_model=args.d_model, memory_bars=args.memory_bars)

    opens = bar_opening_tokens(tokenizer)
    memory = dict(opens_bar=opens, memory_bars=cfg.memory_bars, bar_tokens=cfg.bar_tokens)
    train_sampler = WindowSampler(dataset["train"], cfg.block_size, tokenizer.pad_token_id, **memory)
    val_sampler = WindowSampler(dataset["val"], cfg.block_size, tokenizer.pad_token_id, **memory)
    model = MusicGPT(cfg).to(device)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": args.weight_decay},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    step, best_val_loss = 0, float("inf")
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, best_val_loss = checkpoint["step"], checkpoint["best_val_loss"]
        if "rng" in checkpoint:  # the same windows as if it had never stopped
            rng.bit_generator.state = checkpoint["rng"]
        print(f"Resumed from step {step} (best val loss {best_val_loss:.3f})")
    elif init:
        model.load_state_dict(init["model"])
        print(f"Starting from {args.init_from} (step {init['step']})")

    train_tokens = sum(len(s) for s in dataset["train"])
    print(
        f"Model: {model.num_params() / 1e6:.1f}M parameters on {device} | "
        f"train: {len(dataset['train'])} pieces, {train_tokens:,} tokens | val: {len(dataset['val'])} pieces"
    )
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    windows_per_step = args.batch_size * args.grad_accum  # also used for validation, so its windows match across runs

    def run_eval(sampler):
        return evaluate(model, sampler, args.eval_batches, windows_per_step, device, autocast)

    if init:  # where the run starts, to compare against; it is also the best so far, so best.pt never ends up worse
        val_loss, train_eval = run_eval(val_sampler), run_eval(train_sampler)
        best_val_loss = val_loss
        torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": val_loss},
                   os.path.join(args.out, "best.pt"))
        print(f"step {step:6d} | val loss {val_loss:.3f} | train eval {train_eval:.3f} (before training) | saved best.pt")

    stop_file = os.path.join(args.out, "STOP")
    val_loss = checkpoint.get("val_loss") if checkpoint else None

    def save_last():
        """Everything needed to continue exactly here; written to a temporary file first, so an
        interruption mid-save never leaves a broken last.pt."""
        state = {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": val_loss,
                 "optimizer": optimizer.state_dict(), "best_val_loss": best_val_loss, "rng": rng.bit_generator.state}
        torch.save(state, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    model.train()
    t0, tokens_seen = time.time(), 0
    last_save = time.time()
    while step < args.max_steps:
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_start = time.time()
        loss = 0.0
        out_of_memory = False
        for _ in range(args.grad_accum):
            x, y, *bars = train_sampler.sample(args.batch_size, rng)
            try:
                with autocast:
                    _, part = model(x.to(device), y.to(device), bars=tuple(b.to(device) for b in bars))
                (part / args.grad_accum).backward()
            except RuntimeError as error:
                if "out of memory" not in str(error):
                    raise
                out_of_memory = True
                break
            loss += part.item() / args.grad_accum
        tokens_seen += args.batch_size * args.grad_accum * cfg.block_size
        if out_of_memory:
            # On the Apple GPU memory isn't given back after this error, so skipping the window only
            # led to every later one failing too. Save (the sampler has moved past this window) and
            # exit with 75: train_mem.sh restarts it in a fresh process.
            optimizer.zero_grad(set_to_none=True)
            print(f"step {step:6d} | out of GPU memory: saving, then restarting with fresh memory", flush=True)
            save_last()
            sys.exit(75)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if args.throttle:
            if device.type == "mps":
                torch.mps.synchronize()  # the step's GPU work is done, so the pause really leaves the GPU idle
            time.sleep(args.throttle * (time.time() - step_start))

        if step % args.log_every == 0:
            tokens_per_sec = tokens_seen / (time.time() - t0)
            print(f"step {step:6d} | loss {loss:.3f} | lr {lr:.2e} | {tokens_per_sec:,.0f} tok/s")
            t0, tokens_seen = time.time(), 0

        if step % args.eval_every == 0 or step == args.max_steps:
            val_loss = run_eval(val_sampler)
            # The same number of fixed training windows: the gap to val_loss shows memorisation,
            # which the loss of single training batches is too noisy to show.
            train_eval = run_eval(train_sampler)
            improved = val_loss < best_val_loss
            best_val_loss = min(best_val_loss, val_loss)
            save_last()
            last_save = time.time()
            if improved:
                torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": val_loss},
                           os.path.join(args.out, "best.pt"))
            print(f"step {step:6d} | val loss {val_loss:.3f} | train eval {train_eval:.3f}" + (" | saved best.pt" if improved else ""))
            t0, tokens_seen = time.time(), 0

        if STOP.is_set() or os.path.exists(stop_file):
            save_last()
            if os.path.exists(stop_file):
                os.remove(stop_file)
            print(f"Stopped at step {step}, saved {last_path}. Continue with --resume.", flush=True)
            if GUARD_STOP.is_set():
                # A fresh process gives the GPU's memory back, which is what lets swap shrink again:
                # train_mem.sh waits a minute and restarts on 76.
                sys.exit(76)
            return
        if time.time() - last_save > args.save_minutes * 60:
            save_last()
            last_save = time.time()

    print(f"Done. Best val loss {best_val_loss:.3f}, model in {args.out}/best.pt")


if __name__ == "__main__":
    main()
