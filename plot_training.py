"""Plot the losses in train.log while training runs.

    python plot_training.py saved_model_mem                        # live window, refreshes every 10 s
    python plot_training.py saved_model_mem other_run              # compare runs
    python plot_training.py saved_model_mem --save progress.png    # write an image instead
    python plot_training.py saved_model_mem_clean --reference saved_model_mem   # a fine-tune against where it started
    python plot_training.py new_run saved_model_mem --follow-first # the old run only as far as the new one

train.py logs the loss of a single batch every --log-every steps, which jumps around, so
the plot also draws its moving average. At every validation train.py also measures the loss
on fixed training windows (squares), the same way as the validation loss. The title shows the
gap between the two (marked ~ for older logs, where it comes from the noisy batch losses): a
validation loss well above the training loss means the model is memorising its training songs. --reference draws where a finished run ended
(its best validation loss and its final training loss) as horizontal lines, for runs that
can't be compared step by step, such as a fine-tune that restarts at step 0.
Zooming in with the toolbar keeps the view; the home button goes back to following the run.
"""
import argparse
import os
import re

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

TRAIN_LINE = re.compile(r"step\s+(\d+) \| loss ([\d.]+) \| lr \S+ \| ([\d,]+) tok/s")
VAL_LINE = re.compile(r"step\s+(\d+) \| val loss ([\d.]+)(?: \| train eval ([\d.]+))?")
RESUME_LINE = re.compile(r"Resumed from step (\d+)")


def read_log(path):
    """Training, validation and fixed-training-window losses by step, and the latest speed in tokens per second."""
    train, val, train_eval, speed = {}, {}, {}, None
    with open(path) as f:
        for line in f:
            if match := TRAIN_LINE.match(line):
                train[int(match[1])] = float(match[2])
                speed = int(match[3].replace(",", ""))
            elif match := VAL_LINE.match(line):
                val[int(match[1])] = float(match[2])
                if match[3]:
                    train_eval[int(match[1])] = float(match[3])
            elif match := RESUME_LINE.match(line):  # steps after the checkpoint are trained again
                start = int(match[1])
                train = {step: loss for step, loss in train.items() if step <= start}
                val = {step: loss for step, loss in val.items() if step <= start}
                train_eval = {step: loss for step, loss in train_eval.items() if step <= start}
    return sorted(train.items()), sorted(val.items()), sorted(train_eval.items()), speed


def recent_training_loss(train, train_eval, steps=2000):
    """The training loss to compare with validation: measured on fixed windows when the log has it,
    else the mean single-batch loss of the last `steps` steps (marked approximate)."""
    if train_eval:
        return train_eval[-1][1], False
    recent = [loss for step, loss in train if step > train[-1][0] - steps]
    return sum(recent) / len(recent), True


def moving_average(values, weight=0.9):
    average, out = values[0], []
    for value in values:
        average = weight * average + (1 - weight) * value
        out.append(average)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="model folders with a train.log")
    parser.add_argument("--every", type=float, default=10, help="seconds between refreshes")
    parser.add_argument("--save", help="write the plot to this image file and exit")
    parser.add_argument("--reference", nargs="*", default=[], help="finished runs to draw as horizontal lines")
    parser.add_argument("--follow-first", action="store_true",
                        help="show the other runs only as far as the first one has got, to compare at the same step")
    args = parser.parse_args()
    for run in args.runs + args.reference:
        if not os.path.exists(os.path.join(run, "train.log")):
            raise SystemExit(f"No train.log in {run}")

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.canvas.manager.set_window_title("Training")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    lines = {}
    for i, run in enumerate(args.runs):
        name = os.path.basename(os.path.normpath(run))
        lines[run] = (
            ax.plot([], [], color=f"C{i}", alpha=0.2, linewidth=0.8)[0],
            ax.plot([], [], color=f"C{i}", linewidth=1.5, label=f"{name} training (average)")[0],
            ax.plot([], [], color=f"C{i}", linestyle="--", marker="o", markersize=3, label=f"{name} validation")[0],
            ax.plot([], [], color=f"C{i}", linestyle=":", marker="s", markersize=3, label=f"{name} training windows")[0],
        )
    reference_values = []  # the y-axis keeps the reference lines in view
    for i, run in enumerate(args.reference, start=len(args.runs)):
        name = os.path.basename(os.path.normpath(run))
        train, val, train_eval, _ = read_log(os.path.join(run, "train.log"))
        if val:
            best = min(loss for _, loss in val)
            ax.axhline(best, color=f"C{i}", linestyle="--", linewidth=1, label=f"{name} best validation ({best:.3f})")
            reference_values.append(best)
        if train:
            end, approximate = recent_training_loss(train, train_eval)
            ax.axhline(end, color=f"C{i}", linestyle=":", linewidth=1,
                       label=f"{name} training at the end ({'~' if approximate else ''}{end:.3f})")
            reference_values.append(end)
    followed = {}  # the view the last refresh set; a different one means the user zoomed in

    def refresh(_frame=None):
        titles, shown, limit = [], list(reference_values), None
        for run, (raw, average, val_line, train_eval_line) in lines.items():
            train, val, train_eval, speed = read_log(os.path.join(run, "train.log"))
            if limit is not None:  # --follow-first: exactly as far as the first run has got
                train, val, train_eval = ([p for p in points if p[0] <= limit] for points in (train, val, train_eval))
            elif args.follow_first and train:
                limit = train[-1][0]
            name = os.path.basename(os.path.normpath(run))
            averages = []
            if train:
                steps, losses = zip(*train)
                averages = moving_average(losses)
                raw.set_data(steps, losses)
                average.set_data(steps, averages)
            if val:
                val_line.set_data(*zip(*val))
                if train_eval:
                    train_eval_line.set_data(*zip(*train_eval))
                best_step, best = min(val, key=lambda point: point[1])
            # The y-axis fits the curves to read (averages, validation, training windows); the
            # single-batch losses are too noisy and are clipped at its edges.
            shown += [loss for _, loss in val] + [loss for _, loss in train_eval] + averages
            title = f"{name}: step {train[-1][0]:,}" if train else f"{name}: no steps yet"
            if val:
                title += f" | val loss {val[-1][1]:.3f} (best {best:.3f} at step {best_step:,})"
                if train:
                    reference, approximate = recent_training_loss(train, train_eval)
                    title += f" | gap {'~' if approximate else ''}{val[-1][1] - reference:+.3f}"
            if speed:
                title += f" | {speed:,} tok/s"
            titles.append(title)
        ax.set_title("\n".join(titles), fontsize=10)
        # Only what has data (older logs have no training windows).
        ax.legend(handles=[h for h in ax.get_lines() if not h.get_label().startswith("_") and len(h.get_xdata())],
                  loc="best", framealpha=0.8)

        if not followed or followed["view"] == (ax.get_xlim(), ax.get_ylim()):
            ax.relim()
            ax.autoscale_view()
            if shown:
                low, high = min(shown), max(shown)
                margin = max(high - low, 0.02) * 0.08
                ax.set_ylim(low - margin, high + margin)
            followed["view"] = (ax.get_xlim(), ax.get_ylim())
            if fig.canvas.toolbar:  # the next zoom then makes this view the home button's
                fig.canvas.toolbar.update()
        fig.canvas.draw_idle()

    if args.save:
        refresh()
        fig.savefig(args.save, dpi=120, bbox_inches="tight")
        print(f"Wrote {args.save}")
        return
    animation = FuncAnimation(fig, refresh, interval=args.every * 1000, cache_frame_data=False)  # noqa: F841
    plt.show()


if __name__ == "__main__":
    main()
