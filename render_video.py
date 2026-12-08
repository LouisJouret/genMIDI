"""Render a MIDI file to an MP4: every instrument's sound plus notes falling onto a keyboard.

    python render_video.py output.mid                  # -> output.mp4
    python render_video.py output.mid --out clip.mp4
    python render_video.py output.mid --out song.wav   # audio only, e.g. for GarageBand
    python render_video.py output.mid --dry            # the plain synthesizer, as before

Needs ffmpeg on the PATH (brew install ffmpeg) and
    pip install pillow pedalboard && pip install --no-deps tinysoundfont
The instrument sounds come from the free GeneralUser GS SoundFont, which is downloaded to
soundfonts/ the first time.

A SoundFont alone sounds like a cheap keyboard: every note exactly on the grid, every
instrument in the middle, no room around it. So by default the notes are humanised (started a
few milliseconds early or late, a little louder or softer), the instruments are spread across
the stereo field, everything but drums and bass gets a room reverb, and the mix is compressed
and limited like a finished track.
"""
import argparse
import os
import subprocess
import tempfile
import wave

import numpy as np
import pedalboard
import requests
import tinysoundfont
from PIL import Image, ImageDraw, ImageFont
from symusic import Score

SOUNDFONT_URL = "https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2"
SAMPLE_RATE = 44100
WIDTH, HEIGHT, KEYBOARD_HEIGHT = 1280, 720, 110
SECONDS_VISIBLE = 3.0  # how long a note takes to fall from the top to the keyboard
BLACK_KEYS = {1, 3, 6, 8, 10}  # pitch classes


def ensure_soundfont(path):
    if not os.path.exists(path):
        print(f"Downloading SoundFont to {path} (32 MB, one time)...")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        response = requests.get(SOUNDFONT_URL, timeout=120)
        response.raise_for_status()
        with open(path, "wb") as f:
            f.write(response.content)
    return path


# Stereo position by General MIDI family (0 = left, 64 = centre, 127 = right). Drums, bass and
# the melody stay in the middle like on a record; parts of the same family alternate sides.
PAN_BY_FAMILY = {0: 50, 1: 84, 2: 78, 3: 36, 4: 64, 5: 88, 6: 80, 7: 46, 8: 82, 9: 70, 10: 64,
                 11: 64, 12: 40, 13: 86, 14: 44, 15: 64}
MELODY_PROGRAM = 73


def is_rhythm_section(track):
    """Drums and bass: they stay dry, since reverb muddies the low end and blurs the groove."""
    return track.is_drum or 32 <= track.program < 40


def humanise(score, rng, timing_ms=6, drum_timing_ms=3, velocity=5):
    """Start each note a few milliseconds early or late and play it a little louder or softer.

    Generated notes sit exactly on a sixteenth-note grid with 16 loudness levels, which sounds
    programmed. The shifts are small (a standard deviation of 6 ms, 3 ms for drums so the
    groove stays tight, and 5 velocity steps) and never move a note by more than 2.5 of those.
    """
    for track in score.tracks:
        sigma = (drum_timing_ms if track.is_drum else timing_ms) / 1000
        for note in track.notes:
            shift = float(np.clip(rng.normal(0, sigma), -2.5 * sigma, 2.5 * sigma))
            note.time = max(0.0, note.time + shift)
            note.velocity = int(np.clip(note.velocity + rng.normal(0, velocity), 1, 127))
    return score


def render_audio(score, soundfont_path, tail=2.0, tracks=None, pan=False, length=None, drum_kit=0):
    """Synthesize the score (in seconds), or only `tracks` of it, into a float32 stereo array."""
    synth = tinysoundfont.Synth(samplerate=SAMPLE_RATE)
    sfid = synth.sfload(soundfont_path)

    events = []  # (time, order, callable); note-offs sort before note-ons at the same time
    free_channels = [c for c in range(16) if c != 9]
    sides = {}  # family -> how many parts of it are placed already
    for track in score.tracks if tracks is None else tracks:
        if track.is_drum:
            channel = 9
            synth.program_select(channel, sfid, 128, drum_kit, is_drums=True)
        else:
            channel = free_channels.pop(0) if len(free_channels) > 1 else free_channels[0]
            synth.program_select(channel, sfid, 0, track.program)
            if pan:
                family = track.program // 8
                position = 64 if track.program == MELODY_PROGRAM else PAN_BY_FAMILY.get(family, 64)
                if sides.get(family, 0) % 2:  # a second guitar goes to the other side
                    position = 128 - position
                sides[family] = sides.get(family, 0) + 1
                synth.control_change(channel, 10, int(np.clip(position, 0, 127)))
        for note in track.notes:
            events.append((note.time, 1, lambda c=channel, n=note: synth.noteon(c, n.pitch, n.velocity)))
            events.append((note.time + note.duration, 0, lambda c=channel, n=note: synth.noteoff(c, n.pitch)))
        for pedal in track.pedals:
            events.append((pedal.time, 1, lambda c=channel: synth.control_change(c, 64, 127)))
            events.append((pedal.time + pedal.duration, 0, lambda c=channel: synth.control_change(c, 64, 0)))
    events.sort(key=lambda e: (e[0], e[1]))

    chunks, cursor = [], 0
    for time, _, trigger in events:
        target = int(round(time * SAMPLE_RATE))
        if target > cursor:
            chunks.append(np.frombuffer(synth.generate(target - cursor), dtype=np.float32).copy())
            cursor = target
        trigger()
    chunks.append(np.frombuffer(synth.generate(int(tail * SAMPLE_RATE)), dtype=np.float32).copy())

    audio = np.concatenate(chunks).reshape(-1, 2)
    if length is not None:  # stems are summed, so they must line up
        audio = np.pad(audio, ((0, max(0, length - len(audio))), (0, 0)))[:length]
    if pan:  # stems: the master chain sets the level
        return audio
    peak = np.abs(audio).max()
    return audio / peak * 0.9 if peak > 0 else audio


def produce(score, soundfont_path, reverb=1.0, tail=3.0, drum_kit=0):
    """Mix the score like a record: two stems, reverb on one, then compression and a limiter."""
    rhythm = [t for t in score.tracks if is_rhythm_section(t)]
    rest = [t for t in score.tracks if not is_rhythm_section(t)]
    length = int((score.end() + tail) * SAMPLE_RATE)
    stems = []
    for tracks, wet in ((rhythm, 0.04), (rest, 0.22)):
        if not tracks:
            continue
        stem = render_audio(score, soundfont_path, tracks=tracks, pan=True, length=length, drum_kit=drum_kit)
        room = pedalboard.Reverb(room_size=0.45, damping=0.55, width=1.0,
                                 wet_level=min(1.0, wet * reverb), dry_level=1.0 - min(0.5, wet * reverb) / 2)
        stems.append(room(stem.T, SAMPLE_RATE))
    mix = np.sum(stems, axis=0)
    peak = np.abs(mix).max()
    if peak > 0:
        mix = mix / peak * 0.5  # same headroom for every piece before the master chain
    master = pedalboard.Pedalboard([
        pedalboard.HighpassFilter(cutoff_frequency_hz=30),  # rumble nobody hears
        pedalboard.Compressor(threshold_db=-20, ratio=2.5, attack_ms=15, release_ms=200),
        pedalboard.Gain(gain_db=6),
        pedalboard.Limiter(threshold_db=-1.0, release_ms=100),
    ])
    out = master(mix.astype(np.float32), SAMPLE_RATE).T
    peak = np.abs(out).max()
    ceiling = 10 ** (-1 / 20)  # -1 dBFS: the limiter lets the odd fast peak through
    return out * (ceiling / peak) if peak > ceiling else out


def write_wav(path, audio):
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes((audio * 32767).astype("<i2").tobytes())


def key_layout():
    """x-extent of each of the 88 piano keys (MIDI 21-108), laid out like a real keyboard."""
    white_width = WIDTH / 52
    keys, white_index = {}, 0
    for pitch in range(21, 109):
        if pitch % 12 in BLACK_KEYS:
            x = white_index * white_width - white_width * 0.3
            keys[pitch] = (x, x + white_width * 0.6, True)
        else:
            keys[pitch] = (white_index * white_width, (white_index + 1) * white_width, False)
            white_index += 1
    return keys


PALETTE = [(70, 205, 185), (240, 160, 70), (120, 150, 240), (230, 100, 140),
           (170, 210, 90), (190, 120, 230), (240, 210, 80), (90, 190, 235)]  # one per instrument
FAMILIES = ["Piano", "Chromatic perc.", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass",
            "Reed", "Pipe", "Synth lead", "Synth pad", "Synth FX", "Ethnic", "Percussive", "Sound FX"]


def note_color(velocity, is_black, base):
    shade = (0.75 if is_black else 1.0) * (0.5 + 0.5 * velocity / 127)
    return tuple(int(c * shade) for c in base)


def render_frames(score, title, duration, fps):
    """Yield one RGB frame (as bytes) per video frame."""
    keys = key_layout()
    keyboard_top = HEIGHT - KEYBOARD_HEIGHT
    pixels_per_second = keyboard_top / SECONDS_VISIBLE
    font = ImageFont.load_default(size=22)
    small_font = ImageFont.load_default(size=15)

    # Drums have no place on a keyboard; they are heard, not drawn.
    tracks = [t for t in score.tracks if not t.is_drum and len(t.notes) > 0]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(tracks))]
    notes, note_colors = [], []
    for track, color in zip(tracks, colors):
        for n in track.notes:
            if 21 <= n.pitch <= 108:
                notes.append(n)
                note_colors.append(color)
    start = np.array([n.time for n in notes])
    end = start + np.array([n.duration for n in notes])
    # Draw white-key notes first so black-key notes stay visible on top.
    order = sorted(range(len(notes)), key=lambda i: keys[notes[i].pitch][2])

    background = Image.new("RGB", (WIDTH, HEIGHT), (18, 20, 24))
    draw = ImageDraw.Draw(background)
    for pitch, (x0, _, _) in keys.items():
        if pitch % 12 in (0, 5):  # faint guide line at every C and F
            draw.line([(x0, 0), (x0, keyboard_top)], fill=(30, 34, 40))
    legend = []  # which color is which instrument, when there is more than a piano
    if len(tracks) > 1 or any(t.is_drum for t in score.tracks):
        legend = [(t.name if t.name == "Melody" else FAMILIES[t.program // 8], c) for t, c in zip(tracks, colors)]
        legend += [("Drums", None)] if any(t.is_drum for t in score.tracks) else []

    for frame in range(int(np.ceil(duration * fps))):
        t = frame / fps
        image = background.copy()
        draw = ImageDraw.Draw(image)
        visible = (start < t + SECONDS_VISIBLE) & (end > t)
        active = {}
        for i in order:
            if not visible[i]:
                continue
            note = notes[i]
            x0, x1, is_black = keys[note.pitch]
            color = note_color(note.velocity, is_black, note_colors[i])
            y_bottom = keyboard_top - (start[i] - t) * pixels_per_second
            y_top = keyboard_top - (end[i] - t) * pixels_per_second
            draw.rounded_rectangle(
                [x0 + 1, max(y_top, -10), x1 - 1, min(y_bottom, keyboard_top)],
                radius=3,
                fill=color,
                outline=tuple(c // 2 for c in color),
            )
            if start[i] <= t:
                active[note.pitch] = color

        # Keyboard: white keys, then black keys on top; pressed keys light up.
        for pitch, (x0, x1, is_black) in keys.items():
            if not is_black:
                draw.rectangle([x0, keyboard_top, x1 - 1, HEIGHT], fill=active.get(pitch, (235, 235, 230)), outline=(60, 60, 60))
        for pitch, (x0, x1, is_black) in keys.items():
            if is_black:
                draw.rectangle([x0, keyboard_top, x1, keyboard_top + KEYBOARD_HEIGHT * 0.62], fill=active.get(pitch, (25, 25, 28)))
        draw.rectangle([0, keyboard_top - 3, WIDTH, keyboard_top], fill=(200, 60, 70))

        draw.text((16, 12), title, fill=(200, 200, 200), font=font)
        clock = f"{int(t // 60)}:{int(t % 60):02d} / {int(duration // 60)}:{int(duration % 60):02d}"
        draw.text((WIDTH - 16, 12), clock, fill=(200, 200, 200), font=font, anchor="ra")
        x = 16
        for name, color in legend:
            if x > WIDTH - 120:
                break
            if color:
                draw.rounded_rectangle([x, 46, x + 12, 58], radius=2, fill=color)
                x += 18
            draw.text((x, 44), name, fill=(150, 150, 150), font=small_font)
            x += draw.textlength(name, font=small_font) + 16
        yield image.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("midi")
    parser.add_argument("--out", help="defaults to the MIDI path with .mp4")
    parser.add_argument("--soundfont", default="soundfonts/GeneralUser-GS.sf2",
                        help="any .sf2; MatrixSF (1 GB, real recorded drum kits) sounds more like a real band")
    parser.add_argument("--drum-kit", type=int, default=0,
                        help="preset in the SoundFont's drum bank (in MatrixSF: 6 = Salamander kit, 17 = real power kit)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--dry", action="store_true", help="the plain synthesizer: no humanising, panning, reverb or mastering")
    parser.add_argument("--reverb", type=float, default=1.0, help="reverb amount (0 = none, 2 = twice the default)")
    parser.add_argument("--no-humanise", action="store_true", help="keep every note exactly as written")
    parser.add_argument("--seed", type=int, default=0, help="for the humanising")
    args = parser.parse_args()
    out = args.out or os.path.splitext(args.midi)[0] + ".mp4"

    score = Score(args.midi).to("second")
    soundfont = ensure_soundfont(args.soundfont)
    if args.dry:
        audio = render_audio(score, soundfont, drum_kit=args.drum_kit)
    else:
        if not args.no_humanise:
            humanise(score, np.random.default_rng(args.seed))
        audio = produce(score, soundfont, reverb=args.reverb, drum_kit=args.drum_kit)
    duration = len(audio) / SAMPLE_RATE

    if out.lower().endswith(".wav"):
        write_wav(out, audio)
        print(f"Wrote {out} ({duration:.0f} s)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "audio.wav")
        write_wav(wav_path, audio)
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(args.fps), "-i", "-",
             "-i", wav_path,
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             "-c:a", "aac", "-b:a", "192k", "-shortest", out],
            stdin=subprocess.PIPE,
        )
        title = os.path.basename(args.midi)
        for frame in render_frames(score, title, duration, args.fps):
            ffmpeg.stdin.write(frame)
        ffmpeg.stdin.close()
        if ffmpeg.wait() != 0:
            raise SystemExit("ffmpeg failed")
    print(f"Wrote {out} ({duration:.0f} s)")


if __name__ == "__main__":
    main()
