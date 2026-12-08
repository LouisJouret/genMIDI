# genMIDI 🎵
A personal project for generating music with AI: a 52M-parameter transformer that writes multi-instrument songs (drums, bass, guitars, keys, a melody ...) one event at a time, trained on the [Lakh MIDI](https://colinraffel.com/projects/lmd/) dataset.

> **A proof of concept.** The pieces have a band, a beat and some structure, but the model is too small to write music that is good to listen to yet. The pipeline (data, tokens, training, sampling, rendering) is what this repo is for; a bigger model is the next step.

[![A one-minute piece written by the model (click to play)](media/clean_band_2_preview.png)](media/clean_band_2_60s.mp4)

*A piece written from scratch by the released model, rendered with `render_video.py` (click to play, with sound).*

- `download.py` downloads Lakh MIDI: the "clean" subset (17,256 files) and the full collection (178,561 files).
- `preparation.py` turns MIDI files into tokens with [miditok](https://github.com/Natooz/MidiTok) (the clean subset, into `data_ts/`).
- `prepare_full.py` does the same for the full collection, with the same vocabulary (into `data_full/`).
- `model.py` is the model: a Llama-style transformer with a song memory.
- `train.py` trains it; `train_mem.sh` runs `train.py` and restarts it when it stops for lack of memory.
- `generate_music.py` writes a new piece to `output.mid`.
- `render_video.py` turns a MIDI file into an MP4 (or WAV) you can listen to.
- `plot_training.py` draws a live graph of the losses in a model folder's `train.log`.

## Quick start: generate with the trained model
```bash
uv venv -p 3.12 .venv && source .venv/bin/activate   # or python3.12 -m venv .venv
uv pip install -r requirements.txt

mkdir -p saved_model_mem_clean
gh release download v1.0 -R LouisJouret/genMIDI -D saved_model_mem_clean   # best.pt (199 MB) + tokenizer.json
python generate_music.py --max-tokens 4096 --out piece.mid                     # ~45 bars
python render_video.py piece.mid                                               # -> piece.mp4
```
Without `gh`, download `best.pt` and `tokenizer.json` from the [v1.0 release](https://github.com/LouisJouret/genMIDI/releases/tag/v1.0) into `saved_model_mem_clean/`.

## The tokens
Every song becomes one sequence of [REMI](https://arxiv.org/abs/2002.00212) events:
```
BOS  Bar TimeSig_4/4 Position_0 Tempo_120 Program_33 Pitch_40 Velocity_71 Duration_1.0.8  Program_-1 PitchDrum_36 ...  EOS
```
so where a note starts (on a 32nd-note grid), how long it lasts, how loud it is and which instrument plays it are all part of what the model learns.
- **Every instrument and the drums**, interleaved in time; each note is preceded by its instrument (`Program_33 Pitch_40` is a bass note).
- **One sound per instrument family** (17 instruments plus drums, with three kinds of guitar: acoustic, clean, distorted). With all 128 General MIDI programs the model spread "a guitar" over 8 program numbers and sprinkled 40 to 60 instruments into every piece.
- **A melody**: each song's melody (a track named like "Melody" or "Vocal", else the busiest part above middle C that plays one note at a time; 87% of songs have one) always plays as a flute, a sound nothing else uses. Otherwise it merged with the accompaniment, and the model hardly ever wrote a tune.
- **Time signatures**: every bar starts with its signature (3/4, 6/8, 12/8 ...), so waltzes aren't cut into 4-beat bars. In x/8 the beat is an eighth note.
- **BPE**: frequent token combinations are merged into single tokens, as for text, into a 2,000-token vocabulary. A bar of a band takes about 96 tokens instead of ~190, and `Bar TimeSig_4/4 Position_0` is a single token.

Each song stays its own sequence (training windows never span two songs), and the train/validation split is by song: Lakh often has several versions of one song (`Title.mid`, `Title.1.mid` ...), and they all land on the same side.

## The model
`MusicGPT` in `model.py`, 52.1M parameters:
- **Llama-style** decoder, 8 layers × 640, 10 heads: rotary position embeddings, RMSNorm, SwiGLU, no biases, and normalised queries and keys (QK-norm), which keeps training from stalling early on.
- **A 2,048-token window**: about 22 bars of a band, read note by note.
- **A song memory**: a small bar encoder (2 layers × 384) sums up each of the 64 complete bars before the window as one vector, and every second layer can look those up with cross-attention. So the model knows what the song did up to about 86 bars back (the median song has 103 bars), enough for its verses and choruses, without reading all of it note by note. In generation, each bar is summarised once, when it has left the window.

## Training it yourself
Training happens in two stages: a base run on the full Lakh collection, then a gentle fine-tune on the clean subset.
```bash
python download.py                                                     # clean subset into midi_files/ (~234 MB)
python download.py --source lakh-full --out midi_files_full            # full collection (1.8 GB)
python preparation.py                                                  # -> data_ts/: learns the BPE vocabulary (a few minutes)
python prepare_full.py --tokenizer data_ts/tokenizer.json --val-from data_ts --out data_full   # -> data_full/ (~13 min)

./train_mem.sh                                                         # base run -> saved_model_mem/ (~65 h on an M4)
OUT=saved_model_mem_clean MAX_STEPS=10000 ./train_mem.sh --init-from saved_model_mem/best.pt \
    --data data_ts --lr 3e-5 --warmup-steps 100                        # fine-tune -> saved_model_mem_clean/ (~11 h)
python plot_training.py saved_model_mem                                # live graph of the losses
```
To fine-tune the released model on other MIDI files, tokenize them with its vocabulary: `python preparation.py --midi-dir my_midis --tokenizer saved_model_mem_clean/tokenizer.json --out data_mine`.

**The data.** The clean subset gives 16,151 training songs (171M tokens) and 867 validation songs. The full collection is ten times larger but rougher, so `prepare_full.py` filters it:
- the validation songs are the clean subset's, and files whose title matches one of them are left out of training (1,481);
- files that tokenize to exactly the same tokens are kept once (13,831 duplicates);
- at least 60% of a file's notes must lie within 1/32 of a beat of the sixteenth-note grid. 11% of the files were played in without a click, so their notes fall between the beats, and a model that learns from them writes loose, drifting rhythms (39,053 files left out).

That leaves 117,406 songs and 955M tokens, read from disk on demand (`train_tokens.bin`, 1.9 GB).

**The runs.** The base run takes 60,000 steps of 4 windows of 2,048 tokens (491M tokens) at a learning rate of 3e-4, and finishes at a validation loss of 1.162. The fine-tune continues on the clean songs, which are sequenced pop and rock with a steady beat, at 3e-5 for 10,000 steps and brings it to **1.133**. By ear, the fine-tune is clearly better than the base model. Keep fine-tunes gentle: at 1e-4 the validation loss got worse instead.

**On a Mac.** `train_mem.sh` is written to share an Apple Silicon Mac (it uses about 7.7 GB of GPU memory):
- Ctrl-C or `touch <out>/STOP` saves after the current step; running the script again continues exactly there. It also saves every 10 minutes.
- It pauses after every step (`--throttle 0.25`, ~25% slower; `--throttle 0` for full speed), runs at a lower CPU priority, and caps PyTorch's cached GPU memory.
- It saves and stops by itself before macOS runs out of room: free memory under 8%, swap grown by 6 GB, or under 8 GB free on the internal disk. It restarts in a fresh process (which gives the GPU's memory back) after a minute, and if there is still no room, it checks every 10 minutes and continues by itself once there is.
- If the GPU runs out of memory, the run saves and restarts the same way: on the Apple GPU memory isn't given back after that error, so the next window would fail too.

On other machines, `python train.py` with the same arguments works too (`--help` lists them); on CUDA it trains in bfloat16.

## Generating
```bash
python generate_music.py --max-tokens 4096 --out piece.mid
python generate_music.py --prompt "midi_files/The Beatles/Let It Be.mid" --prompt-tokens 400   # continue an opening
python generate_music.py --time-signature 3/4                       # a waltz
python generate_music.py --instruments piano,bass,drums,melody      # only these instruments
```
`--temperature 1.0` (the default) samples what the model learned; lower settings lock into loops sooner. Sampling follows a few rules that keep the model out of its bad habits (`--no-guard` turns them all off):
- **Loops**: every repeated bar makes the next repeat more likely. Once the last 4 bars (`--max-repeats`) were all near-copies of an earlier bar, sampling switches to `--loop-temperature` (1.25) until a bar comes out different.
- **Silence and drums alone**: each empty bar makes the next one more likely, until a piece can stay silent for good. After 2 bars in a row without a pitched note (`--max-empty-bars`), the next note must be a pitched one.
- **The beat**: notes start on the sixteenth-note grid (`--grid 16`, which follows the beat in x/8; `--grid 0` turns it off), time only moves forward inside a bar, notes can't start past the bar's end, and a piece keeps the time signature it starts with.
- **Endless bars**: a bar with 128 notes (`--max-bar-notes`; 99% of real bars have fewer) must end.
- **Stray instruments**: parts that play fewer than 10 notes in the whole piece are removed afterwards (`--min-part-notes`, 0 keeps them all). Forbidding new instruments while sampling wrecked the pieces instead.

`--device cpu` leaves the GPU to a training run.

## Listening
A MIDI file is a list of notes to play, not audio. `render_video.py` turns it into an MP4 with sound and notes falling onto a keyboard:
```bash
uv pip install pillow pedalboard && uv pip install --no-deps tinysoundfont   # --no-deps skips pyaudio, only needed for live playback
python render_video.py piece.mid                    # -> piece.mp4 (needs ffmpeg: brew install ffmpeg)
python render_video.py piece.mid --out piece.wav    # audio only
```
The free [GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS) SoundFont (32 MB) is downloaded to `soundfonts/` on first use, and each part plays with its own instrument and colour. A SoundFont played straight sounds like a cheap keyboard, so the notes are humanised (a few milliseconds early or late, a little louder or softer), the instruments are spread across the stereo field, everything but drums and bass gets a room reverb, and the mix is compressed and limited with Spotify's [pedalboard](https://github.com/spotify/pedalboard). `--dry` renders without any of that.

To play the `.mid` file directly, use [MuseScore](https://musescore.org), which also shows the score. GarageBand and Logic ignore the instruments stored in a MIDI file and play every track as a piano.

## License
Lakh MIDI is CC BY 4.0.
