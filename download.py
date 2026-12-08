"""Download the Lakh MIDI dataset (https://colinraffel.com/projects/lmd/, CC BY 4.0).

    python download.py                                         # the "clean" subset into midi_files/
    python download.py --source lakh-full --out midi_files_full

Sources:
  lakh      (default) the "clean" Lakh MIDI subset: ~17,000 pop/rock songs written in a
            sequencer, so notes sit on a steady beat. Filed as Artist/Title.mid.
  lakh-full all 178,561 Lakh MIDI files (1.8 GB), named by their MD5 hash, plus
            md5_to_paths.json, which lists the artist/title paths each file was found under
            (prepare_full.py uses it to keep the validation songs out of training).
"""
import argparse
import io
import os
import tarfile

import requests
from tqdm import tqdm

LAKH_URL = "http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz"
LAKH_FULL_URL = "http://hog.ee.columbia.edu/craffel/lmd/lmd_full.tar.gz"
LAKH_PATHS_URL = "http://hog.ee.columbia.edu/craffel/lmd/md5_to_paths.json"


def download_archive(url, desc):
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    buffer = io.BytesIO()
    total = int(response.headers.get("content-length", 0))
    with tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar:
        for chunk in response.iter_content(chunk_size=1 << 20):
            buffer.write(chunk)
            bar.update(len(chunk))
    buffer.seek(0)
    return buffer


def download_lakh(out_dir):
    count = 0
    with tarfile.open(fileobj=download_archive(LAKH_URL, "Lakh MIDI"), mode="r:gz") as archive:
        for member in archive:
            if not (member.isfile() and member.name.lower().endswith(".mid")):
                continue
            # clean_midi/<Artist>/<Song>.mid -> midi_files/<Artist>/<Song>.mid
            relative = os.path.normpath(os.path.relpath(member.name, "clean_midi"))
            if relative.startswith("..") or os.path.isabs(relative):
                continue
            path = os.path.join(out_dir, relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(archive.extractfile(member).read())
            count += 1
    print(f"Extracted {count} MIDI files to {out_dir}/")


def download_to_file(url, path, desc):
    """Stream a large file to disk (the full Lakh archive is 1.8 GB, too much to hold in memory)."""
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar:
        for chunk in response.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            bar.update(len(chunk))


def download_lakh_full(out_dir):
    archive_path = os.path.join(out_dir, "lmd_full.tar.gz")
    download_to_file(LAKH_FULL_URL, archive_path, "Lakh MIDI (full)")
    download_to_file(LAKH_PATHS_URL, os.path.join(out_dir, "md5_to_paths.json"), "md5_to_paths.json")
    count = 0
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            if not (member.isfile() and member.name.lower().endswith(".mid")):
                continue
            # lmd_full/0/0a1b....mid -> <out>/0/0a1b....mid
            relative = os.path.normpath(os.path.relpath(member.name, "lmd_full"))
            if relative.startswith("..") or os.path.isabs(relative):
                continue
            path = os.path.join(out_dir, relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(archive.extractfile(member).read())
            count += 1
    os.remove(archive_path)
    print(f"Extracted {count} MIDI files to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["lakh", "lakh-full"], default="lakh")
    parser.add_argument("--out", default="midi_files")
    args = parser.parse_args()

    if os.path.isdir(args.out) and os.listdir(args.out):
        print(f"Note: {args.out}/ is not empty; preparation.py will use everything in it.")
    os.makedirs(args.out, exist_ok=True)
    if args.source == "lakh":
        download_lakh(args.out)
    else:
        download_lakh_full(args.out)
