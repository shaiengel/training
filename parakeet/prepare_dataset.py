"""
Convert the HF dataset (audio stored as mp3 bytes) into what NeMo expects:
16kHz mono wav files + one JSON-lines manifest per split.

Output layout (train.py relies on it, only --dataset_dir is passed to it):
    <output_dir>/train/manifest.json
    <output_dir>/train/<entry_id>.wav
    <output_dir>/test/manifest.json
    <output_dir>/test/<entry_id>.wav

Each manifest line is {"audio_filepath": "<entry_id>.wav", "duration": ..., "text": ...}.
The file name has no directory; NeMo resolves it relative to the manifest's folder.

Re-running skips wav files that already exist.

Usage (from the parakeet folder):
    uv run python prepare_dataset.py --dataset_dir /workspace/data/parakeet_dataset_split \
        --output_dir /workspace/data/parakeet_nemo
"""

import argparse
import io
import json
import os
import re

import librosa
import soundfile as sf
from datasets import Audio, load_from_disk

SAMPLING_RATE = 16000
MANIFEST_NAME = "manifest.json"

# Same normalization the base model was trained with (see its model card):
# strip niqqud/cantillation and bidi control marks, geresh/gershayim -> ASCII quotes.
NIQQUD_RE = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")
BIDI_RE = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069\u061c]")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text):
    text = NIQQUD_RE.sub("", text)
    text = BIDI_RE.sub("", text)
    text = text.replace("\u05f3", "'").replace("\u05f4", '"')
    return WHITESPACE_RE.sub(" ", text).strip()


def convert_entry(entry, idx, split_dir):
    file_name = f"{entry['metadata']['entry_id'] or f'{idx:08d}'}.wav"
    wav_path = os.path.join(split_dir, file_name)
    if os.path.exists(wav_path):
        duration = sf.info(wav_path).duration
    else:
        audio, _ = librosa.load(io.BytesIO(entry["audio"]["bytes"]), sr=SAMPLING_RATE, mono=True)
        tmp_path = wav_path + ".tmp"
        sf.write(tmp_path, audio, SAMPLING_RATE, subtype="PCM_16", format="WAV")
        os.replace(tmp_path, wav_path)
        duration = len(audio) / SAMPLING_RATE
    return {"audio_filepath": file_name, "duration": duration}


def main():
    parser = argparse.ArgumentParser(description="Convert HF dataset to NeMo wav files + manifests")
    parser.add_argument("--dataset_dir", required=True, help="Path to the HF dataset saved with save_to_disk")
    parser.add_argument("--output_dir", required=True, help="Where to write wavs and manifests")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--num_proc", type=int, default=os.cpu_count())
    parser.add_argument(
        "--keep_empty_text",
        action="store_true",
        help="Keep samples with empty text (silence samples). Dropped by default.",
    )
    args = parser.parse_args()

    ds = load_from_disk(args.dataset_dir)

    for split in args.splits:
        split_ds = ds[split].cast_column("audio", Audio(decode=False))
        if not args.keep_empty_text:
            before = len(split_ds)
            split_ds = split_ds.filter(lambda t: t.strip() != "", input_columns="text", num_proc=args.num_proc)
            print(f"[{split}] dropped {before - len(split_ds)} samples with empty text")

        split_dir = os.path.abspath(os.path.join(args.output_dir, split))
        os.makedirs(split_dir, exist_ok=True)

        converted = split_ds.map(
            convert_entry,
            with_indices=True,
            fn_kwargs={"split_dir": split_dir},
            remove_columns=["audio"],
            num_proc=args.num_proc,
            desc=f"Converting {split}",
        )

        manifest_path = os.path.join(split_dir, MANIFEST_NAME)
        total_seconds = 0.0
        with open(manifest_path, "w", encoding="utf-8") as f:
            for row in converted:
                total_seconds += row["duration"]
                line = {
                    "audio_filepath": row["audio_filepath"],
                    "duration": row["duration"],
                    "text": normalize_text(row["text"]),
                }
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"[{split}] {len(converted)} samples, {total_seconds / 3600:.1f} hours -> {manifest_path}")


if __name__ == "__main__":
    main()
