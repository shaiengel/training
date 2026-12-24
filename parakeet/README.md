# Fine-tuning Parakeet TDT (Hebrew)

Fine-tunes [thewh1teagle/parakeet-tdt-0.6b-v3-he](https://huggingface.co/thewh1teagle/parakeet-tdt-0.6b-v3-he) with NeMo on the dataset in `parakeet_dataset_split`.

This folder has its own `pyproject.toml` (NeMo, torch cu128, Linux only), separate from the repo's main one. Run all commands from inside this folder so `uv` uses it:

```bash
cd parakeet
uv sync
```

Files:
- `prepare_dataset.py` — converts the HF dataset (mp3 bytes) to 16kHz wav files + NeMo manifests
- `train.py` — fine-tunes the model

## Step 1: Prepare the dataset

```bash
uv run python prepare_dataset.py --dataset_dir /workspace/data/parakeet_dataset_split --output_dir /workspace/data/parakeet_nemo
```

Output layout (`train.py` relies on it):

```
parakeet_nemo/
  train/manifest.json
  train/<entry_id>.wav
  test/manifest.json
  test/<entry_id>.wav
```

- Each manifest line is `{"audio_filepath": "<entry_id>.wav", "duration": ..., "text": ...}` — only a file name; NeMo looks for it next to the manifest.
- Samples with empty text (silence samples) are dropped. Pass `--keep_empty_text` to keep them.
- Re-running skips wav files that already exist.
- Text is normalized the way the base model was trained: niqqud and bidi marks are stripped, geresh/gershayim become `'`/`"`. Punctuation is kept, since the base model outputs punctuation.

## Step 2: Train

```bash
uv run python train.py --dataset_dir /workspace/data/parakeet_nemo --output_model_name parakeet-he-ft --run_name parakeet-he-ft --learning_rate 2e-5 --per_device_train_batch_size 16 --gradient_accumulation_steps 2 --logging_steps 10 --eval_steps 500 --save_steps 500 --max_checkpoints_to_keep 3
```

The base model (`--base_model`, default `thewh1teagle/parakeet-tdt-0.6b-v3-he`) can be a HF repo id, a local `.nemo` file, or a directory containing one.

Output: `parakeet-he-ft/checkpoints/parakeet-he-ft.nemo` (best by `val_loss`, or `val_wer` with `--predict_wer`) plus the lightning checkpoints. Nothing is pushed to the Hugging Face Hub.

### Parameters

- **`--dataset_dir`** — Output dir of `prepare_dataset.py`.
- **`--output_model_name`** — Output directory and `.nemo` file name.
- **`--run_name`** — W&B run name. If not set, only TensorBoard is used. The W&B project is taken from `WANDB_PROJECT`.
- **`--learning_rate`** — Peak learning rate (default `2e-5`). The base model card recommends ~1e-5 to 3e-5.
- **`--warmup_ratio`** — Fraction of steps for warmup (default `0.1`).
- **`--warmup_steps`** — Number of warmup steps. Overrides `--warmup_ratio` when set.
- **`--lr_scheduler_type`** — `cosine` (default): warmup, then cosine decay to `1e-6`. `constant_with_warmup`: warmup, then constant LR.
- **`--num_train_epochs`** / **`--max_steps`** — Training length (default 5 epochs). `--max_steps` overrides epochs.
- **`--per_device_train_batch_size`** / **`--gradient_accumulation_steps`** — Effective batch = batch × accumulation × number of GPUs (default 16 × 2). On out-of-memory, halve the batch and double the accumulation.
- **`--max_grad_norm`** — Gradient clipping norm (default `1.0`, same as the HF Trainer default used by `train-whisper.py`). `0` disables clipping.
- **`--logging_steps`**, **`--eval_steps`**, **`--save_steps`** — All in optimizer steps. Keep `save_steps` a multiple of `eval_steps`, since checkpoints are ranked by the latest eval metric.
- **`--predict_wer`** — Decode the eval set at every evaluation and pick the best checkpoints by `val_wer`. Off by default: evaluation computes only `val_loss` (no decoding, much faster) and checkpoints are ranked by it.
- **`--max_checkpoints_to_keep`** — Keep the N best checkpoints (by `val_loss`, or `val_wer` with `--predict_wer`).

All GPUs on the machine are used, with bf16 mixed precision.

There is no language setting: Parakeet TDT has no language token/prompt, and this base model is Hebrew-only.

With `--predict_wer`, validation runs with the CUDA graph decoder disabled. With it on, in-training validation decodes with stale weights and outputs empty text (per the base model card), which would break `val_wer` and checkpoint selection.

The model card suggests ~600 s of audio per optimizer step. Clips average ~22 s, so the default 16 × 2 = 32 clips per GPU is ~700 s.

## Optional: Learning rate search

```bash
for LR in 5e-5 3e-5 2e-5 1e-5; do
  uv run python train.py --dataset_dir /workspace/data/parakeet_nemo --output_model_name lr-$LR --run_name lr-$LR \
      --learning_rate $LR --max_steps 500 --warmup_ratio 0.1 --logging_steps 5 --eval_steps 100 --save_steps 100000
done
```

## Step 3: Evaluate

From the repo root, the existing NeMo engine accepts a local `.nemo` file:

```bash
uv run --with "nemo_toolkit[asr]" python evaluate_model.py --engine engines/parakeet_nemo_engine.py --model parakeet/parakeet-he-ft/checkpoints/parakeet-he-ft.nemo --dataset /workspace/eval/eval.csv --device cuda --output eval_parakeet_finetuned.csv
```
