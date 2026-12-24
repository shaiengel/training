# Evaluating with Parakeet TDT

Two engines are available for evaluating the [thewh1teagle/parakeet-tdt-0.6b-v3-he](https://huggingface.co/thewh1teagle/parakeet-tdt-0.6b-v3-he) Hebrew ASR model. Both use `evaluate_model.py` and follow the standard engine interface.

## Option 1: Transformers engine (`parakeet_tdt_engine.py`)

Uses Hugging Face Transformers (`AutoModelForTDT`). Requires `transformers>=5.18` (the project pins 4.48.1, so it is passed as an overlay).

Long audio is automatically split into chunks at silence points. Set `PARAKEET_CHUNK_S` (seconds) to fit your GPU:

| GPU VRAM | `PARAKEET_CHUNK_S` | Measured peak memory |
|---|---|---|
| 4 GB | `300` (5 min chunks) | ~2.2 GB |
| 32 GB | `1200` (20 min chunks, the default) | ~3.6 GB |

### Run on a 4 GB GPU (Git Bash)

```bash
PARAKEET_CHUNK_S=300 uv run --with "transformers>=5.18" python evaluate_model.py --engine engines/parakeet_tdt_engine.py --model thewh1teagle/parakeet-tdt-0.6b-v3-he --dataset "C:\portal\model\portal-evaluation-dataset\eval.csv" --device cuda --output "C:\portal\model\results\eval_csv_parakeet-tdt-0.6b-v3-he.csv"
```

### Run on a 4 GB GPU (PowerShell)

```powershell
$env:PARAKEET_CHUNK_S=300; uv run --with "transformers>=5.18" python evaluate_model.py --engine engines/parakeet_tdt_engine.py --model thewh1teagle/parakeet-tdt-0.6b-v3-he --dataset "C:\portal\model\portal-evaluation-dataset\eval.csv" --device cuda --output "C:\portal\model\results\eval_csv_parakeet-tdt-0.6b-v3-he.csv"
```

### Run on a 32 GB GPU (default chunk size)

```bash
uv run --with "transformers>=5.18" python evaluate_model.py --engine engines/parakeet_tdt_engine.py --model thewh1teagle/parakeet-tdt-0.6b-v3-he --dataset "C:\portal\model\portal-evaluation-dataset\eval.csv" --device cuda --output "C:\portal\model\results\eval_csv_parakeet-tdt-0.6b-v3-he.csv"
```

```bash
uv run --with "transformers>=5.18" python evaluate_model.py --engine engines/parakeet_tdt_engine.py --model thewh1teagle/parakeet-tdt-0.6b-v3-he --dataset "/workspace/eval/eval.csv" --device cuda --output "eval_csv_parakeet-tdt-0.6b-v3-he.csv"
```

## Option 2: NeMo engine (`parakeet_nemo_engine.py`)

Uses NVIDIA NeMo with local attention, so arbitrarily long audio (hours) is transcribed in a single pass with no chunking. Memory grows linearly with audio length.

Requires `nemo_toolkit[asr]`. The project's torch must be pinned explicitly to avoid a torchaudio loading conflict.

**Minimum ~6 GB VRAM** (measured 5.2 GB peak on a 13-minute file). Will not fit on a 4 GB GPU.

### Run (Git Bash)

```bash
uv run --with "nemo_toolkit[asr]" --with "torch==2.10.0" --with "torchaudio==2.10.0" --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match python evaluate_model.py --engine engines/parakeet_nemo_engine.py --model thewh1teagle/parakeet-tdt-0.6b-v3-he --dataset "C:\portal\model\portal-evaluation-dataset\eval.csv" --device cuda --output "C:\portal\model\results\eval_csv_parakeet-tdt-0.6b-v3-he-nemo.csv"
```

### Run (PowerShell)

```powershell
uv run --with "nemo_toolkit[asr]" --with "torch==2.10.0" --with "torchaudio==2.10.0" --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match python evaluate_model.py --engine engines/parakeet_nemo_engine.py --model thewh1teagle/parakeet-tdt-0.6b-v3-he --dataset "C:\portal\model\portal-evaluation-dataset\eval.csv" --device cuda --output "C:\portal\model\results\eval_csv_parakeet-tdt-0.6b-v3-he-nemo.csv"
```

```
uv run --with "nemo_toolkit[asr]" python evaluate_model.py --engine engines/parakeet_nemo_engine.py --model thewh1teagle/parakeet-tdt-0.6b-v3-he --dataset "/workspace/eval/eval.csv" --device cuda --output "eval_csv_parakeet-tdt-0.6b-v3-he-nemo.csv"
```

## `--model` parameter

Both engines accept `--model` as:

- A Hugging Face repo id (e.g. `thewh1teagle/parakeet-tdt-0.6b-v3-he`) — the model is downloaded on first run
- A local path to a directory containing the model files
- (NeMo only) A local path to a `.nemo` file

## Which engine to use for long audio

The transformers engine uses **full attention** — every audio frame attends to every other frame. Memory grows quadratically with length, and the model was trained on short segments (seconds to ~1 minute). Giving it 20 minutes in one pass doesn't improve quality; the softmax spreads attention too thin. In practice, 5-minute chunks (`PARAKEET_CHUNK_S=300`) give the same or slightly better WER than 20-minute chunks.

The NeMo engine uses **local attention** (`rel_pos_local_attn`, context window of 256 frames ≈ 10 seconds on each side). Each frame only attends to its neighbors, so memory grows linearly and hours of audio work in a single pass with no chunking. Since speech recognition is inherently local (you don't need context from 10 minutes ago to recognize the current word), there is no quality loss from the limited window.

**Recommendation:** use the NeMo engine for long-form evaluation when you have ≥6 GB VRAM. Use the transformers engine with `PARAKEET_CHUNK_S=300` when NeMo can't be installed (e.g. Windows with 4 GB VRAM).

## Notes

- The first run downloads the model (~2.4 GB for transformers, ~1.2 GB `.nemo` file for NeMo).
- The model outputs Hebrew only — English words appear in Hebrew script, and numbers may appear as words or digits.
- Neither engine modifies `pyproject.toml`. Dependencies are added at runtime via `uv run --with`.
