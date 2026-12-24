"""
Fine-tune a Parakeet TDT (NeMo) model on a dataset created by prepare_dataset.py.

Expects this layout under --dataset_dir:
    train/manifest.json + train/*.wav
    test/manifest.json  + test/*.wav

Outputs (under --output_model_name):
    checkpoints/<output_model_name>.nemo   best model by val_wer
    checkpoints/*.ckpt                     lightning checkpoints

Everything stays local; nothing is pushed to the Hugging Face Hub.

Usage (from the parakeet folder):
    uv run python train.py --dataset_dir /workspace/data/parakeet_nemo --output_model_name parakeet-he-ft
"""

import argparse
import glob
import os
import types

import lightning.pytorch as pl
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from nemo.collections.asr.models import ASRModel
from nemo.utils.exp_manager import exp_manager
from omegaconf import OmegaConf, open_dict

SAMPLING_RATE = 16000
MANIFEST_NAME = "manifest.json"
# NeMo scheduler names. WarmupPolicy keeps the LR constant after warmup.
LR_SCHEDULERS = {"cosine": "CosineAnnealing", "constant_with_warmup": "WarmupPolicy"}


def resolve_nemo_file(base_model: str) -> str:
    """Accepts a .nemo file, a local directory containing one, or a HF repo id."""
    if os.path.isfile(base_model):
        return base_model
    if os.path.isdir(base_model):
        nemo_files = glob.glob(os.path.join(base_model, "*.nemo"))
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo file found in {base_model}")
        return nemo_files[0]
    nemo_files = [f for f in list_repo_files(base_model) if f.endswith(".nemo")]
    if not nemo_files:
        raise FileNotFoundError(f"No .nemo file found in HF repo {base_model}")
    return hf_hub_download(base_model, nemo_files[0])


def loss_only_validation_pass(self, batch, batch_idx, dataloader_idx=0):
    """Validation that computes only the loss (no decoding), used when --predict_wer is not set."""
    signal, signal_len, transcript, transcript_len = batch
    encoded, encoded_len = self.forward(input_signal=signal, input_signal_length=signal_len)
    decoded, target_len, _ = self.decoder(targets=transcript, target_length=transcript_len)
    if self.joint.fuse_loss_wer:
        loss_value, _, _, _ = self.joint(
            encoder_outputs=encoded,
            decoder_outputs=decoded,
            encoder_lengths=encoded_len,
            transcripts=transcript,
            transcript_lengths=target_len,
            compute_wer=False,
        )
    else:
        loss_value, _ = self._compute_losses(
            encoded=encoded, decoder=decoded, transcript=transcript, encoded_len=encoded_len, target_length=target_len
        )
    return {"val_loss": loss_value}


def loss_only_validation_epoch_end(self, outputs, dataloader_idx=0):
    val_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
    return {"val_loss": val_loss, "log": {"val_loss": val_loss}}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a Parakeet TDT model with NeMo")
    parser.add_argument("--dataset_dir", required=True, help="Output dir of prepare_dataset.py")
    parser.add_argument(
        "--base_model",
        default="thewh1teagle/parakeet-tdt-0.6b-v3-he",
        help="HF repo id, local .nemo file, or directory containing a .nemo file",
    )
    parser.add_argument("--output_model_name", required=True, help="Output directory and name of the .nemo file")
    parser.add_argument("--run_name", help="Run name to report to W&B. If not set, W&B is not used.")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Peak learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Fraction of steps for LR warmup")
    parser.add_argument(
        "--warmup_steps", type=int, default=None, help="Number of warmup steps - overrides warmup_ratio"
    )
    parser.add_argument(
        "--lr_scheduler_type",
        choices=list(LR_SCHEDULERS),
        default="cosine",
        help="cosine: warmup then cosine decay to 1e-6. constant_with_warmup: warmup then constant LR.",
    )
    parser.add_argument("--num_train_epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument(
        "--max_steps", type=int, default=-1, help="How many steps to train for - overrides num_train_epochs"
    )
    parser.add_argument("--per_device_train_batch_size", type=int, default=16, help="Per-device train batch size")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16, help="Per-device eval batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm, 0 to disable")
    parser.add_argument("--logging_steps", type=int, default=10, help="Log every N optimizer steps")
    parser.add_argument("--eval_steps", type=int, default=500, help="Evaluate every N optimizer steps")
    parser.add_argument(
        "--save_steps", type=int, default=500, help="Save a checkpoint every N optimizer steps (multiple of eval_steps)"
    )
    parser.add_argument(
        "--predict_wer",
        action="store_true",
        help="Decode during evaluation and use val_wer as the metric for best model (slow). Default: val_loss.",
    )
    parser.add_argument("--max_checkpoints_to_keep", type=int, default=3, help="Keep the N best checkpoints")
    parser.add_argument("--max_duration", type=float, default=30.0, help="Drop training clips longer than this (s)")
    parser.add_argument("--num_workers", type=int, default=8, help="Dataloader workers per GPU")
    return parser.parse_args()


def main():
    args = parse_args()

    trainer = pl.Trainer(
        devices=-1,
        accelerator="gpu",
        strategy="auto",
        max_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        accumulate_grad_batches=args.gradient_accumulation_steps,
        gradient_clip_val=args.max_grad_norm,
        precision="bf16-mixed",
        log_every_n_steps=args.logging_steps,
        # val_check_interval counts batches, not optimizer steps
        val_check_interval=args.eval_steps * args.gradient_accumulation_steps,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        sync_batchnorm=True,
        enable_checkpointing=False,  # provided by exp_manager
        logger=False,  # provided by exp_manager
        benchmark=False,
    )

    exp_manager(
        trainer,
        {
            "explicit_log_dir": args.output_model_name,
            "name": args.output_model_name,
            "create_tensorboard_logger": True,
            "create_wandb_logger": args.run_name is not None,
            # project is taken from the WANDB_PROJECT env var
            "wandb_logger_kwargs": {"name": args.run_name},
            "checkpoint_callback_params": {
                "monitor": "val_wer" if args.predict_wer else "val_loss",
                "mode": "min",
                "save_top_k": args.max_checkpoints_to_keep,
                "every_n_train_steps": args.save_steps,
                "every_n_epochs": None,
                "always_save_nemo": True,
                "save_best_model": True,
            },
        },
    )

    nemo_file = resolve_nemo_file(args.base_model)
    print(f"Loading base model: {nemo_file}")
    model = ASRModel.restore_from(nemo_file)
    model.set_trainer(trainer)

    # With the CUDA graph decoder, in-training validation decodes with stale weights and outputs empty text,
    # which breaks val_wer (and checkpoint selection). See the base model card.
    decoding_cfg = model.cfg.decoding
    with open_dict(decoding_cfg):
        decoding_cfg.greedy.use_cuda_graph_decoder = False
    model.change_decoding_strategy(decoding_cfg)

    if not args.predict_wer:
        # NeMo always decodes for val_wer during validation; replace it with a loss-only validation
        model.compute_eval_loss = True
        model.validation_pass = types.MethodType(loss_only_validation_pass, model)
        model.multi_validation_epoch_end = types.MethodType(loss_only_validation_epoch_end, model)

    # The base model is already Hebrew, so its tokenizer, decoder and spec augment are kept as-is.
    model.setup_training_data(
        OmegaConf.create(
            {
                "manifest_filepath": os.path.join(args.dataset_dir, "train", MANIFEST_NAME),
                "sample_rate": SAMPLING_RATE,
                "batch_size": args.per_device_train_batch_size,
                "shuffle": True,
                "num_workers": args.num_workers,
                "pin_memory": True,
                "max_duration": args.max_duration,
                "min_duration": 0.1,
            }
        )
    )
    model.setup_multiple_validation_data(
        OmegaConf.create(
            {
                "manifest_filepath": os.path.join(args.dataset_dir, "test", MANIFEST_NAME),
                "sample_rate": SAMPLING_RATE,
                "batch_size": args.per_device_eval_batch_size,
                "shuffle": False,
                "use_start_end_token": False,
                "num_workers": args.num_workers,
                "pin_memory": True,
            }
        )
    )
    model.setup_optimization(
        OmegaConf.create(
            {
                "name": "adamw",
                "lr": args.learning_rate,
                "betas": [0.9, 0.98],
                "weight_decay": 1e-3,
                "sched": {
                    "name": LR_SCHEDULERS[args.lr_scheduler_type],
                    # NeMo rejects both being set
                    "warmup_steps": args.warmup_steps,
                    "warmup_ratio": args.warmup_ratio if args.warmup_steps is None else None,
                    "min_lr": 1e-6,
                },
            }
        )
    )

    trainer.fit(model)
    print(f"Best model: {os.path.join(args.output_model_name, 'checkpoints', args.output_model_name + '.nemo')}")


if __name__ == "__main__":
    main()
