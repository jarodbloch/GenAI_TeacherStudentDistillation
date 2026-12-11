"""SFT one student on one condition's traces (TRL), then save a vLLM-loadable checkpoint.

    python -m src.train_sft --condition long --student 0.5b --seed 0
    python -m src.train_sft --condition long --student 0.5b --seed 0 --max-steps 5   # smoke

Data: $DISTILL_OUT/sft/<condition>.jsonl (from src.filter_traces), TRL conversational
prompt-completion format -> loss on completion (assistant) tokens only, like
LLaMA-Factory's default (train_on_prompt: false).
Hyperparameters: configs/baseline.yaml `sft` (identical for every condition).
Output: $DISTILL_OUT/ckpts/<student>_<condition>_seed<k>/ (bf16 weights + tokenizer);
metrics: results/train/<student>_<condition>_seed<k>.json

Resumable, so training fits in short (e.g. 2 h) Slurm jobs: a full checkpoint (weights,
optimizer, scheduler, RNG, data position) goes to $DISTILL_OUT/trainer_tmp/<run>/ every
$SAVE_EVERY_MIN minutes (default 30) and once more when the Slurm job is within
$SAVE_MARGIN_MIN minutes (default 10) of its time limit. Re-running the same command resumes
from the newest complete checkpoint (HF Trainer restores the exact data order). When training
finishes, the final model is saved, a TRAINING_DONE marker is written and trainer_tmp/<run>/ is
deleted; re-running after that exits immediately (so extra chained jobs are harmless).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from src.utils import ComputeTimer, gpu_name, load_config, output_root, read_jsonl, write_json

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DONE_MARKER = "TRAINING_DONE"


def last_good_checkpoint(tmp_dir: Path) -> Path | None:
    """Newest checkpoint-<step> dir that was written completely (a job killed mid-save leaves
    a partial one). trainer_state.json is written last by HF Trainer's _save_checkpoint."""
    ckpts = []
    for d in tmp_dir.glob("checkpoint-*"):
        try:
            ckpts.append((int(d.name.split("-")[-1]), d))
        except ValueError:
            continue
    for _, d in sorted(ckpts, reverse=True):
        has_weights = any(d.glob("*.safetensors")) or (d / "pytorch_model.bin").exists()
        if has_weights and (d / "trainer_state.json").exists() and (d / "optimizer.pt").exists():
            return d
    return None


def slurm_end_time() -> float | None:
    """Epoch seconds at which this Slurm job hits its time limit, or None outside Slurm."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    if os.environ.get("SLURM_JOB_END_TIME", "").isdigit():  # set by newer Slurm versions
        return float(os.environ["SLURM_JOB_END_TIME"])
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        return datetime.fromisoformat(out).timestamp()
    except Exception as e:  # never fail training over this; periodic saves still happen
        print(f"[train_sft] could not read job end time ({e}); periodic saves only", flush=True)
        return None


def _version_safe(config_cls, kwargs: dict, warmup_ratio: float) -> dict:
    """Map our settings onto whatever this TRL/transformers version accepts.

    transformers>=5 folded `warmup_ratio` into `warmup_steps` (a float < 1 is a ratio);
    older TRL calls `max_length` `max_seq_length`. Anything else unknown is an error,
    so a silently ignored hyperparameter can't slip through.
    """
    import dataclasses

    fields = {f.name for f in dataclasses.fields(config_cls)}
    kwargs = dict(kwargs)
    if "warmup_ratio" in fields:
        kwargs["warmup_ratio"] = warmup_ratio
    else:
        kwargs["warmup_steps"] = warmup_ratio
    if "max_length" not in fields and "max_seq_length" in fields:
        kwargs["max_seq_length"] = kwargs.pop("max_length")
    unknown = set(kwargs) - fields
    if unknown:
        raise TypeError(f"{config_cls.__name__} does not accept {sorted(unknown)}; check TRL version")
    return kwargs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, help="long|short|small (short == large)")
    ap.add_argument("--student", required=True, help="key in config students, e.g. 0.5b")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test only")
    ap.add_argument("--data", default=None, help="override path to the sft jsonl")
    ap.add_argument("--tag", default=None,
                    help="method tag in the run name, no underscores (e.g. sub2k -> 0.5b_sub2k_long_seed0)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    hp = cfg["sft"]
    root = output_root(cfg)
    if args.tag and "_" in args.tag:
        ap.error("--tag must not contain underscores (src.results parses run names)")
    run = f"{args.student}_{args.tag + '_' if args.tag else ''}{args.condition}_seed{args.seed}"
    out_dir = root / "ckpts" / run
    tmp_dir = root / "trainer_tmp" / run
    if (out_dir / DONE_MARKER).exists():
        print(f"[train_sft] {run} already finished ({out_dir}); nothing to do", flush=True)
        return 0

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    model_id = cfg["students"][args.student]
    data_path = Path(args.data) if args.data else root / "sft" / f"{args.condition}.jsonl"
    rows = read_jsonl(data_path)
    if not rows:
        raise FileNotFoundError(f"{data_path} missing or empty; run `python -m src.filter_traces`")
    ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])

    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_id)
    # fp32 master weights + bf16 autocast: pure-bf16 AdamW loses lr=1e-5 updates.
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32,
                                                 attn_implementation="sdpa")

    peft_config = None
    if not hp["full_finetune"]:
        from peft import LoraConfig

        lo = hp["lora"]
        peft_config = LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                                 target_modules=lo["target_modules"], task_type="CAUSAL_LM")

    kwargs = dict(
        output_dir=str(tmp_dir),
        num_train_epochs=hp["epochs"],
        max_steps=args.max_steps,
        learning_rate=float(hp["learning_rate"]),
        lr_scheduler_type=hp["lr_scheduler"],
        per_device_train_batch_size=hp["per_device_batch_size"],
        gradient_accumulation_steps=hp["grad_accum"],
        gradient_checkpointing=hp["gradient_checkpointing"],
        bf16=cuda,
        max_length=cfg["filter"]["max_seq_len"],
        completion_only_loss=True,
        packing=False,
        logging_steps=10,
        save_strategy="no",    # checkpoints come from SaveOnTime below (time-based, not steps)
        save_total_limit=2,    # keep one older complete checkpoint in case the newest is partial
        report_to="wandb" if os.environ.get("WANDB_PROJECT") else "none",
        run_name=run,          # e.g. 0.5b_long_seed0
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=2,
    )
    if hp.get("use_liger"):  # fused linear+CE: never materializes the 16k x 152k logits (small GPUs)
        kwargs["use_liger_kernel"] = True
    targs = SFTConfig(**_version_safe(SFTConfig, kwargs, warmup_ratio=float(hp["warmup_ratio"])))

    every = float(os.environ.get("SAVE_EVERY_MIN", "30")) * 60
    margin = float(os.environ.get("SAVE_MARGIN_MIN", "10")) * 60
    end = slurm_end_time()

    class SaveOnTime(TrainerCallback):
        """Checkpoint every `every` seconds, and once when the job is near its time limit."""
        def __init__(self):
            self.last = time.time()
            self.final_done = False

        def on_step_end(self, args, state, control, **kwargs):
            now = time.time()
            near_end = end is not None and end - now < margin and not self.final_done
            if now - self.last >= every or near_end:
                control.should_save = True
                self.last = now
                if near_end:
                    self.final_done = True
                    print(f"[train_sft] job ends in {(end - now) / 60:.1f} min: checkpoint at "
                          f"step {state.global_step}", flush=True)
            return control

    resume = last_good_checkpoint(tmp_dir)
    print(f"[train_sft] {run}: " + (f"resuming from {resume}" if resume else "starting fresh")
          + (f"; job ends {datetime.fromtimestamp(end).isoformat()}" if end else ""), flush=True)

    with ComputeTimer(f"train_{run}", notes=f"{model_id} n={len(ds)}"
                      + (f" resume={resume.name}" if resume else "")) as timer:
        trainer = SFTTrainer(model=model, args=targs, train_dataset=ds,
                             processing_class=tok, peft_config=peft_config,
                             callbacks=[SaveOnTime()])
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)

        model = trainer.model
        if peft_config is not None:
            model = model.merge_and_unload()  # vLLM loads a plain checkpoint
        model = model.to(torch.bfloat16)
        model.config.use_cache = True
        model.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)

    write_json({
        "run": run, "student": model_id, "condition": args.condition, "seed": args.seed,
        "n_examples": len(ds), "train_loss": result.training_loss,
        "steps": result.global_step, "hours_last_session": round(timer.seconds / 3600, 3),
        "resumed_from": resume.name if resume else None,
        "gpu": gpu_name(), "hparams": hp, "data": str(data_path), "checkpoint": str(out_dir),
    }, RESULTS_DIR / "train" / f"{run}.json")
    (out_dir / DONE_MARKER).write_text(datetime.now().isoformat() + "\n")  # written last
    shutil.rmtree(tmp_dir, ignore_errors=True)  # checkpoints are large; the model is saved
    print(f"[train_sft] saved {out_dir}  loss={result.training_loss:.4f}  "
          f"{timer.seconds / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
