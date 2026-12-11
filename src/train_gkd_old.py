from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from src.utils import load_config, output_root
from datasets import Dataset
from transformers import AutoTokenizer
from src.utils import read_jsonl  
import torch
import torch.utils.checkpoint
from trl.experimental.gkd import GKDTrainer
import os

from transformers import AutoModelForCausalLM

try:                                    
    from trl.experimental.gkd import GKDConfig, GKDTrainer
except ImportError:                     
    from trl import GKDConfig, GKDTrainer

from src.utils import ComputeTimer, gpu_name, write_json  

#SETUP: AI WRITTEN
# ChatML markers (shared by Qwen2.5 and Qwen3)
USER_TAG = "<|im_start|>user\n"
TURN_END = "<|im_end|>\n<|im_start|>assistant\n"

@dataclasses.dataclass(frozen=True)
class RunSpec:
    """Everything about a run that follows from the CLI + config, before any model is loaded."""
    run: str                    # e.g. 0.5b_gkd-l1-b0.5-sub2000_short_seed0
    method_tag: str             # e.g. gkd-l1-b0.5-sub2000
    condition: str
    student: str                # config key, e.g. "0.5b"
    seed: int
    student_id: str             # HF id of the base student (its tokenizer is always used)
    student_init: str           # weights to start from: base id, SFT ckpt dir, or --init-ckpt
    teacher_id: str
    teacher_thinking: bool
    teacher_8bit: bool
    use_vllm: bool
    data_path: Path
    out_dir: Path
    lmbda: float
    beta: float
    temperature: float
    max_new_tokens: int
    lr: float
    epochs: int
    max_steps: int
    per_device_batch: int
    grad_accum: int
    limit: int | None
    loss_chunk: int


def _fmt_num(x: float) -> str:
    """1.0 -> '1', 0.5 -> '0.5' (so run names read gkd-l1-b0.5)."""
    return f"{x:g}"

def build_parser() -> argparse.ArgumentParser:
    """Same flags and defaults as src/ref_train_gkd.py (filled in: this part is mechanical)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, help="long|short|small|mix_long|mix_large")
    ap.add_argument("--student", required=True, help="key in config students, e.g. 0.5b")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lmbda", type=float, default=0.5, help="on-policy fraction")
    ap.add_argument("--beta", type=float, default=0.5, help="JSD interpolation")
    ap.add_argument("--temperature", type=float, default=1.0, help="student sampling temperature")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--teacher", default=None, help="teacher config key or HF id (default: --condition)")
    ap.add_argument("--teacher-thinking", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--teacher-8bit", action="store_true")
    ap.add_argument("--init-sft", action="store_true", help="start from this condition's SFT checkpoint")
    ap.add_argument("--init-ckpt", default=None, help="start from this checkpoint (wins over --init-sft)")
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--lr", type=float, default=None, help="default: config sft.learning_rate")
    ap.add_argument("--epochs", type=int, default=1)   # NB: the real runs passed --epochs 2
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--data", default=None, help="default: <output_root>/sft/<condition>.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N problems")
    ap.add_argument("--tag", default=None, help="appended to the method tag; no underscores")
    ap.add_argument("--per-device-batch", type=int, default=4, help="also the generation batch size")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--loss-chunk", type=int, default=1024, help="completion tokens per JSD chunk")
    return ap


def resolve_run(args: argparse.Namespace, cfg: dict) -> RunSpec:
    """CLI args + config -> RunSpec. Raises ValueError on bad input, FileNotFoundError if
    --init-sft points at a checkpoint that does not exist."""
    # 1. validate
    if args.tag and "_" in args.tag:
        raise ValueError("--tag must not contain underscores (src.results parses run names)")
    if args.condition == "long" and not args.teacher:
        raise ValueError("the long (thinking) teacher cannot score non-thinking student "
                         "completions; use short|small")

    # 2. teacher: config key (default: the condition), or a raw HF id via --teacher
    teacher_key = args.teacher or args.condition
    if teacher_key in cfg["teachers"]:
        teacher_id = cfg["teachers"][teacher_key]["model"]
        teacher_thinking = (args.teacher_thinking if args.teacher_thinking is not None
                            else bool(cfg["teachers"][teacher_key]["thinking"]))
    elif args.teacher is not None:
        teacher_id = args.teacher
        teacher_thinking = bool(args.teacher_thinking)
    else:
        raise ValueError(f"--condition {args.condition!r} is not in cfg['teachers']; "
                         f"pass --teacher <short|small|hf_id>")

    # 3. student: tokenizer always from the base id; weights from --init-ckpt > --init-sft > base
    root = output_root(cfg)
    student_id = cfg["students"][args.student]
    if args.init_ckpt:
        student_init = args.init_ckpt
    elif args.init_sft:
        student_init = str(root / "ckpts" / f"{args.student}_{args.condition}_seed{args.seed}")
        if not Path(student_init).exists():
            raise FileNotFoundError(f"--init-sft checkpoint not found at {student_init}")
    else:
        student_init = student_id

    # 4. names and paths
    method_tag = f"gkd-l{_fmt_num(args.lmbda)}-b{_fmt_num(args.beta)}" + (f"-{args.tag}" if args.tag else "")
    run = f"{args.student}_{method_tag}_{args.condition}_seed{args.seed}"
    data_path = Path(args.data) if args.data else root / "sft" / f"{args.condition}.jsonl"
    lr = args.lr if args.lr is not None else float(cfg["sft"]["learning_rate"])

    # 5. everything in one frozen object
    return RunSpec(
        run=run, method_tag=method_tag, condition=args.condition, student=args.student,
        seed=args.seed, student_id=student_id, student_init=student_init,
        teacher_id=teacher_id, teacher_thinking=teacher_thinking,
        teacher_8bit=args.teacher_8bit, use_vllm=args.use_vllm,
        data_path=data_path, out_dir=root / "ckpts" / run,
        lmbda=args.lmbda, beta=args.beta, temperature=args.temperature,
        max_new_tokens=args.max_new_tokens, lr=lr, epochs=args.epochs,
        max_steps=args.max_steps, per_device_batch=args.per_device_batch,
        grad_accum=args.grad_accum, limit=args.limit, loss_chunk=args.loss_chunk,
    )

#args used dfor the actual runs 
REAL_ARGS = ["--student", "0.5b", "--seed", "0", "--lmbda", "1", "--beta", "0.5",
             "--tag", "sub2000", "--limit", "2000", "--epochs", "2"]


# ids below this are the shared Qwen2.5/Qwen3 BPE vocabulary
QWEN_BASE_VOCAB_SIZE = 151643  



#HUMAN CODE STARTS


def load_tokenizers(spec: RunSpec):
    student_tok = AutoTokenizer.from_pretrained(spec.student_id)
    teacher_tok = AutoTokenizer.from_pretrained(spec.teacher_id)
    if student_tok.pad_token is None: student_tok.pad_token = student_tok.eos_token
    if teacher_tok.pad_token is None: teacher_tok.pad_token = teacher_tok.eos_token
    return student_tok, teacher_tok



def check_tokenizer_compat(student_tok, teacher_tok) -> None:
    student_vocab = student_tok.get_vocab()  
    teacher_vocab = teacher_tok.get_vocab()
    mismatches = []
    for tok, idx in student_vocab.items():
        #dw about special tokens
        if idx >= QWEN_BASE_VOCAB_SIZE:      
            continue
        if teacher_vocab.get(tok) != idx:     
            mismatches.append(tok)
    if mismatches:
        raise ValueError(
            f"Teacher and student base vocabularies differ on {len(mismatches)} tokens "
        )


def load_dataset(spec: RunSpec) -> Dataset:
    rows = read_jsonl(spec.data_path)
    if not rows:
        raise FileNotFoundError(f"data path missing or empty")
    if spec.limit:
        rows = rows[:spec.limit]
    return Dataset.from_list([{"messages": r["prompt"] + r["completion"]} for r in rows])
    


def user_content_from_chatml(prompt_text: str) -> str:
    start = prompt_text.rfind(USER_TAG)
    if start == -1: raise ValueError("invalid prompt")
    body = prompt_text[start + len(USER_TAG):]
    end = body.rfind(TURN_END)
    if end == -1: raise ValueError("invalid prompt")
    return body[:end] 


class TeacherPrompter:

    def __init__(self, teacher_tok, thinking: bool):
        self.teacher_tok = teacher_tok
        self.thinking = thinking
        self._cache: dict[str, list[int]] = {}

    def prompt_ids(self, user_content: str) -> list[int]:
        if self._cache.get(user_content):
            return self._cache.get(user_content)
        text = self.teacher_tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.thinking,
        )
        ids = self.teacher_tok(text, add_special_tokens=False)["input_ids"]
        self._cache[user_content] = ids = ids
        return ids
    
def build_teacher_batch(input_ids: torch.Tensor, labels: torch.Tensor,
                        student_tok, teacher_tok, prompter: TeacherPrompter):
    device = input_ids.device
    pad_id = teacher_tok.pad_token_id if teacher_tok.pad_token_id is not None else teacher_tok.eos_token_id
    seqs, labs = [], []
    for ids, lbl in zip(input_ids, labels):         
        comp_mask = lbl != -100
        # no graded tokens
        if not comp_mask.any():          
            seqs.append(ids[:1])
            labs.append(torch.full_like(ids[:1], -100))
            continue
        first = comp_mask.nonzero(as_tuple=True)[0][0]
        prompt_text = student_tok.decode(ids[:first], skip_special_tokens=False)
        user_content = user_content_from_chatml(prompt_text)
        t_prompt = torch.tensor(prompter.prompt_ids(user_content), dtype=torch.long, device=device)
        comp = ids[comp_mask]
        seqs.append(torch.cat([t_prompt, comp]))
        labs.append(torch.cat([torch.full_like(t_prompt, -100), comp]))
        
    max_len = max(s.size(0) for s in seqs)
    B = len(seqs)
    b_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    b_lab = torch.full((B, max_len), -100, dtype=torch.long, device=device)
    b_msk = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        b_ids[i, : s.size(0)] = s
        b_lab[i, : l.size(0)] = l
        b_msk[i, : s.size(0)] = 1
    return b_ids, b_msk, b_lab

def sum_jsd(s, t, beta):
    return GKDTrainer.generalized_jsd_loss(s.float().unsqueeze(0), t.float().unsqueeze(0),
                                           labels=None, beta=beta, reduction="sum")




def aligned_gjsd(student_logits, student_labels, teacher_logits, teacher_labels,
                 beta: float, chunk: int = 1024):
    #shift everything over, labels must drop col 0 and logits col -1 to allign 
    s_lab, t_lab = student_labels[:, 1:], teacher_labels[:, 1:]
    s_mask, t_mask = (s_lab != -100), (t_lab != -100)

    #safety checks 
    #per-row counts equal
    if not torch.equal(s_mask.sum(1), t_mask.sum(1)): raise ValueError("counts off!")
    #same tokens
    if not torch.equal(s_lab[s_mask], t_lab[t_mask].to(s_lab.device)): raise ValueError("the tokens are not the same!")

    #select graded positions
    s_sel = student_logits[:, :-1][s_mask]                         
    t_sel = teacher_logits[:, :-1][t_mask].to(s_sel.device).detach()
    n = s_sel.size(0)
    if n == 0: return student_logits.sum() * 0.0, 0

    
    total = 0.0; 
    for i in range(0, n, chunk):
        total = total + torch.utils.checkpoint.checkpoint(
        sum_jsd, s_sel[i:i + chunk], t_sel[i:i + chunk], beta, use_reentrant=False)
    return total, n

class QwenTeacherTrainer(GKDTrainer):
    def __init__(self, *args, student_tok, teacher_tok, teacher_thinking: bool,
                 loss_chunk: int = 1024, **kwargs):
        super().__init__(*args, **kwargs)
        self.student_tok = student_tok
        self.teacher_tok = teacher_tok
        self.loss_chunk = loss_chunk
        self.prompter = TeacherPrompter(teacher_tok, teacher_thinking)
        self.generation_config.use_cache = True
        self.generation_kwargs["use_cache"] = True        

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        student_outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        t_ids, t_mask, t_labels = build_teacher_batch(inputs["input_ids"], inputs["labels"], self.student_tok, self.teacher_tok, self.prompter)
        self.teacher_model.eval()
        with torch.no_grad(): 
            teacher_logits = self.teacher_model(input_ids=t_ids, attention_mask=t_mask).logits 
        total, n = aligned_gjsd(student_outputs.logits, inputs["labels"], teacher_logits, t_labels,
            beta=self.beta, chunk=self.loss_chunk)
        #free some space up 
        del teacher_logits       

        if num_items_in_batch is not None:
            denom = (num_items_in_batch.to(total.device)
                     if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch)
        else:
            denom = max(n, 1)
        loss = total / denom
        if not return_outputs:
            del student_outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (loss, student_outputs) if return_outputs else loss



#AI WRITTEN FROM HERE ONWARDS 

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _version_safe_gkd(kwargs: dict, warmup_ratio: float) -> dict:
    """GKDConfig's field names change between TRL/transformers versions. Map ours onto whatever
    this version has, and fail loudly on anything it does not accept (rather than ignoring it)."""
    fields = {f.name for f in dataclasses.fields(GKDConfig)}
    kwargs = dict(kwargs)
    if "warmup_ratio" in fields:
        kwargs["warmup_ratio"] = warmup_ratio
    else:                                   # transformers 5: warmup_steps < 1 is read as a ratio
        kwargs["warmup_steps"] = warmup_ratio
    if "max_length" not in fields and "max_seq_length" in fields:
        kwargs["max_seq_length"] = kwargs.pop("max_length")
    if "max_new_tokens" not in fields and "max_completion_length" in fields:
        kwargs["max_completion_length"] = kwargs.pop("max_new_tokens")
    for opt in ("use_vllm", "vllm_mode", "vllm_gpu_memory_utilization"):
        if opt in kwargs and opt not in fields:
            raise TypeError(f"GKDConfig in this TRL version has no {opt!r} (no vLLM generation)")
    unknown = set(kwargs) - fields
    if unknown:
        raise TypeError(f"GKDConfig does not accept {sorted(unknown)}; check the TRL version")
    return kwargs


def make_gkd_config(spec: RunSpec, cfg: dict, cuda: bool) -> GKDConfig:
    """All training hyperparameters in one place. Everything not listed uses the HF Trainer
    default: AdamW (betas 0.9/0.999, eps 1e-8, weight decay 0), max_grad_norm 1.0."""
    hp = cfg["sft"]
    kwargs = dict(
        output_dir=str(output_root(cfg) / "trainer_tmp" / spec.run),
        # how long
        num_train_epochs=spec.epochs,
        max_steps=spec.max_steps,                    # -1 = use epochs
        # optimizer + schedule
        learning_rate=spec.lr,
        lr_scheduler_type=hp["lr_scheduler"],        # cosine
        # batch: per_device x grad_accum = 4 x 4 = 16 prompts per optimizer step
        per_device_train_batch_size=spec.per_device_batch,
        gradient_accumulation_steps=spec.grad_accum,
        # memory / precision
        gradient_checkpointing=hp["gradient_checkpointing"],
        bf16=cuda,                                   # bf16 autocast on GPU; weights stay fp32
        max_length=cfg["filter"]["max_seq_len"],     # collator truncation (16k; prompts are short)
        # GKD
        max_new_tokens=spec.max_new_tokens,          # rollout length cap (1024)
        lmbda=spec.lmbda,                            # P(batch is on-policy)
        beta=spec.beta,                              # JSD interpolation
        temperature=spec.temperature,                # student sampling temperature
        seq_kd=False,                                # never train on teacher-generated text
        # bookkeeping
        logging_steps=10,
        save_strategy="no",                          # we save once, at the end, ourselves
        report_to="wandb" if os.environ.get("WANDB_PROJECT") else "none",
        run_name=spec.run,
        seed=spec.seed,
        data_seed=spec.seed,                         # shuffling order
        dataloader_num_workers=2,
    )
    if spec.use_vllm:
        kwargs.update(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.35)
    return GKDConfig(**_version_safe_gkd(kwargs, warmup_ratio=float(hp["warmup_ratio"])))


def load_models(spec: RunSpec, cuda: bool):
    """Student: trainable, fp32 master weights. Teacher: frozen, bf16 (or 8-bit)."""
    student = AutoModelForCausalLM.from_pretrained(
        spec.student_init, dtype=torch.float32, attn_implementation="sdpa")
    if spec.teacher_8bit and cuda:
        from transformers import BitsAndBytesConfig
        teacher = AutoModelForCausalLM.from_pretrained(
            spec.teacher_id, quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="auto", attn_implementation="sdpa")
    else:
        teacher = AutoModelForCausalLM.from_pretrained(
            spec.teacher_id, dtype=torch.bfloat16 if cuda else torch.float32,
            attn_implementation="sdpa")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return student, teacher


def lora_config(cfg: dict):
    """None for full fine-tuning; a LoraConfig otherwise."""
    hp = cfg["sft"]
    if hp["full_finetune"]:
        return None
    from peft import LoraConfig
    lo = hp["lora"]
    return LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
                      target_modules=lo["target_modules"], task_type="CAUSAL_LM")


def save_model(trainer, student_tok, spec: RunSpec, peft_config) -> None:
    """bf16 checkpoint + tokenizer in out_dir, ready for src.evaluate."""
    model = trainer.model
    if peft_config is not None:
        model = model.merge_and_unload()             # fold LoRA weights into the base weights
    model = model.to(torch.bfloat16)                 # half the disk; eval runs in bf16 anyway
    model.config.use_cache = True                    # training turned it off; generation wants it
    model.save_pretrained(spec.out_dir, safe_serialization=True)
    student_tok.save_pretrained(spec.out_dir)


def write_run_record(spec: RunSpec, cfg: dict, n_examples: int, result, seconds: float) -> None:
    """results/train/<run>.json, same fields as the reference (src.results reads these)."""
    write_json({
        "run": spec.run,
        "method": spec.method_tag,
        "student": spec.student_id,
        "student_init": spec.student_init,
        "teacher": spec.teacher_id,
        "teacher_thinking": spec.teacher_thinking,
        "teacher_8bit": spec.teacher_8bit,
        "condition": spec.condition,
        "seed": spec.seed,
        "gkd": {
            "lmbda": spec.lmbda, "beta": spec.beta, "temperature": spec.temperature,
            "max_new_tokens": spec.max_new_tokens, "epochs": spec.epochs, "lr": spec.lr,
            "per_device_batch": spec.per_device_batch, "grad_accum": spec.grad_accum,
            "limit": spec.limit,
        },
        "n_examples": n_examples,
        "train_loss": result.training_loss,
        "steps": result.global_step,
        "hours": round(seconds / 3600, 3),
        "gpu": gpu_name(),
        "hparams": cfg["sft"],
        "data": str(spec.data_path),
        "checkpoint": str(spec.out_dir),
    }, RESULTS_DIR / "train" / f"{spec.run}.json")


# --- main ---

def main(argv: list[str] | None = None) -> int:
    # 1. CLI + config -> RunSpec 
    ap = build_parser()
    args = ap.parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    try:
        spec = resolve_run(args, cfg)
    except ValueError as e:
        ap.error(str(e))

    # 2. data + tokenizers : cheap checks before any model loads
    ds = load_dataset(spec)
    student_tok, teacher_tok = load_tokenizers(spec)
    check_tokenizer_compat(student_tok, teacher_tok)

    # 3. models + training config
    cuda = torch.cuda.is_available()
    student, teacher = load_models(spec, cuda)
    peft_config = lora_config(cfg)
    targs = make_gkd_config(spec, cfg, cuda)

    notes = (f"{spec.student_init} <- {spec.teacher_id} (thinking={spec.teacher_thinking}, "
             f"8bit={spec.teacher_8bit}, l={spec.lmbda}, b={spec.beta}, n={len(ds)})")
    print(f"[train_gkd] {spec.run}: {notes}")

    # 4. train, then save, all inside the compute timer
    with ComputeTimer(f"train_{spec.run}", notes=notes) as timer:
        trainer = QwenTeacherTrainer(
            model=student,
            teacher_model=teacher,
            args=targs,
            train_dataset=ds,
            processing_class=student_tok,   # TRL builds the ChatML collator from this
            peft_config=peft_config,
            student_tok=student_tok,
            teacher_tok=teacher_tok,
            teacher_thinking=spec.teacher_thinking,
            loss_chunk=spec.loss_chunk,
        )
        result = trainer.train()
        save_model(trainer, student_tok, spec, peft_config)

    # 5. run record for src.results
    write_run_record(spec, cfg, len(ds), result, timer.seconds)
    print(f"[train_gkd] saved {spec.out_dir}  loss={result.training_loss:.4f}  "
          f"{timer.seconds / 60:.1f} min")
    return 0
if __name__ == "__main__":
    sys.exit(main())