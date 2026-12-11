"""On-policy Generalized Knowledge Distillation (GKD) aligned with Project Proposal.

    python -m src.train_gkd --condition short --student 0.5b --seed 0 --lmbda 1 --beta 0.5 \
        --data outputs/sft_sub2000/short.jsonl --limit 500 --tag sub500

Run naming convention (auto-parsed by src.results):
    <student>_gkd-l<lmbda>-b<beta>[-<tag>]_<condition>_seed<k>
--condition picks the teacher (cfg teachers: short = Qwen3-8B non-thinking, small = Qwen3-1.7B)
and the prompt file. With --lmbda 1 only the prompts of the data are used.
`long` (thinking teacher): the teacher writes <think> reasoning </think> answer <|im_end|>; the
student writes reasoning + answer in one stream. For a finished completion we find where the
student's final answer starts (answer_start_char) and score it as
    <think>\n + reasoning + </think>\n\n + answer
in ONE teacher pass: the reasoning gets thinking-mode targets, the answer (and the stop token)
answer-mode targets. The inserted tokens are teacher-only context (label -100, no loss).
Unfinished (truncated) completions stay entirely inside <think>; an answer starting at
character 0 uses the non-thinking prompt, which is exactly the Large/Small teacher setup.
Teacher-only ids (<think>, </think>) never get target mass (the student can't emit them).

The teacher scores the student's completion in its own chat format; the loss aligns the two
distributions on the completion tokens (aligned_gjsd), so prompt formats may differ.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.utils.checkpoint
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

try:
    from trl.experimental.gkd import GKDConfig, GKDTrainer
except ImportError:
    from trl import GKDConfig, GKDTrainer

from src.utils import ComputeTimer, gpu_name, load_config, output_root, read_jsonl, write_json

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
QWEN_BASE_VOCAB_SIZE = 151643  # Shared BPE tokens between Qwen2.5 and Qwen3


def _fmt_num(x: float) -> str:
    return f"{x:g}"


def _version_safe_gkd(config_cls, kwargs: dict, warmup_ratio: float) -> dict:
    fields = {f.name for f in dataclasses.fields(config_cls)}
    kwargs = dict(kwargs)
    if "warmup_ratio" in fields:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in fields:
        kwargs["warmup_steps"] = warmup_ratio
    if "max_length" not in fields and "max_seq_length" in fields:
        kwargs["max_seq_length"] = kwargs.pop("max_length")
    if "max_new_tokens" not in fields and "max_completion_length" in fields:
        kwargs["max_completion_length"] = kwargs.pop("max_new_tokens")
    for opt in ("use_vllm", "vllm_mode", "vllm_gpu_memory_utilization"):
        if opt in kwargs and opt not in fields:
            raise TypeError(f"{config_cls.__name__} in this TRL version has no {opt!r} (no vLLM generation)")
    unknown = set(kwargs) - fields
    if unknown:
        raise TypeError(f"{config_cls.__name__} does not accept {sorted(unknown)}; check TRL version")
    return kwargs


def _check_tokenizer_compat(student_tok, teacher_tok) -> None:
    s_vocab = student_tok.get_vocab()
    t_vocab = teacher_tok.get_vocab()
    mismatches = [
        tok for tok, idx in s_vocab.items()
        if idx < QWEN_BASE_VOCAB_SIZE and t_vocab.get(tok) != idx
    ]
    if mismatches:
        raise ValueError(
            f"Teacher and student base vocabularies differ on {len(mismatches)} tokens "
            f"(e.g. {mismatches[:5]})."
        )


USER_TAG = "<|im_start|>user\n"
TURN_END = "<|im_end|>\n<|im_start|>assistant\n"


def user_content_from_chatml(prompt_text: str) -> str:
    """The (last) user message of a decoded ChatML prompt, verbatim (no stripping)."""
    start = prompt_text.rfind(USER_TAG)
    if start < 0:
        raise ValueError(f"no user turn in prompt: {prompt_text[-200:]!r}")
    body = prompt_text[start + len(USER_TAG):]
    end = body.rfind(TURN_END)
    if end < 0:
        raise ValueError(f"prompt does not end with an assistant turn: {prompt_text[-200:]!r}")
    return body[:end]


_NEG = -1.0e4   # "probability 0" in log space; finite so F.kl_div(log_target=True) stays NaN-free
FINAL_ANSWER = "**Final Answer**"


def answer_start_char(text: str) -> tuple[int, str]:
    """Where a finished completion's final answer starts (a paragraph start), and the rule used:
    the paragraph with the last "**Final Answer**", else the one with the last \\boxed, else the
    last paragraph. 0 = the whole completion is the answer."""
    k = text.rfind(FINAL_ANSWER)
    rule = "final_answer"
    if k < 0:
        k, rule = text.rfind("\\boxed"), "last_boxed_para"
    if k < 0:
        k, rule = len(text.rstrip()), "last_para"
    j = text.rfind("\n\n", 0, k)
    return (j + 2 if j >= 0 else 0), rule


def answer_start_token(comp: list[int], decode, char: int) -> int:
    """Largest i with len(decode(comp[:i])) <= char: the answer starts at token i (a token that
    straddles `char` goes to the answer)."""
    lo, hi = 0, len(comp)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(decode(comp[:mid])) <= char:
            lo = mid
        else:
            hi = mid - 1
    return lo


def split_for_thinking_teacher(comp: list[int], decode, stop_ids, close_ids: list[int]):
    """Teacher completion for a thinking teacher (see the module docstring).

    comp: the student's labelled completion tokens. Returns (ids, labels, kind) where ids/labels
    follow the teacher's open "<think>\\n" prompt; kind is "truncated" (no stop token: all of it
    stays reasoning), "no_reasoning" (answer starts at 0: caller uses the non-thinking prompt,
    nothing inserted) or the answer_start_char rule. Inserted ids have label -100."""
    if not comp or comp[-1] not in stop_ids:
        return list(comp), list(comp), "truncated"
    body = comp[:-1]
    while body and body[-1] in stop_ids:
        body = body[:-1]
    char, rule = answer_start_char(decode(body))
    i = answer_start_token(body, decode, char) if char > 0 else 0
    if i == 0:
        return list(comp), list(comp), "no_reasoning"
    ids = comp[:i] + list(close_ids) + comp[i:]
    labels = comp[:i] + [-100] * len(close_ids) + comp[i:]
    return ids, labels, rule


def mask_teacher_only(t: torch.Tensor, teacher_only_start: int) -> torch.Tensor:
    """Teacher logits with no mass on ids the student can't emit (e.g. <think>, </think>); the
    JSD's log_softmax renormalises the rest."""
    t = t.float().clone()
    t[:, teacher_only_start:] = _NEG
    return t


@torch.no_grad()
def stop_logprobs(logits: torch.Tensor, labels: torch.Tensor, stop_ids: tuple[int, ...],
                  chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """log P(any stop id) at every position that predicts a labelled token (labels[:, 1:] != -100,
    row-major: aligned_gjsd's order), computed in fp32 chunks. Returns (log q_stop (N,), the
    predicted tokens (N,)). Used for the thinking teacher's diagnostics; gathers rows per chunk,
    so no (N, V) copy of the logits is made."""
    lab = labels[:, 1:]
    mask = lab != -100
    rows, cols = mask.nonzero(as_tuple=True)          # row-major, same order as [mask]
    out = []
    for i in range(0, rows.numel(), chunk):
        x = logits[rows[i:i + chunk], cols[i:i + chunk]].float()
        out.append(torch.logsumexp(x[:, list(stop_ids)], -1) - torch.logsumexp(x, -1))
    lp = torch.cat(out) if out else logits.new_zeros(0, dtype=torch.float32)
    return lp, lab[mask]


def aligned_gjsd(student_logits: torch.Tensor, student_labels: torch.Tensor,
                 teacher_logits: torch.Tensor, teacher_labels: torch.Tensor,
                 beta: float, chunk: int = 1024,
                 teacher_only_start: int | None = None) -> tuple[torch.Tensor, int]:
    """Summed generalized JSD between student and teacher next-token distributions over the
    completion tokens, when the two sequences have DIFFERENT prompt formats/lengths/padding.

    *_logits: (B, L_*, V); *_labels: (B, L_*) with -100 outside the completion. Position p
    predicts token p+1, so the completion tokens of each row are matched in order: the k-th
    labelled token of a student row against the k-th labelled token of the same teacher row
    (asserted identical). Returns (sum over matched tokens, number of matched tokens).
    The JSD itself is TRL's GKDTrainer.generalized_jsd_loss, computed in fp32 per chunk of
    `chunk` tokens under activation checkpointing, so the (N, V) fp32 intermediates of the
    loss never all exist at once.

    Teacher positions whose next token is labelled -100 (prompt, padding, or the </think>
    tokens inserted for a thinking teacher) are skipped, so the k-th matched teacher position
    is always the one that predicts the k-th completion token in the teacher's own context.
    teacher_only_start: if given, teacher ids >= it get no target mass (mask_teacher_only).
    """
    s_lab, t_lab = student_labels[:, 1:], teacher_labels[:, 1:]
    s_mask, t_mask = s_lab != -100, t_lab != -100
    if not torch.equal(s_mask.sum(1), t_mask.sum(1)):
        raise RuntimeError(f"completion lengths differ: student {s_mask.sum(1).tolist()} "
                           f"teacher {t_mask.sum(1).tolist()}")
    if not torch.equal(s_lab[s_mask], t_lab[t_mask].to(s_lab.device)):
        raise RuntimeError("student and teacher completion tokens differ")
    s_sel = student_logits[:, :-1][s_mask]                                  # (N, V), keeps grad
    t_sel = teacher_logits[:, :-1][t_mask].to(s_sel.device).detach()       # (N, V)
    n = s_sel.size(0)
    if n == 0:
        return student_logits.sum() * 0.0, 0

    def _sum_jsd(s, t):
        s = s.float()
        t = t.float() if teacher_only_start is None else mask_teacher_only(t, teacher_only_start)
        return GKDTrainer.generalized_jsd_loss(s.unsqueeze(0), t.unsqueeze(0),
                                               labels=None, beta=beta, reduction="sum")

    total = 0.0
    for i in range(0, n, chunk):
        total = total + torch.utils.checkpoint.checkpoint(
            _sum_jsd, s_sel[i:i + chunk], t_sel[i:i + chunk], use_reentrant=False)
    return total, n


class QwenTeacherConditionedGKDTrainer(GKDTrainer):
    """GKD where the teacher (Qwen3) sees its OWN chat format (no system prompt; empty
    <think></think> block when non-thinking), while the student (Qwen2.5) sees its own.
    The completion tokens are identical in both (shared vocabulary), so the loss compares the
    two next-token distributions completion-token by completion-token (aligned_gjsd)."""

    def __init__(self, *args, student_tok, teacher_tok, teacher_thinking: bool,
                 loss_chunk: int = 1024, vllm_gpu_memory_utilization: float | None = None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        # Optional vLLM rollouts (TRL's GKDTrainer only has model.generate). Colocated engine on the
        # same GPU; the student's weights are pushed to it once per optimizer step. Sampling matches
        # the HF path: TRL's kwargs (T, top_k 0, top_p 1, max_new_tokens) + the model's own
        # repetition_penalty, which TRL leaves in place (1.1 for Qwen2.5-Instruct).
        self._vllm = None
        if vllm_gpu_memory_utilization:
            if self.lmbda != 1.0 or self.seq_kd:
                raise ValueError("vLLM rollouts are implemented for lmbda=1, seq_kd=False only")
            from trl.generation.vllm_generation import VLLMGeneration
            self._vllm = VLLMGeneration(
                model=self.model, accelerator=self.accelerator, processing_class=student_tok,
                mode="colocate", gpu_memory_utilization=vllm_gpu_memory_utilization,
                max_model_length=self.args.max_length,
                max_num_seqs=self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps,
                temperature=self.generation_kwargs["temperature"],
                top_p=self.generation_kwargs["top_p"], top_k=self.generation_kwargs["top_k"],
                repetition_penalty=getattr(self.model.generation_config, "repetition_penalty", None) or 1.0,
                max_completion_length=self.generation_kwargs["max_new_tokens"], logprobs=None,
                # sleep after each rollout batch: frees vLLM's weights + KV cache for training (the
                # current weights are pushed again before the next rollouts)
                enable_sleep_mode=True)
            self._vllm_synced_step = None
        self.student_tok = student_tok
        self.teacher_tok = teacher_tok
        self.teacher_thinking = teacher_thinking
        self.loss_chunk = loss_chunk
        # TRL disables the KV cache for generation when gradient checkpointing is on, which makes
        # every generated token recompute the whole sequence. unwrap_model_for_generation turns
        # checkpointing off while generating, so the cache is safe (and ~O(L) faster).
        self.generation_config.use_cache = True
        self.generation_kwargs["use_cache"] = True
        self._teacher_prompt_cache: dict[str, list[int]] = {}
        # Thinking teacher: reasoning inside <think>, </think> inserted where the student's final
        # answer starts (split_for_thinking_teacher), one teacher pass.
        if teacher_thinking:
            self._think_open = teacher_tok("<think>\n", add_special_tokens=False)["input_ids"]
            self._think_close = teacher_tok("</think>\n\n", add_special_tokens=False)["input_ids"]
            self._stop_ids = tuple(dict.fromkeys(
                [student_tok.convert_tokens_to_ids("<|im_end|>"), student_tok.eos_token_id,
                 student_tok.convert_tokens_to_ids("<|endoftext|>")]))
            self._teacher_only_start = len(student_tok)   # ids the student's vocab doesn't have
            if teacher_tok.convert_tokens_to_ids("</think>") < self._teacher_only_start:
                raise ValueError("expected </think> to be a teacher-only token")
            self._decode = lambda ids: student_tok.decode(ids, skip_special_tokens=False)
            self._reset_diag()

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        """vLLM: take all micro-batches of the optimizer step first and roll them out in ONE vLLM
        call (16 sequences even at per-device batch 1), then let Trainer count label tokens as
        usual. Weights are pushed to vLLM once per step, before the rollouts (as with generate)."""
        if self._vllm is None:
            return super().get_batch_samples(epoch_iterator, num_batches, device)
        batches = list(itertools.islice(epoch_iterator, num_batches))
        if batches:
            if self._vllm_synced_step != self.state.global_step:
                self._vllm.sync_weights()
                self._vllm_synced_step = self.state.global_step
            p_lists = [[p[m.bool()].tolist() for p, m in zip(b["prompts"], b["prompt_attention_mask"])]
                       for b in batches]
            _, comps, *_ = self._vllm.generate(prompts=[p for ps in p_lists for p in ps],
                                               images=None, num_generations=1)
            k = 0
            for b, ps in zip(batches, p_lists):
                self._attach_rollouts(b, comps[k:k + len(ps)])
                k += len(ps)
        # skip GKDTrainer's per-micro-batch generation: straight to Trainer's counting
        return super(GKDTrainer, self).get_batch_samples(iter(batches), num_batches, device)

    def _attach_rollouts(self, inputs, comps):
        """Same tensors as GKDTrainer.generate_on_policy_outputs: left-padded prompt +
        right-padded completion; labels = the completion up to and including its stop token."""
        prompts, p_mask = inputs["prompts"], inputs["prompt_attention_mask"]
        pad = self.processing_class.pad_token_id
        width = max(1, max(len(c) for c in comps))
        comp = torch.full((len(comps), width), pad, dtype=prompts.dtype, device=prompts.device)
        c_mask = torch.zeros_like(comp, dtype=p_mask.dtype)
        for i, c in enumerate(comps):
            comp[i, :len(c)] = torch.tensor(c, dtype=prompts.dtype)
            c_mask[i, :len(c)] = 1
        ids = torch.cat([prompts, comp], 1)
        attn = torch.cat([p_mask, c_mask], 1)
        labels = ids.clone()
        labels[attn == 0] = -100
        labels[:, :prompts.size(1)] = -100
        inputs["input_ids"], inputs["attention_mask"], inputs["labels"] = ids, attn, labels
        return inputs

    def _reset_diag(self):
        # P(stop) sum/count where the student stopped and elsewhere; completions per split kind
        self._diag = {"p": [0.0, 0, 0.0, 0], "kinds": {}}

    def _teacher_prompt_ids(self, user_content: str, thinking: bool) -> list[int]:
        key = (user_content, thinking)
        ids = self._teacher_prompt_cache.get(key)
        if ids is None:
            text = self.teacher_tok.apply_chat_template(
                [{"role": "user", "content": user_content}], tokenize=False,
                add_generation_prompt=True, enable_thinking=thinking)
            ids = self.teacher_tok(text, add_special_tokens=False)["input_ids"]
            if thinking:
                ids = ids + self._think_open
            self._teacher_prompt_cache[key] = ids
        return ids

    def _reformat_for_teacher(self, input_ids: torch.Tensor, labels: torch.Tensor):
        """Teacher batch: teacher-format prompt + exactly the student's labelled completion
        tokens (right-padded); a thinking teacher also gets </think> spliced in before the final
        answer (label -100). Returns (ids, attention_mask, labels)."""
        device = input_ids.device
        pad_id = self.teacher_tok.pad_token_id
        if pad_id is None:
            pad_id = self.teacher_tok.eos_token_id
        seqs, labs = [], []
        for ids, lbl in zip(input_ids, labels):
            comp_mask = lbl != -100
            if not comp_mask.any():          # nothing to distil in this row
                seqs.append(ids[:1]); labs.append(torch.full_like(ids[:1], -100))
                continue
            first = int(comp_mask.nonzero(as_tuple=True)[0][0])
            prompt_text = self.student_tok.decode(ids[:first], skip_special_tokens=False)
            user = user_content_from_chatml(prompt_text)
            comp = ids[comp_mask]            # the exact tokens the student is scored on
            thinking = self.teacher_thinking
            c_ids = c_lab = comp
            if thinking:
                t_ids, t_lab, kind = split_for_thinking_teacher(
                    comp.tolist(), self._decode, self._stop_ids, self._think_close)
                k = self._diag["kinds"]
                k[kind] = k.get(kind, 0) + 1
                if kind == "no_reasoning":
                    thinking = False         # all answer: exactly the non-thinking teacher
                else:
                    c_ids = torch.tensor(t_ids, dtype=torch.long, device=device)
                    c_lab = torch.tensor(t_lab, dtype=torch.long, device=device)
            t_prompt = torch.tensor(self._teacher_prompt_ids(user, thinking), dtype=torch.long, device=device)
            seqs.append(torch.cat([t_prompt, c_ids]))
            labs.append(torch.cat([torch.full_like(t_prompt, -100), c_lab]))
        max_len = max(s.size(0) for s in seqs)
        b_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        b_lab = torch.full((len(seqs), max_len), -100, dtype=torch.long, device=device)
        b_msk = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            b_ids[i, : s.size(0)] = s
            b_lab[i, : l.size(0)] = l
            b_msk[i, : s.size(0)] = 1
        return b_ids, b_msk, b_lab

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        student_outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        self.teacher_model.eval()
        t_ids, t_mask, t_labels = self._reformat_for_teacher(inputs["input_ids"], inputs["labels"])
        with torch.no_grad():
            teacher_logits = self.teacher_model(input_ids=t_ids, attention_mask=t_mask).logits
        kw = {}
        if self.teacher_thinking:
            kw = dict(teacher_only_start=self._teacher_only_start)
            q, toks = stop_logprobs(teacher_logits, t_labels, self._stop_ids, self.loss_chunk)
            q, at_stop = q.exp(), toks == self._stop_ids[0]
            p = self._diag["p"]
            p[0] += float(q[at_stop].sum()); p[1] += int(at_stop.sum())
            p[2] += float(q[~at_stop].sum()); p[3] += int((~at_stop).sum())
        total, n = aligned_gjsd(student_outputs.logits, inputs["labels"], teacher_logits, t_labels,
                                beta=self.beta, chunk=self.loss_chunk, **kw)
        del teacher_logits
        # same normalisation as TRL: global label-token count across gradient accumulation
        if num_items_in_batch is not None:
            denom = num_items_in_batch.to(total.device) if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch
        else:
            denom = max(n, 1)
        loss = total / denom
        if not return_outputs:
            del student_outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (loss, student_outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        """Thinking teacher, since the last log: the teacher's mean P(stop) where the student
        actually stopped (should be high) and elsewhere (should be ~0), and the share of
        completions per split kind (truncated / final_answer / last_boxed_para / ...)."""
        if self.teacher_thinking and "loss" in logs:
            p, kinds = self._diag["p"], self._diag["kinds"]
            if p[1]:
                logs["p_stop_at_student_stop"] = round(p[0] / p[1], 4)
            if p[3]:
                logs["p_stop_elsewhere"] = round(p[2] / p[3], 5)
            n = sum(kinds.values())
            for kind, c in sorted(kinds.items()):
                logs[f"split_{kind}"] = round(c / n, 3)
            self._reset_diag()
        return super().log(logs, *args, **kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, help="long|short|small|mix_long|mix_large")
    ap.add_argument("--student", required=True, help="key in config students, e.g. 0.5b")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lmbda", type=float, default=0.5, help="on-policy rollout fraction (sweep: 0.5, 1.0)")
    ap.add_argument("--beta", type=float, default=0.5, help="JSD interpolation (sweep: 0.1, 0.5, 0.9)")
    ap.add_argument("--temperature", type=float, default=1.0, help="student sampling temperature")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--teacher-thinking", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--teacher-8bit", action="store_true",
                    help="load frozen teacher in 8-bit (fits 8B teacher + full-FT student on 24GB L4/A10G)")
    ap.add_argument("--init-sft", action="store_true")
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--use-vllm", action="store_true",
                    help="student rollouts with a colocated vLLM engine (same sampling as model.generate)")
    ap.add_argument("--vllm-mem", type=float, default=0.15,
                    help="with --use-vllm: GPU memory fraction for vLLM (weights + KV cache)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--data", default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N problems of the data file")
    ap.add_argument("--tag", default=None, help="appended to the method tag, no underscores (e.g. sub500)")
    ap.add_argument("--per-device-batch", type=int, default=4, help="also the generation batch size")
    ap.add_argument("--grad-accum", type=int, default=4, help="effective batch = per-device-batch x this")
    ap.add_argument("--loss-chunk", type=int, default=1024, help="completion tokens per JSD chunk")
    ap.add_argument("--fresh", action="store_true",
                    help="delete this run's saved training checkpoints and start from step 0")
    args = ap.parse_args(argv)
    if args.tag and "_" in args.tag:
        ap.error("--tag must not contain underscores (src.results parses run names)")

    cfg = load_config(args.config) if args.config else load_config()
    hp = cfg["sft"]
    root = output_root(cfg)

    teacher_key = args.teacher or args.condition
    if teacher_key in cfg["teachers"]:
        teacher_id = cfg["teachers"][teacher_key]["model"]
        teacher_thinking = (
            args.teacher_thinking
            if args.teacher_thinking is not None
            else bool(cfg["teachers"][teacher_key]["thinking"])
        )
    elif args.teacher is not None:
        teacher_id = args.teacher
        teacher_thinking = bool(args.teacher_thinking)
    else:
        ap.error(f"--condition {args.condition!r} is not in cfg['teachers']; pass --teacher <short|long|hf_id>")

    base_student_id = cfg["students"][args.student]
    if args.init_ckpt:
        student_init = args.init_ckpt
    elif args.init_sft:
        student_init = str(root / "ckpts" / f"{args.student}_{args.condition}_seed{args.seed}")
        if not Path(student_init).exists():
            raise FileNotFoundError(f"--init-sft checkpoint not found at {student_init}")
    else:
        student_init = base_student_id

    method_tag = f"gkd-l{_fmt_num(args.lmbda)}-b{_fmt_num(args.beta)}" + (f"-{args.tag}" if args.tag else "")
    run = f"{args.student}_{method_tag}_{args.condition}_seed{args.seed}"
    out_dir = root / "ckpts" / run

    data_path = Path(args.data) if args.data else root / "sft" / f"{args.condition}.jsonl"
    rows = read_jsonl(data_path)
    if not rows:
        raise FileNotFoundError(f"{data_path} missing or empty; run `python -m src.filter_traces`")
    if args.limit:
        rows = rows[: args.limit]

    ds = Dataset.from_list([{"messages": r["prompt"] + r["completion"]} for r in rows])

    tok = AutoTokenizer.from_pretrained(base_student_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    teacher_tok = AutoTokenizer.from_pretrained(teacher_id)
    if teacher_tok.pad_token is None:
        teacher_tok.pad_token = teacher_tok.eos_token
    _check_tokenizer_compat(tok, teacher_tok)

    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        student_init, dtype=torch.float32, attn_implementation="sdpa"
    )
    if args.teacher_8bit and cuda:
        from transformers import BitsAndBytesConfig

        teacher_model = AutoModelForCausalLM.from_pretrained(
            teacher_id,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="auto",
            attn_implementation="sdpa",
        )
    else:
        teacher_model = AutoModelForCausalLM.from_pretrained(
            teacher_id,
            dtype=torch.bfloat16 if cuda else torch.float32,
            attn_implementation="sdpa",
        )
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    peft_config = None
    if not hp["full_finetune"]:
        from peft import LoraConfig

        lo = hp["lora"]
        peft_config = LoraConfig(
            r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"],
            target_modules=lo["target_modules"], task_type="CAUSAL_LM",
        )

    lr = args.lr if args.lr is not None else float(hp["learning_rate"])
    kwargs = dict(
        output_dir=str(root / "trainer_tmp" / run),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=lr,
        lr_scheduler_type=hp["lr_scheduler"],
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=hp["gradient_checkpointing"],
        bf16=cuda,
        max_length=cfg["filter"]["max_seq_len"],
        max_new_tokens=args.max_new_tokens,
        lmbda=args.lmbda,
        beta=args.beta,
        temperature=args.temperature,
        seq_kd=False,
        logging_steps=10,
        save_strategy="no",      # checkpoints come from SaveEvery below (time-based)
        save_total_limit=2,      # keep an older complete checkpoint in case the newest is partial
        report_to="wandb" if os.environ.get("WANDB_PROJECT") else "none",
        run_name=run,
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=2,
    )

    targs = GKDConfig(**_version_safe_gkd(GKDConfig, kwargs, warmup_ratio=float(hp["warmup_ratio"])))

    notes = (
        f"{student_init} <- {teacher_id} (thinking={teacher_thinking}, "
        f"8bit={args.teacher_8bit}, l={args.lmbda}, b={args.beta}, n={len(ds)})"
    )
    # Resumable: a full checkpoint (student weights, optimizer, scheduler, RNG, data position) goes
    # to trainer_tmp/<run>/ every $SAVE_EVERY_MIN minutes (default 30); re-running the same command
    # resumes from the newest complete one. Deleted once the final model is saved.
    tmp_dir = Path(kwargs["output_dir"])
    if args.fresh and tmp_dir.exists():
        shutil.rmtree(tmp_dir)
        print(f"[train_gkd] --fresh: deleted {tmp_dir}", flush=True)
    every = float(os.environ.get("SAVE_EVERY_MIN", "30")) * 60

    class SaveEvery(TrainerCallback):
        def __init__(self):
            self.last = time.time()

        def on_step_end(self, args, state, control, **kw):
            if time.time() - self.last >= every:
                control.should_save = True
                self.last = time.time()
            return control

    from src.train_sft import last_good_checkpoint
    resume = last_good_checkpoint(tmp_dir) if tmp_dir.exists() else None
    print(f"[train_gkd] {run}: " + (f"resuming from {resume}" if resume else "starting fresh"), flush=True)

    with ComputeTimer(f"train_{run}", notes=notes + (f" resume={resume.name}" if resume else "")) as timer:
        trainer = QwenTeacherConditionedGKDTrainer(
            model=model,
            teacher_model=teacher_model,
            args=targs,
            train_dataset=ds,
            processing_class=tok,
            peft_config=peft_config,
            student_tok=tok,
            teacher_tok=teacher_tok,
            teacher_thinking=teacher_thinking,
            loss_chunk=args.loss_chunk,
            vllm_gpu_memory_utilization=args.vllm_mem if args.use_vllm else None,
        )
        trainer.add_callback(SaveEvery())
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)

        out_model = trainer.model
        if peft_config is not None:
            out_model = out_model.merge_and_unload()
        out_model = out_model.to(torch.bfloat16)
        out_model.config.use_cache = True
        out_model.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)

    write_json({
        "run": run,
        "method": method_tag,
        "student": base_student_id,
        "student_init": student_init,
        "teacher": teacher_id,
        "teacher_thinking": teacher_thinking,
        "teacher_8bit": args.teacher_8bit,
        "condition": args.condition,
        "seed": args.seed,
        "gkd": {
            "lmbda": args.lmbda, "beta": args.beta, "temperature": args.temperature,
            "rollouts": "vllm" if args.use_vllm else "hf_generate",
            "max_new_tokens": args.max_new_tokens, "epochs": args.epochs, "lr": lr,
            "per_device_batch": args.per_device_batch, "grad_accum": args.grad_accum,
            "limit": args.limit,
        },
        "n_examples": len(ds),
        "train_loss": result.training_loss,
        "steps": result.global_step,
        "hours": round(timer.seconds / 3600, 3),   # this session only when resumed
        "resumed_from": resume.name if resume else None,
        "gpu": gpu_name(),
        "hparams": hp,
        "data": str(data_path),
        "checkpoint": str(out_dir),
    }, RESULTS_DIR / "train" / f"{run}.json")
    shutil.rmtree(tmp_dir, ignore_errors=True)   # training checkpoints are large; the model is saved
    print(f"[train_gkd] saved {out_dir}  loss={result.training_loss:.4f}  "
          f"{timer.seconds / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())