"""GKD with different teacher/student prompt formats: the aligned loss must equal TRL's loss
on the matched completion tokens, wherever those tokens sit in each sequence."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from src.train_gkd import GKDTrainer, aligned_gjsd, user_content_from_chatml  # noqa: E402

V = 13


def _batch(seed=0):
    """Student batch: left-padded prompts, then completions (labels = token ids there)."""
    g = torch.Generator().manual_seed(seed)
    B, L = 2, 9
    ids = torch.randint(0, V, (B, L), generator=g)
    labels = torch.full((B, L), -100)
    labels[0, 4:] = ids[0, 4:]          # row 0: prompt 4, completion 5
    labels[1, 6:8] = ids[1, 6:8]        # row 1: prompt 6, completion 2, then 1 masked (after EOS)
    s_logits = torch.randn(B, L, V, generator=g)
    t_logits = torch.randn(B, L, V, generator=g)
    return ids, labels, s_logits, t_logits


@pytest.mark.parametrize("beta", [0.0, 0.5, 0.9, 1.0])
def test_same_layout_matches_trl(beta):
    _, labels, s, t = _batch()
    total, n = aligned_gjsd(s, labels, t, labels, beta=beta)
    ref = GKDTrainer.generalized_jsd_loss(s[:, :-1], t[:, :-1], labels=labels[:, 1:], beta=beta)
    assert n == int((labels[:, 1:] != -100).sum())
    assert torch.allclose(total / n, ref, atol=1e-6)


def _teacher_layout(labels, t_logits, prefix=(3, 1), pad_right=4, seed=1):
    """Same completions as the student, but different prompt lengths and right padding; the
    teacher logits that predict each completion token are copied from the student layout."""
    g = torch.Generator().manual_seed(seed)
    B = labels.size(0)
    rows_l, rows_x = [], []
    for b in range(B):
        pos = (labels[b] != -100).nonzero(as_tuple=True)[0]
        comp = labels[b, pos]
        p_len = prefix[b] + 1                       # teacher prompt length
        lab = torch.cat([torch.full((p_len,), -100), comp])
        x = torch.randn(len(lab), V, generator=g)  # junk logits everywhere else
        # logits at teacher position (p_len - 1 + k) predict completion token k
        x[p_len - 1: p_len - 1 + len(comp)] = t_logits[b, pos - 1]
        rows_l.append(lab); rows_x.append(x)
    Lt = max(len(r) for r in rows_l) + pad_right
    tl = torch.full((B, Lt), -100); tx = torch.randn(B, Lt, V, generator=g)
    for b in range(B):
        tl[b, : len(rows_l[b])] = rows_l[b]; tx[b, : len(rows_x[b])] = rows_x[b]
    return tl, tx


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_different_layout_same_loss_and_grad(beta):
    _, labels, s, t = _batch()
    t_labels, t_x = _teacher_layout(labels, t)
    s1 = s.clone().requires_grad_(True)
    s2 = s.clone().requires_grad_(True)
    a, n_a = aligned_gjsd(s1, labels, t, labels, beta=beta)
    b, n_b = aligned_gjsd(s2, labels, t_x, t_labels, beta=beta, chunk=2)  # chunked too
    assert n_a == n_b
    assert torch.allclose(a, b, atol=1e-5)
    a.backward(); b.backward()
    assert torch.allclose(s1.grad, s2.grad, atol=1e-6)


def test_mismatched_completion_raises():
    _, labels, s, t = _batch()
    t_labels, t_x = _teacher_layout(labels, t)
    bad = t_labels.clone()
    k = (bad[0] != -100).nonzero(as_tuple=True)[0][0]
    bad[0, k] = (bad[0, k] + 1) % V
    with pytest.raises(ValueError, match="tokens are not the same"):
        aligned_gjsd(s, labels, t_x, bad, beta=0.5)
    short = t_labels.clone()
    short[1, (short[1] != -100).nonzero(as_tuple=True)[0][-1]] = -100
    with pytest.raises(ValueError, match="counts off"):
        aligned_gjsd(s, labels, t_x, short, beta=0.5)


def test_no_completion_tokens_is_zero():
    _, labels, s, t = _batch()
    total, n = aligned_gjsd(s, torch.full_like(labels, -100), t, torch.full_like(labels, -100), beta=0.5)
    assert n == 0 and float(total) == 0.0


def test_user_content_verbatim():
    p = ("<|endoftext|><|endoftext|><|im_start|>system\nYou are Qwen.<|im_end|>\n"
         "<|im_start|>user\n  Line 1\nuser\nLine 2  <|im_end|>\n<|im_start|>assistant\n")
    assert user_content_from_chatml(p) == "  Line 1\nuser\nLine 2  "
    with pytest.raises(ValueError):
        user_content_from_chatml("no chat format here")
