import torch
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

# =============================================================================
# wm.py — DRW Watermarking for BERT and TinyBERT students
# =============================================================================
# Key design principles:
#   1. softmax_signal_wm is IDENTICAL to the original paper — test.py calls
#      this same function during detection, so any change breaks PSNR.
#   2. _build_wm_target mirrors softmax_signal_wm exactly for the explicit
#      KL supervision loss used when training TinyBERT (--explicit-wm 1).
#   3. Keys are generated with an ISOLATED RandomState(nseed) in student.py
#      and saved to disk so test.py reloads the exact same keys.
#   4. test.py filters by student's PREDICTED class (argmax), not GT label,
#      matching the selection criterion used during training.
# =============================================================================


# =============================================================================
# Public API: softmax_signal_wm
# =============================================================================
def softmax_signal_wm(output, embs, task, vec, key, skey, k, epsilon,
                      num_classes=18, shape='cosine', padding=0.0,
                      device='cpu', tid=0, wmidx=[], sub=1.0):
    """
    Original DRW watermark signal — kept exactly as the paper authors wrote it
    so that test.py (which calls this same function for detection) measures the
    correct signal. Do NOT change this function; it must be identical in
    training and detection.
    """
    N = num_classes
    if task in ('pos', 'ner'):
        output = output.reshape(-1, N)
        x  = torch.matmul(vec[embs.reshape(-1, 1)], key)
        sx = torch.matmul(vec[embs.reshape(-1, 1)], skey)
    else:
        x  = torch.matmul(vec[embs[:, tid].reshape(-1, 1)], key)
        sx = torch.matmul(vec[embs[:, tid].reshape(-1, 1)], skey)

    x  = torch.distributions.Normal(0, 1).cdf(x  / np.sqrt(key.shape[0]  / 3))
    sx = torch.distributions.Normal(0, 1).cdf(sx / np.sqrt(skey.shape[0] / 3))

    batch_size = output.shape[0]
    idx  = torch.arange(batch_size)
    argm = torch.argmax(output, dim=1)

    if shape == 'cosine':
        phases = torch.tensor([np.pi] * (N * batch_size)).view(-1, N).to(device)
        phases[idx, argm] = 0.0
        phi = torch.cos(k * x + phases)
    else:
        print('softmax_signal -- Invalid shape: returning zero signal')
        phi = torch.zeros_like(output)

    epsilons = torch.tensor([epsilon / (N - 1)] * (N * batch_size)).view(-1, N).to(device)
    epsilons[idx, argm] = epsilon

    sm = F.softmax(output, dim=1)
    smsigned = (sm + padding + 1e-25 + epsilons * (1 + phi)) /                (1 + (torch.sum(epsilons[0]) + padding + 1e-25))

    if wmidx:
        selected = torch.isin(argm, torch.tensor(wmidx, device=device)) &                    (sx.reshape(-1) < sub)
        sm[selected]        = 0
        smsigned[~selected] = 0
        smsigned += sm

    return smsigned


# =============================================================================
# _build_wm_target  — ground-truth WM distribution for explicit supervision
# =============================================================================
def _build_wm_target(t_flat, embs, task, vec, key, skey, k, epsilon,
                     N, device, tid, wmidx, sub):
    """
    Computes the exact same watermarked distribution as softmax_signal_wm
    but returns it as a supervised target for the student's explicit WM loss.

    Returns:
        mask    : [B_flat] bool  — positions selected for watermarking
        target  : [M, N]  float — target WM distribution at those positions
        argm_sel: [M]            — teacher argmax at those positions
    """
    # Phase computation — identical to softmax_signal_wm
    if task in ('pos', 'ner'):
        x  = torch.matmul(vec[embs.reshape(-1, 1)], key)
        sx = torch.matmul(vec[embs.reshape(-1, 1)], skey)
    else:
        x  = torch.matmul(vec[embs[:, tid].reshape(-1, 1)], key)
        sx = torch.matmul(vec[embs[:, tid].reshape(-1, 1)], skey)

    x  = torch.distributions.Normal(0, 1).cdf(x  / np.sqrt(key.shape[0]  / 3))
    sx = torch.distributions.Normal(0, 1).cdf(sx / np.sqrt(skey.shape[0] / 3))

    argm = torch.argmax(t_flat, dim=1)

    # Selection mask — identical to softmax_signal_wm
    if wmidx:
        mask = torch.isin(argm, torch.tensor(wmidx, device=device)) &                (sx.reshape(-1) < sub)
    else:
        mask = sx.reshape(-1) < sub

    M = int(mask.sum().item())
    if M == 0:
        return mask, None, None

    x_sel    = x[mask]         # [M, 1]
    argm_sel = argm[mask]      # [M]
    idx_sel  = torch.arange(M, device=device)

    # Watermark signal — identical formula to softmax_signal_wm
    phases = torch.tensor([np.pi] * (M * N)).view(-1, N).to(device)
    phases[idx_sel, argm_sel] = 0.0
    phi = torch.cos(k * x_sel + phases)                         # [M, N]

    epsilons = torch.tensor([epsilon / (N - 1)] * (M * N)).view(-1, N).to(device)
    epsilons[idx_sel, argm_sel] = epsilon

    t_sm = F.softmax(t_flat[mask], dim=1).detach()
    target = ((t_sm + 1e-25 + epsilons * (1 + phi)) /
              (1 + torch.sum(epsilons[0]) + 1e-25)).detach()

    return mask, target, argm_sel


# =============================================================================
# watermark_student_loss
# =============================================================================
# Uses KL divergence (more sensitive than MSE for subtle probability patterns)
# with adaptive lambda scaled to CE magnitude.
# =============================================================================
def watermark_student_loss(s_flat, t_flat, embs, task,
                            vec, key, skey, k, epsilon,
                            num_classes, device,
                            tid=0, wmidx=[], sub=1.0, wm_lambda=1.0,
                            ce_loss_val=None, target_ratio=0.3):
    """
    Explicit WM supervision for the student.

    s_flat       : student logits [B_flat, N]
    t_flat       : teacher logits [B_flat, N]
    ce_loss_val  : CE loss value from same step — enables adaptive lambda.
                   Pass None to use fixed wm_lambda.
    target_ratio : KL term targets this fraction of CE (default 0.3).
    """
    N = num_classes
    mask, target, _ = _build_wm_target(
        t_flat, embs, task, vec, key, skey, k, epsilon, N, device, tid, wmidx, sub)

    if target is None:
        return torch.tensor(0.0, device=device, requires_grad=False)

    s_log_prob = F.log_softmax(s_flat[mask], dim=1)   # [M, N]
    kl_loss    = F.kl_div(s_log_prob, target, reduction='batchmean')

    # ── adaptive lambda ────────────────────────────────────────────────────
    if ce_loss_val is not None:
        ce_val = ce_loss_val.item() if isinstance(ce_loss_val, torch.Tensor) \
                 else float(ce_loss_val)
        kl_val = kl_loss.item()
        if kl_val > 1e-12:
            adaptive_lambda = (target_ratio * ce_val) / kl_val
            adaptive_lambda = max(0.5 * wm_lambda, min(10.0 * wm_lambda, adaptive_lambda))
        else:
            adaptive_lambda = wm_lambda
    else:
        adaptive_lambda = wm_lambda

    return kl_loss * adaptive_lambda


# =============================================================================
# _build_teacher_wm_target
# =============================================================================
# For teacher amplification we need a FIXED reference distribution that the
# teacher is trained TOWARD — NOT the teacher's own current output (that was
# degenerate: gradient = 0).  We generate the reference from a *scaled-up*
# epsilon that produces a stronger cosine pattern.
# =============================================================================
def _build_teacher_wm_target(logits_flat, embs, task, vec, key, skey,
                              k, epsilon_amp, N, device, tid, wmidx, sub):
    """
    Like _build_wm_target but uses epsilon_amp (amplified epsilon, e.g. 0.4-0.6)
    and bases the target on the current logits (which may be *from the teacher*
    at the start of the step, before the backward pass).

    The reference distribution is computed ONCE from detached logits so it
    serves as a stable regression target during the forward/backward pass.
    """
    with torch.no_grad():
        return _build_wm_target(logits_flat.detach(), embs, task,
                                 vec, key, skey, k, epsilon_amp,
                                 N, device, tid, wmidx, sub)


# =============================================================================
# Teacher training
# =============================================================================
def train_teacher(model, iterator, optimizer, scheduler, criterion, task,
                  device, wm_amplify=False, vec=None, key=None, skey=None,
                  k=16.0, epsilon=0.2, tid=0, wmidx=[], sub=1.0,
                  wm_lambda=2.0):
    """
    When wm_amplify=True the teacher is regularised to produce outputs that
    already closely match the DRW target distribution (with amplified epsilon).
    This pre-embeds a stronger WM pattern in the teacher's soft labels so that
    low-capacity students (TinyBERT) absorb it during distillation.

    KEY FIX: the WM target is built from DETACHED logits (fixed reference),
    not from the live logits — preventing the degenerate gradient=0 situation.
    """
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss = 0
    epoch_pred = []
    epoch_label = []

    if wm_amplify:
        assert vec is not None and key is not None and skey is not None, \
            "wm_amplify=True requires vec, key, skey."
        vec_t  = torch.tensor(vec,  dtype=torch.float32).to(device)
        key_t  = torch.tensor(key,  dtype=torch.float32).to(device)
        skey_t = torch.tensor(skey, dtype=torch.float32).to(device)
        # Amplified epsilon: make the teacher's cosine pattern 2× stronger
        epsilon_amp = min(epsilon * 2.5, 0.45)

    model.train()

    for batch in tqdm(iterator):
        optimizer.zero_grad()
        label = batch['labels'].to(device)

        if task == 'imdb':
            input_id = batch['ids']['input_ids'].squeeze(1).to(device)
            mask_att = batch['ids']['attention_mask'].to(device)
            pred     = model(input_id, mask_att)
            embs     = input_id
        elif task in ('pos', 'ner'):
            text = batch['ids'].to(device)
            pred = model(text)
            embs = text
        elif task in GLUE_TASKS:
            input_id = batch['ids'].squeeze(1).to(device)
            mask_att = batch['atts'].to(device)
            pred     = model(input_id, mask_att)
            embs     = input_id
        else:
            raise ValueError("Task not defined.")

        pred_flat  = pred.view(-1, pred.shape[-1])
        label_flat = label.view(-1)
        ce_loss    = criterion(pred_flat, label_flat)
        N          = pred_flat.shape[-1]

        if wm_amplify:
            # Build target from DETACHED logits (fixed reference, non-zero gradient)
            mask, target, _ = _build_teacher_wm_target(
                pred_flat, embs, task, vec_t, key_t, skey_t,
                k, epsilon_amp, N, device, tid, wmidx, sub)

            if target is not None:
                s_log  = F.log_softmax(pred_flat[mask], dim=1)
                kl     = F.kl_div(s_log, target, reduction='batchmean')

                # Adaptive scaling: WM term ≈ 20% of CE
                ce_val = ce_loss.item()
                kl_val = kl.item()
                if kl_val > 1e-12:
                    lam = min(wm_lambda, (0.2 * ce_val) / kl_val)
                    lam = max(lam, wm_lambda * 0.1)
                else:
                    lam = wm_lambda
                loss = ce_loss + lam * kl
            else:
                loss = ce_loss
        else:
            loss = ce_loss

        epoch_label += label_flat.detach().cpu().tolist()
        epoch_pred  += pred_flat.argmax(dim=-1).detach().cpu().tolist()
        epoch_loss  += loss.item()

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    return epoch_loss / len(iterator), epoch_pred, epoch_label


# =============================================================================
# Student training — soft labels, NO watermark
# =============================================================================
def train_student_soft(student_model, teacher_model, iterator, optimizer,
                       scheduler, criterion, task, num_class, device):
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss = 0
    epoch_pred = []
    epoch_label = []
    student_model.train()

    for batch in tqdm(iterator):
        optimizer.zero_grad()
        true_label = batch['labels'].to(device)

        if task == 'imdb':
            input_id = batch['ids']['input_ids'].squeeze(1).to(device)
            mask     = batch['ids']['attention_mask'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                label = torch.softmax(teacher_model(input_id, mask), dim=-1)
        elif task in ('pos', 'ner'):
            text = batch['ids'].to(device)
            pred = student_model(text)
            with torch.no_grad():
                label = torch.softmax(teacher_model(text), dim=-1)
        elif task in GLUE_TASKS:
            input_id = batch['ids'].squeeze(1).to(device)
            mask     = batch['atts'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                label = torch.softmax(teacher_model(input_id, mask), dim=-1)
        else:
            raise ValueError("Task not defined.")

        pred       = pred.view(-1, pred.shape[-1])
        label      = label.view(-1, pred.shape[-1])
        true_label = true_label.view(-1)
        loss = criterion(pred, label, true_label)

        epoch_label += label.argmax(dim=-1)[true_label != -100].detach().cpu().tolist()
        epoch_pred  += pred.argmax(dim=-1)[true_label != -100].detach().cpu().tolist()
        epoch_loss  += loss.item()

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    return epoch_loss / len(iterator), epoch_pred, epoch_label


# =============================================================================
# Student training — hard labels, NO watermark
# =============================================================================
def train_student_hard(student_model, teacher_model, iterator, optimizer,
                       scheduler, criterion, task, num_class, device):
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss = 0
    epoch_pred = []
    epoch_label = []
    student_model.train()

    for batch in tqdm(iterator):
        optimizer.zero_grad()
        true_label = batch['labels'].to(device)

        if task == 'imdb':
            input_id = batch['ids']['input_ids'].squeeze(1).to(device)
            mask     = batch['ids']['attention_mask'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                label = torch.softmax(teacher_model(input_id, mask), dim=-1)
        elif task in ('pos', 'ner'):
            text = batch['ids'].to(device)
            pred = student_model(text)
            with torch.no_grad():
                label = torch.softmax(teacher_model(text), dim=-1)
        elif task in GLUE_TASKS:
            input_id = batch['ids'].squeeze(1).to(device)
            mask     = batch['atts'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                label = torch.softmax(teacher_model(input_id, mask), dim=-1)
        else:
            raise ValueError("Task not defined.")

        pred       = pred.view(-1, pred.shape[-1])
        label      = label.view(-1, label.shape[-1])
        true_label = true_label.view(-1)

        n_tokens   = label.shape[0]
        hard_label = torch.empty(n_tokens, dtype=torch.int64, device=device)
        label_np   = label.cpu().numpy().astype(np.float64)
        for idx in range(n_tokens):
            p = label_np[idx]; p /= p.sum()
            hard_label[idx] = int(np.random.choice(num_class, p=p))

        loss = criterion(pred, hard_label)

        epoch_label += hard_label[true_label != -100].detach().cpu().tolist()
        epoch_pred  += pred.argmax(dim=-1)[true_label != -100].detach().cpu().tolist()
        epoch_loss  += loss.item()

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    return epoch_loss / len(iterator), epoch_pred, epoch_label


# =============================================================================
# Student training — soft labels WITH watermark
# =============================================================================
def train_student_soft_wm(student_model, teacher_model, vec, key, skey,
                           iterator, optimizer, scheduler, criterion, task,
                           num_class, device, k=0.5, epsilon=0.2, tid=0,
                           wmidx=[], sub=1.0):
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss = 0
    epoch_pred = []
    epoch_label = []
    vec_t  = torch.tensor(vec,  dtype=torch.float32).to(device)
    key_t  = torch.tensor(key,  dtype=torch.float32).to(device)
    skey_t = torch.tensor(skey, dtype=torch.float32).to(device)
    student_model.train()

    for batch in tqdm(iterator):
        optimizer.zero_grad()
        true_label = batch['labels'].to(device)

        if task == 'imdb':
            input_id = batch['ids']['input_ids'].squeeze(1).to(device)
            mask     = batch['ids']['attention_mask'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                label = softmax_signal_wm(teacher_model(input_id, mask),
                            input_id, task, vec_t, key_t, skey_t,
                            k, epsilon, num_classes=num_class, device=device,
                            tid=tid, wmidx=wmidx, sub=sub)
        elif task in ('pos', 'ner'):
            text = batch['ids'].to(device)
            pred = student_model(text)
            with torch.no_grad():
                label = softmax_signal_wm(teacher_model(text),
                            text, task, vec_t, key_t, skey_t,
                            k, epsilon, num_classes=num_class, device=device,
                            wmidx=wmidx, sub=sub)
        elif task in GLUE_TASKS:
            input_id = batch['ids'].squeeze(1).to(device)
            mask     = batch['atts'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                label = softmax_signal_wm(teacher_model(input_id, mask),
                            input_id, task, vec_t, key_t, skey_t,
                            k, epsilon, num_classes=num_class, device=device,
                            tid=tid, wmidx=wmidx, sub=sub)
        else:
            raise ValueError("Task not defined.")

        pred       = pred.view(-1, pred.shape[-1])
        label      = label.view(-1, pred.shape[-1])
        true_label = true_label.view(-1)
        loss = criterion(pred, label, true_label)

        epoch_label += label.argmax(dim=-1)[true_label != -100].detach().cpu().tolist()
        epoch_pred  += pred.argmax(dim=-1)[true_label != -100].detach().cpu().tolist()
        epoch_loss  += loss.item()

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    return epoch_loss / len(iterator), epoch_pred, epoch_label


# =============================================================================
# Student training — hard labels WITH watermark (implicit, original style)
# =============================================================================
def train_student_hard_wm(student_model, teacher_model, vec, key, skey,
                           iterator, optimizer, scheduler, criterion, task,
                           num_class, device, k=0.5, epsilon=0.2, tid=0,
                           wmidx=[], sub=1.0):
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss = 0
    epoch_pred = []
    epoch_label = []
    vec_t  = torch.tensor(vec,  dtype=torch.float32).to(device)
    key_t  = torch.tensor(key,  dtype=torch.float32).to(device)
    skey_t = torch.tensor(skey, dtype=torch.float32).to(device)
    student_model.train()

    for batch in tqdm(iterator):
        optimizer.zero_grad()
        true_label = batch['labels'].to(device)

        if task == 'imdb':
            input_id = batch['ids']['input_ids'].squeeze(1).to(device)
            mask     = batch['ids']['attention_mask'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                t_logits = teacher_model(input_id, mask)
                label    = softmax_signal_wm(t_logits, input_id, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               tid=tid, wmidx=wmidx, sub=sub)
        elif task in ('pos', 'ner'):
            text = batch['ids'].to(device)
            pred = student_model(text)
            with torch.no_grad():
                t_logits = teacher_model(text)
                label    = softmax_signal_wm(t_logits, text, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               wmidx=wmidx, sub=sub)
        elif task in GLUE_TASKS:
            input_id = batch['ids'].squeeze(1).to(device)
            mask     = batch['atts'].to(device)
            pred     = student_model(input_id, mask)
            with torch.no_grad():
                t_logits = teacher_model(input_id, mask)
                label    = softmax_signal_wm(t_logits, input_id, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               tid=tid, wmidx=wmidx, sub=sub)
        else:
            raise ValueError("Task not defined.")

        pred_flat  = pred.view(-1, pred.shape[-1])
        lbl_flat   = label.view(-1, label.shape[-1])
        true_flat  = true_label.view(-1)

        n_tokens   = lbl_flat.shape[0]
        hard_label = torch.empty(n_tokens, dtype=torch.int64, device=device)
        lbl_np     = lbl_flat.cpu().numpy().astype(np.float64)
        for idx in range(n_tokens):
            p = lbl_np[idx]; p /= p.sum()
            hard_label[idx] = int(np.random.choice(num_class, p=p))

        loss = criterion(pred_flat, hard_label)

        epoch_label += hard_label[true_flat != -100].detach().cpu().tolist()
        epoch_pred  += pred_flat.argmax(dim=-1)[true_flat != -100].detach().cpu().tolist()
        epoch_loss  += loss.item()

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    return epoch_loss / len(iterator), epoch_pred, epoch_label


# =============================================================================
# Student training — hard labels WITH explicit WM supervision
# The primary training path for TinyBERT (--explicit-wm 1)
# =============================================================================
def train_student_hard_wm_explicit(student_model, teacher_model, vec, key, skey,
                                    iterator, optimizer, scheduler, criterion,
                                    task, num_class, device,
                                    k=16.0, epsilon=0.2, tid=0,
                                    wmidx=[], sub=1.0, wm_lambda=1.0):
    """
    Explicit WM supervision via KL loss on watermarked positions.
    Works for both BERT and TinyBERT, and for all tasks including N=2.

    wm_lambda: base weight — 1.0 is a good default.
    For TinyBERT on binary tasks start at 2.0; increase to 5.0 if Psnr is low.
    """
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss    = 0
    epoch_loss_ce = 0
    epoch_loss_wm = 0
    epoch_pred    = []
    epoch_label   = []

    vec_t  = torch.tensor(vec,  dtype=torch.float32).to(device)
    key_t  = torch.tensor(key,  dtype=torch.float32).to(device)
    skey_t = torch.tensor(skey, dtype=torch.float32).to(device)

    student_model.train()

    for batch in tqdm(iterator):
        optimizer.zero_grad()
        true_label = batch['labels'].to(device)

        if task == 'imdb':
            input_id = batch['ids']['input_ids'].squeeze(1).to(device)
            att_mask = batch['ids']['attention_mask'].to(device)
            pred     = student_model(input_id, att_mask)
            embs     = input_id
            with torch.no_grad():
                t_logits = teacher_model(input_id, att_mask)
                label    = softmax_signal_wm(t_logits, embs, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               tid=tid, wmidx=wmidx, sub=sub)
        elif task in ('pos', 'ner'):
            text  = batch['ids'].to(device)
            pred  = student_model(text)
            embs  = text
            with torch.no_grad():
                t_logits = teacher_model(text)
                label    = softmax_signal_wm(t_logits, embs, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               wmidx=wmidx, sub=sub)
        elif task in GLUE_TASKS:
            input_id = batch['ids'].squeeze(1).to(device)
            att_mask = batch['atts'].to(device)
            pred     = student_model(input_id, att_mask)
            embs     = input_id
            with torch.no_grad():
                t_logits = teacher_model(input_id, att_mask)
                label    = softmax_signal_wm(t_logits, embs, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               tid=tid, wmidx=wmidx, sub=sub)
        else:
            raise ValueError("Task not defined.")

        pred_flat = pred.view(-1, pred.shape[-1])
        t_flat    = t_logits.view(-1, t_logits.shape[-1])
        lbl_flat  = label.view(-1, label.shape[-1])
        true_flat = true_label.view(-1)

        # ── CE loss on hard-sampled watermarked labels ─────────────────────
        n_tokens   = lbl_flat.shape[0]
        hard_label = torch.empty(n_tokens, dtype=torch.int64, device=device)
        lbl_np     = lbl_flat.cpu().numpy().astype(np.float64)
        for i in range(n_tokens):
            p = lbl_np[i]; p /= p.sum()
            hard_label[i] = int(np.random.choice(num_class, p=p))

        ce_loss = criterion(pred_flat, hard_label)

        # ── explicit WM loss: KL on watermarked positions ──────────────────
        wm_loss = watermark_student_loss(
            s_flat=pred_flat, t_flat=t_flat,
            embs=embs, task=task,
            vec=vec_t, key=key_t, skey=skey_t,
            k=k, epsilon=epsilon,
            num_classes=num_class,
            device=device,
            tid=tid, wmidx=wmidx, sub=sub,
            wm_lambda=wm_lambda,
            ce_loss_val=ce_loss,
            target_ratio=0.3
        )

        loss = ce_loss + wm_loss

        epoch_label   += hard_label[true_flat != -100].detach().cpu().tolist()
        epoch_pred    += pred_flat.argmax(dim=-1)[true_flat != -100].detach().cpu().tolist()
        epoch_loss    += loss.item()
        epoch_loss_ce += ce_loss.item()
        epoch_loss_wm += wm_loss.item() if isinstance(wm_loss, torch.Tensor) else 0.0

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    n = len(iterator)
    print(f"  [WM-explicit] CE: {epoch_loss_ce/n:.4f} | WM-KL: {epoch_loss_wm/n:.6f}")
    return epoch_loss / n, epoch_pred, epoch_label


# =============================================================================
# Student training — soft labels WITH explicit WM supervision
# =============================================================================
def train_student_soft_wm_explicit(student_model, teacher_model, vec, key, skey,
                                    iterator, optimizer, scheduler, criterion,
                                    task, num_class, device,
                                    k=16.0, epsilon=0.2, tid=0,
                                    wmidx=[], sub=1.0, wm_lambda=1.0):
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss    = 0
    epoch_loss_ce = 0
    epoch_loss_wm = 0
    epoch_pred    = []
    epoch_label   = []

    vec_t  = torch.tensor(vec,  dtype=torch.float32).to(device)
    key_t  = torch.tensor(key,  dtype=torch.float32).to(device)
    skey_t = torch.tensor(skey, dtype=torch.float32).to(device)

    student_model.train()

    for batch in tqdm(iterator):
        optimizer.zero_grad()
        true_label = batch['labels'].to(device)

        if task == 'imdb':
            input_id = batch['ids']['input_ids'].squeeze(1).to(device)
            att_mask = batch['ids']['attention_mask'].to(device)
            pred     = student_model(input_id, att_mask)
            embs     = input_id
            with torch.no_grad():
                t_logits = teacher_model(input_id, att_mask)
                label    = softmax_signal_wm(t_logits, embs, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               tid=tid, wmidx=wmidx, sub=sub)
        elif task in ('pos', 'ner'):
            text = batch['ids'].to(device)
            pred = student_model(text)
            embs = text
            with torch.no_grad():
                t_logits = teacher_model(text)
                label    = softmax_signal_wm(t_logits, embs, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               wmidx=wmidx, sub=sub)
        elif task in GLUE_TASKS:
            input_id = batch['ids'].squeeze(1).to(device)
            att_mask = batch['atts'].to(device)
            pred     = student_model(input_id, att_mask)
            embs     = input_id
            with torch.no_grad():
                t_logits = teacher_model(input_id, att_mask)
                label    = softmax_signal_wm(t_logits, embs, task,
                               vec_t, key_t, skey_t, k, epsilon,
                               num_classes=num_class, device=device,
                               tid=tid, wmidx=wmidx, sub=sub)
        else:
            raise ValueError("Task not defined.")

        pred_flat = pred.view(-1, pred.shape[-1])
        t_flat    = t_logits.view(-1, t_logits.shape[-1])
        lbl_flat  = label.view(-1, pred_flat.shape[-1])
        true_flat = true_label.view(-1)

        ce_loss = criterion(pred_flat, lbl_flat, true_flat)

        wm_loss = watermark_student_loss(
            s_flat=pred_flat, t_flat=t_flat,
            embs=embs, task=task,
            vec=vec_t, key=key_t, skey=skey_t,
            k=k, epsilon=epsilon, num_classes=num_class,
            device=device, tid=tid, wmidx=wmidx, sub=sub,
            wm_lambda=wm_lambda,
            ce_loss_val=ce_loss,
            target_ratio=0.3
        )

        loss = ce_loss + wm_loss

        epoch_label   += lbl_flat.argmax(dim=-1)[true_flat != -100].detach().cpu().tolist()
        epoch_pred    += pred_flat.argmax(dim=-1)[true_flat != -100].detach().cpu().tolist()
        epoch_loss    += loss.item()
        epoch_loss_ce += ce_loss.item()
        epoch_loss_wm += wm_loss.item() if isinstance(wm_loss, torch.Tensor) else 0.0

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    n = len(iterator)
    print(f"  [WM-explicit] CE: {epoch_loss_ce/n:.4f} | WM-KL: {epoch_loss_wm/n:.6f}")
    return epoch_loss / n, epoch_pred, epoch_label


# =============================================================================
# Evaluation
# =============================================================================
def evaluate(model, iterator, criterion, task, device):
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss = 0
    epoch_pred = []
    epoch_label = []
    model.eval()

    with torch.no_grad():
        for batch in tqdm(iterator):
            label = batch['labels'].to(device)
            if task == 'imdb':
                input_id = batch['ids']['input_ids'].squeeze(1).to(device)
                mask     = batch['ids']['attention_mask'].to(device)
                pred     = model(input_id, mask)
            elif task in ('pos', 'ner'):
                text = batch['ids'].to(device)
                pred = model(text)
            elif task in GLUE_TASKS:
                input_id = batch['ids'].squeeze(1).to(device)
                mask     = batch['atts'].to(device)
                pred     = model(input_id, mask)
            else:
                raise ValueError("Task not defined.")

            pred  = pred.view(-1, pred.shape[-1])
            label = label.view(-1)
            loss  = criterion(pred, label)

            epoch_label += label.detach().cpu().tolist()
            epoch_pred  += pred.argmax(dim=-1).detach().cpu().tolist()
            epoch_loss  += loss.item()

    return epoch_loss / len(iterator), epoch_pred, epoch_label


# =============================================================================
# Teacher hard-accuracy probe
# =============================================================================
def teacher_hard_acc(teacher_model, vec, key, skey, iterator, task,
                     num_class, device, k=6.0, epsilon=0.2, tid=1,
                     wmidx=[], sub=1.0):
    print('Hard version', sub)
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                  "rte", "sst2", "stsb", "wnli"]
    epoch_loss  = 0
    epoch_pred  = []
    epoch_label = []
    vec_t  = torch.tensor(vec,  dtype=torch.float32).to(device)
    key_t  = torch.tensor(key,  dtype=torch.float32).to(device)
    skey_t = torch.tensor(skey, dtype=torch.float32).to(device)
    print('wmidx is', wmidx)

    for batch in tqdm(iterator):
        true_label = batch['labels'].to(device)
        with torch.no_grad():
            if task == 'imdb':
                input_id = batch['ids']['input_ids'].squeeze(1).to(device)
                mask     = batch['ids']['attention_mask'].to(device)
                label = softmax_signal_wm(teacher_model(input_id, mask),
                            input_id, task, vec_t, key_t, skey_t, k, epsilon,
                            num_classes=num_class, device=device,
                            tid=tid, wmidx=wmidx, sub=sub)
            elif task in ('pos', 'ner'):
                text = batch['ids'].to(device)
                label = softmax_signal_wm(teacher_model(text),
                            text, task, vec_t, key_t, skey_t, k, epsilon,
                            num_classes=num_class, device=device,
                            wmidx=wmidx, sub=sub)
            elif task in GLUE_TASKS:
                input_id = batch['ids'].squeeze(1).to(device)
                mask     = batch['atts'].to(device)
                label = softmax_signal_wm(teacher_model(input_id, mask),
                            input_id, task, vec_t, key_t, skey_t, k, epsilon,
                            num_classes=num_class, device=device,
                            tid=tid, wmidx=wmidx, sub=sub)

        label      = label.view(-1, label.shape[-1])
        true_label = true_label.view(-1)

        n_tokens   = label.shape[0]
        hard_label = torch.empty(n_tokens, dtype=torch.int64, device=device)
        label_np   = label.cpu().numpy().astype(np.float64)
        for idx in range(n_tokens):
            p = label_np[idx]; p /= p.sum()
            hard_label[idx] = int(np.random.choice(num_class, p=p))

        epoch_pred  += hard_label[true_label != -100].detach().cpu().tolist()
        epoch_label += true_label[true_label != -100].detach().cpu().tolist()

    return epoch_loss / len(iterator), epoch_pred, epoch_label