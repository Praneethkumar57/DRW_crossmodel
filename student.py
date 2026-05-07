import os
import argparse
import time
import torch
import numpy as np
import json
from evaluate import load
from transformers import AutoTokenizer, AutoModel, BertModel
from transformers import get_linear_schedule_with_warmup
from model import BertClassifier, BertTokenClassifier
from data import load_imdb_data, load_token_data, load_glue_data
from wm import (train_teacher, evaluate,
                train_student_soft, train_student_hard,
                train_student_hard_wm, train_student_soft_wm,
                train_student_hard_wm_explicit, train_student_soft_wm_explicit,
                teacher_hard_acc)
from utils import epoch_time, KLLoss, NpEncoder, POS_LIST, NER_LIST

# ─────────────────────────────────────────────────────────────────────────────
# Arguments
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser("argument for training")
parser.add_argument("--task", type=str,
                    choices=['pos', 'ner', 'imdb', 'sst2', 'mrpc', 'qnli'],
                    default='mrpc')
parser.add_argument("--wm",   type=int, default=1,
                    help="whether to use watermark")
parser.add_argument('--wmidx', type=int, nargs='+', default=None,
                    help="which class idx to embed watermark into. "
                         "Default: auto-selected per task (pos=22, ner=2, others=0). "
                         "Must match --wmidx used in teacher.py and expected by test.py.")
parser.add_argument("--hard", type=int, default=1,
                    help="distillation with hard labels")
parser.add_argument('--tseed', type=int, default=22)
parser.add_argument('--nseed', type=int, default=15)
parser.add_argument("--starti", type=float, default=0.0)
parser.add_argument("--endi",   type=float, default=0.5)
parser.add_argument("--sub",    type=float, default=0.5)
parser.add_argument("--epochs", type=int,   default=20)
parser.add_argument("--lr",     type=float, default=5e-5)
parser.add_argument("--eps",    type=float, default=0.2)
parser.add_argument("--k",      type=float, default=16)
parser.add_argument("--device", type=str,   default='cuda:0')
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--tid",    type=int,   default=2)
parser.add_argument("--output-dir", type=str, default='./output/')
parser.add_argument("--data-dir",   type=str, default='./data/')

# ── NEW: student backbone & explicit-WM options ───────────────────────────
parser.add_argument("--student-model", type=str, default='bert-base-uncased',
                    help="HuggingFace model name for the student backbone. "
                         "E.g. 'bert-base-uncased' (default, original behaviour) "
                         "or 'huawei-noah/TinyBERT_General_4L_312D'.")
parser.add_argument("--explicit-wm", type=int, default=0,
                    help="1 = use explicit WM-MSE supervision loss during "
                         "student training. REQUIRED for cross-architecture "
                         "students (TinyBERT, DistilBERT, etc.). "
                         "0 = original implicit hard/soft-label distillation "
                         "(use for same-arch BERT student).")
parser.add_argument("--wm-lambda", type=float, default=1.0,
                    help="Weight of the explicit WM-MSE loss term. "
                         "1.0 is a good start; increase to 3-5 if Psnr "
                         "is still below 15 after training.")

args = parser.parse_args()

# =============================================================================
# Auto-select wmidx per task if not explicitly provided
# These MUST match test.py's TASK_CFG — do not change independently.
# =============================================================================
TASK_WMIDX_DEFAULT = {
    'pos': [22],   # "NN" (noun) — most frequent POS tag, ~20% of all tokens
    'ner': [2],    # "B-PER" — most reliably predicted NER tag
    'imdb': [0], 'sst2': [0], 'mrpc': [0], 'qnli': [0],
    'rte': [0], 'cola': [0], 'wnli': [0], 'qqp': [0], 'mnli': [0],
}
if args.wmidx is None:
    args.wmidx = TASK_WMIDX_DEFAULT.get(args.task, [0])
    print(f"Auto-selected --wmidx {args.wmidx} for task '{args.task}'")

# =============================================================================
# VALIDATION: catch wmidx out-of-range before training starts
# =============================================================================
_TASK_N_CLS = {
    'imdb': 2, 'sst2': 2, 'mrpc': 2, 'qnli': 2, 'rte': 2, 'wnli': 2,
    'cola': 2, 'qqp': 2, 'stsb': 1, 'mnli': 3, 'mnli-mm': 3,
    'ner': 9, 'pos': 47,
}
_n = _TASK_N_CLS.get(args.task, 2)
for _i in args.wmidx:
    if _i >= _n:
        raise ValueError(
            f"--wmidx {args.wmidx} has index {_i} but '{args.task}' only has "
            f"{_n} classes (0..{_n-1}). "
            f"Expected: --wmidx {TASK_WMIDX_DEFAULT.get(args.task, [0])}"
        )

# ─────────────────────────────────────────────────────────────────────────────
# Derived paths & logging
# ─────────────────────────────────────────────────────────────────────────────
save_prefix = (f"{args.output_dir}{args.task}"
               f"_wm-{args.wm}_hard-{args.hard}"
               f"_eps-{args.eps}_k-{args.k}"
               f"_tseed-{args.tseed}_nseed-{args.nseed}"
               f"_sub-{args.sub}_epochs-{args.epochs}")

print(args)
print(save_prefix + f"_wmidx-{args.wmidx}")
print(f"Student backbone : {args.student_model}")
print(f"Explicit WM loss : {bool(args.explicit_wm)}  (wm_lambda={args.wm_lambda})")

torch.manual_seed(args.tseed)
np.random.seed(args.nseed)

# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
tokenizer   = AutoTokenizer.from_pretrained('bert-base-uncased')
GLUE_TASKS  = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
                "rte", "sst2", "stsb", "wnli"]
device      = torch.device(args.device)

if args.task == 'imdb':
    train_dl, valid_dl, test_dl = load_imdb_data(
        args.data_dir, tokenizer, args.batch_size,
        start_i=args.starti, end_i=args.endi)
    cur_num_class = 2
elif args.task == 'pos':
    train_dl, valid_dl, test_dl = load_token_data(
        tokenizer, args.task, args.batch_size,
        start_i=args.starti, end_i=args.endi)
    cur_num_class = 47
elif args.task == 'ner':
    train_dl, valid_dl, test_dl = load_token_data(
        tokenizer, args.task, args.batch_size,
        start_i=args.starti, end_i=args.endi)
    cur_num_class = 9
elif args.task in GLUE_TASKS:
    train_dl, valid_dl, test_dl = load_glue_data(
        tokenizer, args.task, args.batch_size,
        start_i=args.starti, end_i=args.endi)
    cur_num_class = (3 if args.task.startswith("mnli")
                     else 1 if args.task == "stsb" else 2)
else:
    raise ValueError("Unknown task.")

# ─────────────────────────────────────────────────────────────────────────────
# Teacher model  (always BERT-base, loaded from teacher.pt)
# ─────────────────────────────────────────────────────────────────────────────
teacher_bert = BertModel.from_pretrained('bert-base-uncased')
if args.task in ('imdb',) or args.task in GLUE_TASKS:
    teacher_model = BertClassifier(teacher_bert, num_class=cur_num_class).to(device)
elif args.task == 'pos':
    teacher_model = BertTokenClassifier(teacher_bert, num_class=47).to(device)
elif args.task == 'ner':
    teacher_model = BertTokenClassifier(teacher_bert, num_class=9).to(device)

teacher_model.load_state_dict(
    torch.load(f"{args.output_dir}{args.task}_teacher.pt",
               map_location=args.device))
print(f"Loaded teacher from {args.output_dir}{args.task}_teacher.pt")
teacher_model.eval()

# ─────────────────────────────────────────────────────────────────────────────
# Student model  (flexible backbone via --student-model)
# ─────────────────────────────────────────────────────────────────────────────
student_backbone = AutoModel.from_pretrained(args.student_model)
student_hidden   = student_backbone.config.hidden_size   # 768 BERT / 312 TinyBERT

# FlexibleClassifier works for any hidden size
import torch.nn as nn
class FlexibleClassifier(nn.Module):
    """Sequence or token classifier that works for any backbone hidden size."""
    def __init__(self, backbone, hidden_size, num_class, token_level=False):
        super().__init__()
        self.backbone    = backbone
        self.token_level = token_level
        self.dropout     = nn.Dropout(0.1)
        self.fc          = nn.Linear(hidden_size, num_class)

    def forward(self, input_ids, attention_mask=None):
        out = self.backbone(input_ids, attention_mask=attention_mask)
        if self.token_level:
            # use all token hidden states
            hidden = out.last_hidden_state          # [B, T, H]
        else:
            # use [CLS] token
            hidden = out.last_hidden_state[:, 0, :] # [B, H]
        return self.fc(self.dropout(hidden))

is_token_task = args.task in ('pos', 'ner')
student_model = FlexibleClassifier(
    student_backbone,
    hidden_size=student_hidden,
    num_class=cur_num_class,
    token_level=is_token_task
).to(device)

print(f"Student hidden size : {student_hidden}")
print(f"Student num classes : {cur_num_class}")

# ─────────────────────────────────────────────────────────────────────────────
# Loss / optimizer
# ─────────────────────────────────────────────────────────────────────────────
if args.hard:
    criterion = torch.nn.CrossEntropyLoss()
else:
    criterion = KLLoss(num_classes=cur_num_class)

optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.lr)
scheduler = None

# ─────────────────────────────────────────────────────────────────────────────
# Watermark keys
# STRATEGY: load the teacher keys if available (same file teacher.py saves).
# This guarantees training and detection use IDENTICAL keys.
# Fallback: isolated RandomState(nseed) — not affected by load order.
# Either way, keys are saved alongside the student checkpoint for test.py.
# ─────────────────────────────────────────────────────────────────────────────
_teacher_key_path = args.output_dir + args.task + '_teacher_key.npz'
if os.path.exists(_teacher_key_path):
    print(f"Loading teacher keys from {_teacher_key_path}")
    _kdata = np.load(_teacher_key_path)
    key = _kdata['key']
    vec = _kdata['vec']
else:
    print(f"Teacher key not found at {_teacher_key_path}, generating with RandomState({args.nseed})")
    _key_rng = np.random.RandomState(args.nseed)
    key = _key_rng.rand(128)
    vec = _key_rng.randn(30522, 128)

skey = np.load('select_key.npy')

# Save alongside student checkpoint so test.py can reload exact keys
_key_save_path = save_prefix + "_student_key.npz"
np.savez(_key_save_path, key=key, vec=vec)
print(f"Student keys saved to {_key_save_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────
log_history = []

for epoch in range(args.epochs):
    start_time = time.time()

    if args.wm:
        if args.explicit_wm:
            # ── NEW: explicit WM supervision (needed for TinyBERT etc.) ──
            if args.hard:
                train_loss, train_pred, train_labels = \
                    train_student_hard_wm_explicit(
                        student_model, teacher_model, vec, key, skey,
                        train_dl, optimizer, scheduler, criterion,
                        args.task, cur_num_class, device,
                        k=args.k, epsilon=args.eps, tid=args.tid,
                        wmidx=args.wmidx, sub=args.sub,
                        wm_lambda=args.wm_lambda)
            else:
                train_loss, train_pred, train_labels = \
                    train_student_soft_wm_explicit(
                        student_model, teacher_model, vec, key, skey,
                        train_dl, optimizer, scheduler, criterion,
                        args.task, cur_num_class, device,
                        k=args.k, epsilon=args.eps, tid=args.tid,
                        wmidx=args.wmidx, sub=args.sub,
                        wm_lambda=args.wm_lambda)
        else:
            # ── original implicit distillation (BERT student) ─────────────
            if args.hard:
                train_loss, train_pred, train_labels = \
                    train_student_hard_wm(
                        student_model, teacher_model, vec, key, skey,
                        train_dl, optimizer, scheduler, criterion,
                        args.task, cur_num_class, device,
                        k=args.k, epsilon=args.eps, tid=args.tid,
                        wmidx=args.wmidx, sub=args.sub)
            else:
                train_loss, train_pred, train_labels = \
                    train_student_soft_wm(
                        student_model, teacher_model, vec, key, skey,
                        train_dl, optimizer, scheduler, criterion,
                        args.task, cur_num_class, device,
                        k=args.k, epsilon=args.eps, tid=args.tid,
                        wmidx=args.wmidx, sub=args.sub)
    else:
        if args.hard:
            train_loss, train_pred, train_labels = \
                train_student_hard(student_model, teacher_model, train_dl,
                                   optimizer, scheduler, criterion,
                                   args.task, cur_num_class, device)
        else:
            train_loss, train_pred, train_labels = \
                train_student_soft(student_model, teacher_model, train_dl,
                                   optimizer, scheduler, criterion,
                                   args.task, cur_num_class, device)

    # ── validation ─────────────────────────────────────────────────────────
    eval_criterion = torch.nn.CrossEntropyLoss()
    valid_loss, valid_pred, valid_labels = evaluate(
        student_model, valid_dl, eval_criterion, args.task, device)

    end_time = time.time()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)

    torch.save(student_model.state_dict(), save_prefix + ".pt")
    print(save_prefix + f"_wmidx-{args.wmidx}")

    # ── metrics ────────────────────────────────────────────────────────────
    if args.task == 'imdb':
        metric = load("accuracy")
        train_acc = metric.compute(references=train_labels,
                                   predictions=train_pred)['accuracy']
        valid_acc = metric.compute(references=valid_labels,
                                   predictions=valid_pred)['accuracy']

    elif args.task in ('pos', 'ner'):
        label_list = POS_LIST if args.task == 'pos' else NER_LIST
        metric = load("seqeval")
        train_pred_list  = [[label_list[p]
                              for (p, l) in zip(train_pred, train_labels)
                              if l != -100]]
        train_label_list = [[label_list[l]
                              for (p, l) in zip(train_pred, train_labels)
                              if l != -100]]
        valid_pred_list  = [[label_list[p]
                              for (p, l) in zip(valid_pred, valid_labels)
                              if l != -100]]
        valid_label_list = [[label_list[l]
                              for (p, l) in zip(valid_pred, valid_labels)
                              if l != -100]]
        train_acc = metric.compute(predictions=train_pred_list,
                                   references=train_label_list)["overall_f1"]
        valid_acc = metric.compute(predictions=valid_pred_list,
                                   references=valid_label_list)["overall_f1"]

    elif args.task in GLUE_TASKS:
        actual_task = "mnli" if args.task == "mnli-mm" else args.task
        metric = load("glue", actual_task)
        train_acc = metric.compute(references=train_labels,
                                   predictions=train_pred)['accuracy']
        valid_acc = metric.compute(references=valid_labels,
                                   predictions=valid_pred)['accuracy']
    else:
        raise ValueError("Unknown task.")

    print(f'Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s')
    print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%')
    print(f'\t Val. Loss: {valid_loss:.3f} |  Val. Acc: {valid_acc*100:.2f}%')
    log_history.append({
        "Training": f"Epoch:{epoch+1:02} "
                    f"Train Loss:{train_loss:.4f} Train Acc:{train_acc:.4f} "
                    f"Valid Loss:{valid_loss:.4f} Valid Acc:{valid_acc:.4f}"
    })

# ─────────────────────────────────────────────────────────────────────────────
# Final evaluation
# ─────────────────────────────────────────────────────────────────────────────
torch.save(student_model.state_dict(), save_prefix + ".pt")

eval_criterion = torch.nn.CrossEntropyLoss()
test_iterator  = valid_dl if args.task in ('sst2', 'mrpc') else test_dl

student_loss, student_pred, student_labels = evaluate(
    student_model, test_iterator, eval_criterion, args.task, device)
teacher_loss, teacher_pred, teacher_labels = evaluate(
    teacher_model, test_iterator, eval_criterion, args.task, device)

if args.task == 'imdb':
    metric         = load("accuracy")
    student_result = metric.compute(references=student_labels,
                                    predictions=student_pred)
    teacher_result = metric.compute(references=teacher_labels,
                                    predictions=teacher_pred)
elif args.task in ('pos', 'ner'):
    label_list = POS_LIST if args.task == 'pos' else NER_LIST
    metric     = load("seqeval")
    student_result = metric.compute(
        predictions=[[label_list[p] for (p,l) in zip(student_pred, student_labels) if l != -100]],
        references= [[label_list[l] for (p,l) in zip(student_pred, student_labels) if l != -100]])
    teacher_result = metric.compute(
        predictions=[[label_list[p] for (p,l) in zip(teacher_pred, teacher_labels) if l != -100]],
        references= [[label_list[l] for (p,l) in zip(teacher_pred, teacher_labels) if l != -100]])
elif args.task in GLUE_TASKS:
    actual_task    = "mnli" if args.task == "mnli-mm" else args.task
    metric         = load("glue", actual_task)
    student_result = metric.compute(references=student_labels,
                                    predictions=student_pred)
    teacher_result = metric.compute(references=teacher_labels,
                                    predictions=teacher_pred)
else:
    raise ValueError("Unknown task.")

print('Student result:', student_result)
print('Teacher result:', teacher_result)

test_results = {}
if args.hard:
    test_loss, test_pred, test_labels = teacher_hard_acc(
        teacher_model, vec, key, skey, test_iterator,
        args.task, cur_num_class, device,
        k=args.k, epsilon=args.eps, tid=args.tid,
        wmidx=args.wmidx)

    if args.task == 'imdb':
        metric_acc   = load("accuracy")
        test_results = metric_acc.compute(references=test_labels,
                                          predictions=test_pred)
    elif args.task in ('pos', 'ner'):
        label_list   = POS_LIST if args.task == 'pos' else NER_LIST
        metric_acc   = load("seqeval")
        test_results = metric_acc.compute(
            predictions=[[label_list[p] for (p,l) in zip(test_pred, test_labels) if l != -100]],
            references= [[label_list[l] for (p,l) in zip(test_pred, test_labels) if l != -100]])
    elif args.task in GLUE_TASKS:
        actual_task  = "mnli" if args.task == "mnli-mm" else args.task
        metric_glue  = load("glue", actual_task)
        test_results = metric_glue.compute(references=test_labels,
                                           predictions=test_pred)
    print('Teacher hard results:', test_results)

log_history.append({
    "Student test": student_result,
    "Teacher test": teacher_result,
    "Teacher hard": test_results
})
json.dump(log_history,
          open(save_prefix + "_log_history.json", "w"),
          indent=4, ensure_ascii=False, cls=NpEncoder)