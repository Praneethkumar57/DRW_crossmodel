import os
import argparse
import time
from tqdm import tqdm
import torch
import numpy as np
from evaluate import load
from transformers import AutoTokenizer, BertModel
from transformers import get_linear_schedule_with_warmup
from model import BertClassifier, BertTokenClassifier
from data import load_imdb_data, load_token_data, load_glue_data
from wm import (train_teacher, evaluate,
                train_student_soft, train_student_hard,
                train_student_hard_wm, train_student_soft_wm,
                train_student_hard_wm_explicit, train_student_soft_wm_explicit,
                teacher_hard_acc)
from utils import epoch_time, POS_LIST, NER_LIST

# =============================================================================
# Argument parsing
# =============================================================================
parser = argparse.ArgumentParser("argument for training")
parser.add_argument("--task", type=str,
                    choices=['pos', 'ner', 'imdb', 'sst2', 'mrpc', 'qnli'],
                    default='sst2', help="which task to run")
parser.add_argument('--seed', type=int, default=22, help='random seed')
parser.add_argument("--epochs", type=int, default=30,
                    help="number of training epochs")
parser.add_argument("--lr", type=float, default=1e-5, help="learning rate")
parser.add_argument("--device", type=str, default='cuda:0',
                    help="cuda device")
parser.add_argument("--batch-size", type=int, default=32,
                    help="batch size for training")
parser.add_argument("--output-dir", type=str, default='./output/',
                    help="path to save model")
parser.add_argument("--data-dir", type=str, default='./data/',
                    help="path to training data")

# ------------------------------------------------------------------
# NEW: watermark-amplification arguments
# ------------------------------------------------------------------
parser.add_argument("--wm-train", type=int, default=1,
                    help="1 = use watermark-amplified teacher training "
                         "(recommended for TinyBERT compatibility), "
                         "0 = original training (BERT student only)")
parser.add_argument("--eps", type=float, default=0.2,
                    help="watermark epsilon (same value used in student.py)")
parser.add_argument("--k", type=float, default=16.0,
                    help="watermark frequency (same value used in student.py)")
parser.add_argument("--sub", type=float, default=0.5,
                    help="data selection ratio for watermarking")
parser.add_argument("--tid", type=int, default=0,
                    help="token id for sentence-level tasks")
parser.add_argument('--wmidx', type=int, nargs='+', default=None,
                    help="target class index/indices to embed watermark into. "
                         "Default: auto-selected per task (pos=22, ner=2, others=0). "
                         "Must match the value used in student.py and expected by test.py.")
parser.add_argument("--amplify-weight", type=float, default=2.0,
                    help="weight for watermark amplification loss. "
                         "Increase (e.g. 3-5) if TinyBERT still fails "
                         "detection; decrease if accuracy drops too much.")

args = parser.parse_args()
print(args)

# Auto-select wmidx FIRST — must happen before validation since default is None
TASK_WMIDX_DEFAULT = {
    'pos': [22],   # "NN" (noun) — most frequent POS tag, ~20% of tokens
    'ner': [2],    # "B-PER" — most reliably predicted NER tag
    'imdb': [0], 'sst2': [0], 'mrpc': [0], 'qnli': [0],
    'rte': [0], 'cola': [0], 'wnli': [0], 'qqp': [0], 'mnli': [0],
}
if args.wmidx is None:
    args.wmidx = TASK_WMIDX_DEFAULT.get(args.task, [0])
    print(f"Auto-selected --wmidx {args.wmidx} for task '{args.task}'")

# VALIDATION: catch wmidx out of range BEFORE wasting GPU hours
TASK_NUM_CLASSES = {
    'imdb': 2, 'sst2': 2, 'mrpc': 2, 'qnli': 2, 'rte': 2, 'wnli': 2,
    'cola': 2, 'qqp': 2, 'stsb': 1,
    'mnli': 3, 'mnli-mm': 3,
    'ner': 9, 'pos': 47,
}
_n_cls = TASK_NUM_CLASSES.get(args.task, 2)
for _idx in args.wmidx:
    if _idx >= _n_cls:
        raise ValueError(
            f"--wmidx {args.wmidx} contains index {_idx} but task '{args.task}' "
            f"only has {_n_cls} classes (valid range: 0..{_n_cls-1}). "
            f"Expected: --wmidx {TASK_WMIDX_DEFAULT.get(args.task, [0])}"
        )

torch.manual_seed(args.seed)
np.random.seed(args.seed)
print(f"Seed: {args.seed}")
print(f"WM-amplified training: {bool(args.wm_train)}")

# =============================================================================
# Data loading
# =============================================================================
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp",
              "rte", "sst2", "stsb", "wnli"]

if args.task == 'imdb':
    train_dataloader, valid_dataloader, test_dataloader = \
        load_imdb_data(args.data_dir, tokenizer, args.batch_size)
elif args.task in ('pos', 'ner'):
    train_dataloader, valid_dataloader, test_dataloader = \
        load_token_data(tokenizer, args.task, args.batch_size)
elif args.task in GLUE_TASKS:
    train_dataloader, valid_dataloader, test_dataloader = \
        load_glue_data(tokenizer, args.task, args.batch_size,
                       start_i=0.0, end_i=1.0)
else:
    raise ValueError("Task not defined.")

# =============================================================================
# Model
# =============================================================================
bert_model = BertModel.from_pretrained('bert-base-uncased')
device = torch.device(args.device)

if args.task == 'imdb':
    model = BertClassifier(bert_model, num_class=2).to(device)
elif args.task == 'pos':
    model = BertTokenClassifier(bert_model, num_class=47).to(device)
elif args.task == 'ner':
    model = BertTokenClassifier(bert_model, num_class=9).to(device)
elif args.task in GLUE_TASKS:
    num_labels = (3 if args.task.startswith("mnli")
                  else 1 if args.task == "stsb" else 2)
    model = BertClassifier(bert_model, num_class=num_labels).to(device)
else:
    raise ValueError("Task not defined.")

# =============================================================================
# Watermark keys  (generated once, deterministic from seed)
# Saved alongside teacher.pt so student.py can reuse the SAME keys.
# =============================================================================
# Keys generated with isolated RNG seeded from args.seed so they are
# always reproducible and independent of any earlier numpy calls.
_key_rng   = np.random.RandomState(args.seed)
key  = _key_rng.rand(128)                  # phase vector vk
vec  = _key_rng.randn(30522, 128)          # token matrix M  (vocab x 128)
skey = np.load('select_key.npy')           # selection vector vs (pre-existing)

# Save alongside teacher.pt — student.py will load these exact keys.
key_save_path = args.output_dir + args.task + '_teacher_key.npz'
np.savez(key_save_path, key=key, vec=vec)
print(f"Keys saved to {key_save_path}")

# =============================================================================
# Optimizer & scheduler
# =============================================================================
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-8)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.2 * len(train_dataloader)),
    num_training_steps=len(train_dataloader) * args.epochs
)
best_valid_acc = 0

# =============================================================================
# Training loop
# =============================================================================
for epoch in range(args.epochs):
    start_time = time.time()

    if args.wm_train:
        # ---- watermark-amplified training ----
        # Teacher is regularised toward its own WM target distribution so the
        # cosine pattern is stronger in soft labels — critical for TinyBERT.
        train_loss, train_pred, train_labels = train_teacher(
            model=model,
            iterator=train_dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            task=args.task,
            device=device,
            wm_amplify=True,
            vec=vec,
            key=key,
            skey=skey,
            k=args.k,
            epsilon=args.eps,
            tid=args.tid,
            wmidx=args.wmidx,
            sub=args.sub,
            wm_lambda=args.amplify_weight,
        )
    else:
        # ---- original training (BERT student only) ----
        train_loss, train_pred, train_labels = train_teacher(
            model, train_dataloader, optimizer, scheduler, criterion,
            args.task, device
        )

    # Validation
    if args.task in ('pos', 'ner'):
        valid_loss, valid_pred, valid_labels = evaluate(
            model, test_dataloader, criterion, args.task, device)
    else:
        valid_loss, valid_pred, valid_labels = evaluate(
            model, valid_dataloader, criterion, args.task, device)

    end_time = time.time()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)

    # Metrics
    if args.task == 'imdb':
        metric = load("accuracy")
        train_results = metric.compute(references=train_labels,
                                       predictions=train_pred)
        valid_results = metric.compute(references=valid_labels,
                                       predictions=valid_pred)
        train_acc = train_results['accuracy']
        valid_acc = valid_results['accuracy']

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
        train_results = metric.compute(predictions=train_pred_list,
                                       references=train_label_list)
        valid_results = metric.compute(predictions=valid_pred_list,
                                       references=valid_label_list)
        train_acc = train_results["overall_f1"]
        valid_acc = valid_results["overall_f1"]

    elif args.task in GLUE_TASKS:
        actual_task = "mnli" if args.task == "mnli-mm" else args.task
        metric = load("glue", actual_task)
        train_results = metric.compute(references=train_labels,
                                       predictions=train_pred)
        valid_results = metric.compute(references=valid_labels,
                                       predictions=valid_pred)
        train_acc = train_results['accuracy']
        valid_acc = valid_results['accuracy']
    else:
        raise ValueError("Task not defined.")

    print(f'Epoch: {epoch + 1:02} | Time: {epoch_mins}m {epoch_secs}s')
    print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc * 100:.2f}%')
    print(f'\t Val. Loss: {valid_loss:.3f} |  Val. Acc: {valid_acc * 100:.2f}%')

    if valid_acc > best_valid_acc:
        best_valid_acc = valid_acc
        print("Get BEST result! Saving teacher model...")
        torch.save(model.state_dict(),
                   args.output_dir + args.task + '_teacher.pt')

print(f'Best validation accuracy for {args.task}: {best_valid_acc:.4f}')