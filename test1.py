import os
import re
import glob
import json
import torch
import scipy
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from evaluate import load
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from transformers import AutoTokenizer, BertModel, AutoModel
from model import BertClassifier, BertTokenClassifier
from data import load_imdb_data, load_token_data, load_glue_data
from wm import softmax_signal_wm
from utils import epoch_time, build_periodogram, get_spectrum_window, POS_LIST, NER_LIST

# =============================================================================
# Architecture Loaders to prevent mismatch between training and testing
# =============================================================================
class FlexibleClassifier(nn.Module):
    """Ensures TinyBERT checkpoints map properly during evaluation"""
    def __init__(self, backbone, hidden_size, num_class, token_level=False):
        super().__init__()
        self.backbone = backbone
        self.token_level = token_level
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(hidden_size, num_class)

    def forward(self, input_ids, attention_mask=None):
        out = self.backbone(input_ids, attention_mask=attention_mask)
        if self.token_level:
            hidden = out.last_hidden_state          
        else:
            hidden = out.last_hidden_state[:, 0, :] 
        return self.fc(self.dropout(hidden))

def load_student_model(student_name, task, cur_num_class, device):
    sd = torch.load(student_name, map_location=device)
    is_flexible = 'fc.weight' in sd

    if is_flexible:
        # Cross-model TinyBERT / Explicit WM student
        hidden_size = sd['fc.weight'].shape[1]
        model_name = 'huawei-noah/TinyBERT_General_4L_312D' if hidden_size == 312 else 'bert-base-uncased'
        student_backbone = AutoModel.from_pretrained(model_name)
        model = FlexibleClassifier(student_backbone, hidden_size=hidden_size, num_class=cur_num_class, token_level=(task in ['pos', 'ner']))
    else:
        # Original implicit BERT student
        student_bert = BertModel.from_pretrained('bert-base-uncased')
        if task in ['pos', 'ner']:
            model = BertTokenClassifier(student_bert, num_class=cur_num_class)
        else:
            model = BertClassifier(student_bert, num_class=cur_num_class)

    model.load_state_dict(sd)
    return model.to(device)

def load_teacher_model(teacher_name, task, cur_num_class, device):
    teacher_bert = BertModel.from_pretrained('bert-base-uncased')
    if task in ['pos', 'ner']:
        model = BertTokenClassifier(teacher_bert, num_class=cur_num_class)
    else:
        model = BertClassifier(teacher_bert, num_class=cur_num_class)
    model.load_state_dict(torch.load(teacher_name, map_location=device))
    return model.to(device)


# =============================================================================
# Testing Functions
# =============================================================================
def test_detect(teacher_name, student_name, device):
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    device = torch.device(device)
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp", "rte", "sst2", "stsb", "wnli"]
    
    task = os.path.basename(teacher_name).split("_")[0]
    batch_size = 2
    
    # --- 1. Dynamic Parameter Extraction from File Name ---
    tseed, nseed = 11222, 11222
    sub, k, epsilon = 0.5, 16.0, 0.2
    
    if 'wm-1' in student_name or 'unseen' in student_name:
        m = re.search(r'tseed-(\d+)', student_name)
        if m: tseed = int(m.group(1))
        m = re.search(r'nseed-(\d+)', student_name)
        if m: nseed = int(m.group(1))
        m = re.search(r'sub-([0-9\.]+)', student_name)
        if m: sub = float(m.group(1))
        m = re.search(r'_k-([0-9\.]+)', student_name)
        if m: k = float(m.group(1))
        m = re.search(r'_eps-([0-9\.]+)', student_name)
        if m: epsilon = float(m.group(1))

    # --- 2. Task Configuration ---
    # THESE VALUES MUST MATCH --wmidx used in teacher.py and student.py.
    # target_class : the class whose probability carries the cosine WM signal
    # wmidx        : list version of target_class (passed to softmax_signal_wm)
    # ratio        : top-ratio of samples kept for periodogram (higher = more noise filtered)
    # cur_num_class: number of output classes for this task
    #
    # For POS: class 22 = "NN" (noun) — most frequent tag, ~20% of all tokens.
    #          High frequency means many watermarked positions = strong PSNR.
    # For NER: class 2  = "B-PER" (person begin) — most reliably predicted.
    # For binary tasks: class 0.
    TASK_CFG = {
        'pos':  dict(target_class=22, wmidx=[22], ratio=0.98, cur_num_class=47),
        'ner':  dict(target_class=2,  wmidx=[2],  ratio=0.98, cur_num_class=9),
        'mrpc': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'sst2': dict(target_class=0,  wmidx=[0],  ratio=0.98, cur_num_class=2),
        'qnli': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'rte':  dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'cola': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'wnli': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'qqp':  dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'mnli': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=3),
    }
    cfg = TASK_CFG.get(task, dict(target_class=0, wmidx=[0], ratio=0.95, cur_num_class=2))
    target_class  = cfg['target_class']
    wmidx         = cfg['wmidx']
    ratio         = cfg['ratio']
    cur_num_class = cfg['cur_num_class']

    print(f"[test.py] task={task}  target_class={target_class}  "
          f"wmidx={wmidx}  ratio={ratio}  num_class={cur_num_class}")
    print(f"[test.py] Teacher/student must have been trained with --wmidx {wmidx[0]}")

    tid = 2

    # --- 3. Synchronize Keys (CRITICAL for PSNR) ---
    # Priority: student_key.npz (saved by student.py, contains teacher keys)
    #        -> teacher_key.npz (saved by teacher.py)
    #        -> fallback RandomState(nseed) — same logic as student.py fallback
    student_key_path = os.path.splitext(student_name)[0] + "_student_key.npz"
    teacher_key_path = os.path.join(os.path.dirname(teacher_name),
                                    f"{task}_teacher_key.npz")
    if os.path.exists(student_key_path):
        print(f"Loading student keys from {student_key_path}")
        _kdata = np.load(student_key_path)
        key = _kdata['key']
        vec = _kdata['vec']
    elif os.path.exists(teacher_key_path):
        print(f"Loading teacher keys from {teacher_key_path}")
        _kdata = np.load(teacher_key_path)
        key = _kdata['key']
        vec = _kdata['vec']
    else:
        print(f"Warning: No key files found. Reproducing with RandomState({nseed}).")
        _key_rng = np.random.RandomState(nseed)
        key = _key_rng.rand(128)
        vec = _key_rng.randn(30522, 128)
        
    skey = np.load('select_key.npy')

    # --- 4. Load Models Safely ---
    teacher_model = load_teacher_model(teacher_name, task, cur_num_class, device)
    teacher_model.eval()
    
    student_model = load_student_model(student_name, task, cur_num_class, device)
    student_model.eval()
    print('Loaded Student:', student_name)

    # --- 5. Prepare Data ---
    if task in ['pos', 'ner']:
        train_dataloader, _, _ = load_token_data(tokenizer, task, batch_size, start_i=0.0, end_i=0.5)
    elif task in GLUE_TASKS:
        train_dataloader, _, _ = load_glue_data(tokenizer, task, batch_size, start_i=0.0, end_i=0.5)

    x, sx, sy, ty = [], [], [], []
    vec = torch.tensor(vec, dtype=torch.float32).to(device)
    key = torch.tensor(key, dtype=torch.float32).to(device)
    skey = torch.tensor(skey, dtype=torch.float32).to(device)

    # --- 6. Extraction Loop ---
    for batch in tqdm(train_dataloader):
        with torch.no_grad():
            if task in ['pos', 'ner']:
                text = batch['ids'].to(device)
                tags = batch['labels'].to(device)
                teacher_output = softmax_signal_wm(teacher_model(text), text, task, vec, key, skey, k, epsilon, num_classes=cur_num_class, shape='cosine', padding=0.0, device=device, wmidx=wmidx, sub=sub)
                s_output = student_model(text)
            elif task in GLUE_TASKS:
                input_id = batch['ids'].squeeze(1).to(device)
                mask = batch['atts'].to(device)
                tags = batch['labels'].to(device)
                teacher_output = softmax_signal_wm(teacher_model(input_id, mask), input_id, task, vec, key, skey, k, epsilon, num_classes=cur_num_class, shape='cosine', padding=0.0, device=device, tid=tid, wmidx=wmidx, sub=sub)
                text = input_id[:, tid]
                s_output = student_model(input_id, mask)

            s_output = s_output.reshape(-1, cur_num_class)
            student_output = torch.softmax(s_output, dim=1)
            
            cur_x = torch.matmul(vec[text.reshape(-1, 1)], key)
            cur_x = torch.distributions.Normal(0, 1).cdf(cur_x / np.sqrt(key.shape[0] / 3)).reshape(-1)
            
            cur_sx = torch.matmul(vec[text.reshape(-1, 1)], skey)
            # FIX: use skey.shape[0] (not key.shape[0]) for correct CDF normalisation
            cur_sx = torch.distributions.Normal(0, 1).cdf(cur_sx / np.sqrt(skey.shape[0] / 3)).reshape(-1)

            # FIX: filter by STUDENT'S PREDICTED class (argmax), not ground-truth label.
            # WM is embedded when the model predicts target_class — so detection must
            # look at the same positions. Using GT labels misses all misclassified samples
            # where WM was embedded, killing PSNR for weaker models like TinyBERT.
            s_argmax = student_output.reshape(-1, cur_num_class).argmax(dim=1)
            mask_idx = (s_argmax == target_class)

            x += cur_x[mask_idx].tolist()
            sx += cur_sx[mask_idx].tolist()
            sy += teacher_output.reshape(-1, cur_num_class)[mask_idx][:, target_class].tolist()
            ty += student_output.reshape(-1, cur_num_class)[mask_idx][:, target_class].tolist()

    # --- 7. Analyze Periodogram ---
    num_points_test = len(x)
    if num_points_test == 0:
        print("Warning: No points found for target class.")
        return 0
        
    idx_high_score = torch.topk(torch.tensor(ty), int(num_points_test * ratio), dim=0).indices.sort().values.tolist()
    
    x_new = np.array(x)[idx_high_score]
    sx_new = np.array(sx)[idx_high_score]
    sy_new = np.array(sy)[idx_high_score]
    ty_new = np.array(ty)[idx_high_score]
    
    xy_array = np.stack((x_new, ty_new, sy_new), axis=1)[sx_new < sub]
    
    if len(xy_array) < 5:
        print(f"Warning: Only {len(xy_array)} points survived the sub filter!")
        
    freqs_array, _ = build_periodogram(xy_array, k=k)
    _, psnr = get_spectrum_window(freqs_array[:, 0], freqs_array[:, 1], k, halfwidth=0.005)
    
    print(f'PSNR for {student_name}: {psnr}')
    return psnr

def test_deepjudge(teacher_name, student_name, device):
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    device = torch.device(device)
    GLUE_TASKS = ["cola", "mnli", "mnli-mm", "mrpc", "qnli", "qqp", "rte", "sst2", "stsb", "wnli"]
    
    task = os.path.basename(teacher_name).split("_")[0]
    batch_size = 32

    tseed, nseed = 11222, 11222
    sub, k, epsilon = 0.5, 16.0, 0.2
    
    if 'wm-1' in student_name or 'unseen' in student_name:
        m = re.search(r'tseed-(\d+)', student_name)
        if m: tseed = int(m.group(1))
        m = re.search(r'nseed-(\d+)', student_name)
        if m: nseed = int(m.group(1))
        m = re.search(r'sub-([0-9\.]+)', student_name)
        if m: sub = float(m.group(1))
        m = re.search(r'_k-([0-9\.]+)', student_name)
        if m: k = float(m.group(1))
        m = re.search(r'_eps-([0-9\.]+)', student_name)
        if m: epsilon = float(m.group(1))

    TASK_CFG = {
        'pos':  dict(target_class=22, wmidx=[22], ratio=0.98, cur_num_class=47),
        'ner':  dict(target_class=2,  wmidx=[2],  ratio=0.98, cur_num_class=9),
        'mrpc': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'sst2': dict(target_class=0,  wmidx=[0],  ratio=0.98, cur_num_class=2),
        'qnli': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'rte':  dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'cola': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'wnli': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'qqp':  dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=2),
        'mnli': dict(target_class=0,  wmidx=[0],  ratio=0.95, cur_num_class=3),
    }
    cfg = TASK_CFG.get(task, dict(target_class=0, wmidx=[0], ratio=0.95, cur_num_class=2))
    target_class  = cfg['target_class']
    wmidx         = cfg['wmidx']
    ratio         = cfg['ratio']
    cur_num_class = cfg['cur_num_class']
    tid = 2

    key_path = os.path.join(os.path.dirname(teacher_name), f"{task}_teacher_key.npz")
    if os.path.exists(key_path):
        data = np.load(key_path)
        key = data['key']
        vec = data['vec']
    else:
        torch.manual_seed(tseed)
        np.random.seed(nseed)
        key = np.random.rand(128)
        vec = np.random.randn(30522, 128)
    skey = np.load('select_key.npy')

    teacher_model = load_teacher_model(teacher_name, task, cur_num_class, device)
    teacher_model.eval()
    
    student_model = load_student_model(student_name, task, cur_num_class, device)
    student_model.eval()
    print('Loaded for DeepJudge:', student_name)

    if task in ['pos', 'ner']:
        train_dataloader, _, _ = load_token_data(tokenizer, task, batch_size, start_i=0.0, end_i=0.5)
    elif task in GLUE_TASKS:
        train_dataloader, _, _ = load_glue_data(tokenizer, task, batch_size, start_i=0.0, end_i=0.5)
        
    vec = torch.tensor(vec, dtype=torch.float32).to(device)
    key = torch.tensor(key, dtype=torch.float32).to(device)
    skey = torch.tensor(skey, dtype=torch.float32).to(device)
    
    DIGISTS = 10
    N = cur_num_class
    t_output_all = torch.empty((0, N))
    s_output_all = torch.empty((0, N))

    for batch in tqdm(train_dataloader):
        with torch.no_grad():
            if task in ['pos', 'ner']:
                text = batch['ids'].to(device)
                tags = batch['labels'].to(device)
                teacher_output = softmax_signal_wm(teacher_model(text), text, task, vec, key, skey, k, epsilon, num_classes=cur_num_class, shape='cosine', padding=0.0, device=device, wmidx=wmidx, sub=sub)
                s_output = student_model(text)
            elif task in GLUE_TASKS:
                input_id = batch['ids'].squeeze(1).to(device)
                mask = batch['atts'].to(device)
                tags = batch['labels'].to(device)
                teacher_output = softmax_signal_wm(teacher_model(input_id, mask), input_id, task, vec, key, skey, k, epsilon, num_classes=cur_num_class, shape='cosine', padding=0.0, device=device, tid=tid, wmidx=wmidx, sub=sub)
                text = input_id[:, tid]
                s_output = student_model(input_id, mask)

            s_output = s_output.reshape(-1, cur_num_class)
            student_output = torch.softmax(s_output, dim=1)
            
            s_output_all = torch.cat([s_output_all, student_output.cpu()])
            t_output_all = torch.cat([t_output_all, teacher_output.cpu()])

    vectors1 = t_output_all.numpy()
    vectors2 = s_output_all.numpy()
    mid = (vectors1 + vectors2) / 2
    
    distances = (scipy.stats.entropy(vectors1, mid, axis=1) + scipy.stats.entropy(vectors2, mid, axis=1)) / 2
    dis = round(np.average(distances), DIGISTS)
    print('Distance:', dis)
    return dis


# =============================================================================
# Execution Block
# =============================================================================
if __name__ == "__main__":
    model_list = sorted(glob.glob("./pos_data/*"))
    res = {}
    
    # Example runner for NER models. Change device and files as needed.
    for m in model_list:
        model_name = m.split("/")[2]
        if 'teacher' in model_name:
            continue
            
        if 'pos' in model_name and 'pt' in model_name:
            if 'wm' in model_name or 'ori' in model_name:
                psnr = test_detect('./pos_data/pos_teacher.pt', m, 'cuda:0')
                res[model_name] = psnr

    print('FINISH!')
    json.dump(res, open("result_noise.json", 'w'), indent=4)
  