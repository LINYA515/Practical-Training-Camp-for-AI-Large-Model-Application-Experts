"""快速测试训练 - 小数据集"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json, random, logging
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

N_SAMPLES = 3000
BATCH = 8
MAX_LEN = 256
EPOCHS = 2
LR = 2e-5

device = torch.device("cuda")
logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

# 数据
def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

all_data = load_jsonl("train.jsonl")
random.seed(42)
random.shuffle(all_data)
all_data = all_data[:N_SAMPLES]
val_size = int(len(all_data) * 0.1)
train_data, val_data = all_data[val_size:], all_data[:val_size]
logger.info(f"Train: {len(train_data)}, Val: {len(val_data)}")

# 模型
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained("roberta-large", use_fast=False, local_files_only=True)
backbone = AutoModel.from_pretrained("roberta-large", local_files_only=True)
h = backbone.config.hidden_size

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = backbone
        self.detect = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 3))
        self.source = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 8))
    def forward(self, ids, mask):
        p = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
        return self.detect(p), self.source(p)

model = M().to(device)
logger.info(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# DataLoader
class DS(Dataset):
    def __init__(self, data, tokenizer, is_train=True):
        self.data, self.tok, self.is_train = data, tokenizer, is_train
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tok(item['text'], max_length=MAX_LEN, padding='max_length', truncation=True, return_tensors='pt')
        r = {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0)}
        if self.is_train:
            l = item['label']
            r['dl'] = torch.tensor(l, dtype=torch.long)
            r['sl'] = torch.tensor(item.get('family', -1) if l == 1 else -100, dtype=torch.long)
        return r

train_ds = DS(train_data, tokenizer)
val_ds = DS(val_data, tokenizer)
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH*2, shuffle=False, num_workers=0, pin_memory=True)

# 训练
opt = torch.optim.AdamW(model.parameters(), lr=LR)
det_crit = nn.CrossEntropyLoss(label_smoothing=0.05)
src_crit = nn.CrossEntropyLoss(label_smoothing=0.05)
scaler = torch.amp.GradScaler('cuda')

for epoch in range(EPOCHS):
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for batch in pbar:
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        dl = batch['dl'].to(device)
        sl = batch['sl'].to(device)
        with torch.amp.autocast('cuda'):
            d_logits, s_logits = model(ids, mask)
            loss_d = det_crit(d_logits, dl)
            src_mask = sl != -100
            loss_s = src_crit(s_logits[src_mask], sl[src_mask]) if src_mask.sum() > 0 else torch.tensor(0., device=device)
            loss = 0.8 * loss_d + 0.2 * loss_s
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        opt.zero_grad()
        pbar.set_postfix({'loss': f'{loss.item():.3f}', 'det': f'{loss_d.item():.3f}'})
    
    model.eval()
    d_preds, d_labels, s_preds, s_labels = [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            d_logits, s_logits = model(batch['input_ids'].to(device), batch['attention_mask'].to(device))
            d_preds.extend(d_logits.argmax(-1).cpu().numpy())
            d_labels.extend(batch['dl'].numpy())
            s_preds.extend(s_logits.argmax(-1).cpu().numpy())
            s_labels.extend(batch['sl'].numpy())
    d_f1 = f1_score(d_labels, d_preds, average='macro')
    sm = np.array(s_labels) >= 0
    s_f1 = f1_score(np.array(s_labels)[sm], np.array(s_preds)[sm], average='macro') if sm.sum() > 0 else 0.0
    score = 0.8 * d_f1 + 0.2 * s_f1
    logger.info(f"Epoch {epoch+1}: detect_f1={d_f1:.4f}, source_f1={s_f1:.4f}, score={score:.4f}")

logger.info("Test done!")
