#!/usr/bin/env python3
"""CCKS2026 优化版: DeBERTa-v3-large + R-Drop + Focal Loss + EMA"""
import os, json, random, logging, copy, math
from collections import Counter
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from sklearn.metrics import f1_score
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ====== Config ======
class C:
    train_path = "train.jsonl"; test_path = "test_a_release.jsonl"
    output_dir = "output"; submit_path = "submit.jsonl"
    model_name = "microsoft/deberta-v3-large"
    max_length = 768; seed = 42; batch_size = 32
    num_epochs = 8; lr = 1.5e-5; weight_decay = 0.01
    warmup_ratio = 0.1; max_grad_norm = 1.0
    val_ratio = 0.05; num_workers = 4
    label_smoothing = 0.05; rdrop_alpha = 0.3
    focal_gamma = 2.0; ema_decay = 0.995
    use_amp = True
    @property
    def device(self): return torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = C()
random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
torch.cuda.manual_seed_all(config.seed)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = True

logger.info(f"Device: {config.device}")
logger.info(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory/1024**3:.0f}GB")
logger.info(f"Model: {config.model_name}, Batch: {config.batch_size}, Epochs: {config.num_epochs}")

# ====== Data ======
def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): data.append(json.loads(line))
    return data

class DS(Dataset):
    def __init__(self, data, tok, is_train=True):
        self.data, self.tok, self.is_train = data, tok, is_train
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tok(item['text'], max_length=config.max_length, padding='max_length', truncation=True, return_tensors='pt')
        r = {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0)}
        if self.is_train:
            l = item['label']
            r['dl'] = torch.tensor(l, dtype=torch.long)
            r['sl'] = torch.tensor(item.get('family', -1) if l == 1 else -100, dtype=torch.long)
        else:
            r['id'] = item.get('id', idx)
        return r

# ====== Model ======
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(config.model_name)
        h = self.backbone.config.hidden_size
        self.detect = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 3))
        self.source = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 8))
    def forward(self, ids, mask):
        p = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
        return self.detect(p), self.source(p)

# ====== Focal Loss ======
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma; self.alpha = alpha
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

# ====== EMA ======
class EMA:
    def __init__(self, model, decay=0.995):
        self.model = model; self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}
    def update(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = self.decay * self.shadow[n] + (1 - self.decay) * p.data
    def apply_shadow(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                self.backup[n] = p.data.clone()
                p.data = self.shadow[n]
    def restore(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                p.data = self.backup[n]

# ====== Metrics ======
def evaluate(model, loader):
    model.eval()
    dp, dl, sp, sl = [], [], [], []
    with torch.no_grad():
        for b in loader:
            d, s = model(b['input_ids'].to(config.device), b['attention_mask'].to(config.device))
            dp.extend(d.argmax(-1).cpu().numpy()); dl.extend(b['dl'].numpy())
            sp.extend(s.argmax(-1).cpu().numpy()); sl.extend(b['sl'].numpy())
    dp, dl = np.array(dp), np.array(dl); sp, sl = np.array(sp), np.array(sl)
    df = f1_score(dl, dp, average='macro')
    sm = sl >= 0
    sf = f1_score(sl[sm], sp[sm], average='macro') if sm.sum() > 0 else 0.0
    return df, sf, 0.8 * df + 0.2 * sf

# ====== Train ======
logger.info("Loading data...")
all_data = load_jsonl(config.train_path)
random.shuffle(all_data)
vs = int(len(all_data) * config.val_ratio)
train_data, val_data = all_data[vs:], all_data[:vs]
logger.info(f"Train: {len(train_data)}, Val: {len(val_data)}")

logger.info("Loading model...")
tok = AutoTokenizer.from_pretrained(config.model_name, use_fast=False)
model = M().to(config.device)
logger.info(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

train_ds = DS(train_data, tok); val_ds = DS(val_data, tok)
cw = {l: 1.0/v for l, v in Counter(d['label'] for d in train_data).items()}
sampler = WeightedRandomSampler([cw[d['label']] for d in train_data], len(train_ds), replacement=True)
train_loader = DataLoader(train_ds, batch_size=config.batch_size, sampler=sampler, num_workers=config.num_workers, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=config.batch_size*2, shuffle=False, num_workers=config.num_workers, pin_memory=True)

opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
steps = len(train_loader) * config.num_epochs
scheduler = get_cosine_schedule_with_warmup(opt, int(steps*config.warmup_ratio), steps)
det_crit = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
src_crit = FocalLoss(gamma=config.focal_gamma)
scaler = torch.amp.GradScaler('cuda') if config.use_amp else None
ema = EMA(model, config.ema_decay)
best_score = 0

os.makedirs(config.output_dir, exist_ok=True)

for epoch in range(config.num_epochs):
    model.train()
    pbar = tqdm(train_loader, desc=f"E{epoch+1}/{config.num_epochs}")
    for i, b in enumerate(pbar):
        ids = b['input_ids'].to(config.device); mask = b['attention_mask'].to(config.device)
        dl = b['dl'].to(config.device); sl = b['sl'].to(config.device)

        with torch.amp.autocast('cuda', enabled=config.use_amp):
            d1, s1 = model(ids, mask)
            d2, s2 = model(ids, mask)  # R-Drop: second forward
            loss_d = (det_crit(d1, dl) + det_crit(d2, dl)) / 2
            src_mask = sl != -100
            loss_s = (src_crit(s1[src_mask], sl[src_mask]) + src_crit(s2[src_mask], sl[src_mask])) / 2 if src_mask.sum() > 0 else torch.tensor(0., device=config.device)
            # R-Drop KL loss
            rd_d = F.kl_div(F.log_softmax(d1, -1), F.softmax(d2, -1), reduction='batchmean') + \
                   F.kl_div(F.log_softmax(d2, -1), F.softmax(d1, -1), reduction='batchmean')
            loss = 0.8 * loss_d + 0.2 * loss_s + config.rdrop_alpha * rd_d * 0.5

        if scaler: scaler.scale(loss).backward()
        else: loss.backward()

        if scaler: scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        if scaler: scaler.step(opt); scaler.update()
        else: opt.step()
        scheduler.step(); opt.zero_grad()
        ema.update()
        pbar.set_postfix({'loss': f'{loss.item():.3f}', 'det': f'{loss_d.item():.3f}', 'src': f'{loss_s.item():.3f}'})

    ema.apply_shadow()
    df, sf, sc = evaluate(model, val_loader)
    ema.restore()
    logger.info(f"Val: detect={df:.4f}, source={sf:.4f}, score={sc:.4f}")
    if sc > best_score:
        best_score = sc
        model.backbone.save_pretrained(os.path.join(config.output_dir, "best_model"))
        tok.save_pretrained(os.path.join(config.output_dir, "best_model"))
        torch.save({'detect_head': model.detect_head.state_dict(), 'source_head': model.source_head.state_dict()},
                   os.path.join(config.output_dir, "best_model", "heads.pt"))
        logger.info(f"Best: {sc:.4f}")

logger.info(f"Best score: {best_score:.4f}")

# ====== Predict ======
model.backbone = AutoModel.from_pretrained(os.path.join(config.output_dir, "best_model"))
sd = torch.load(os.path.join(config.output_dir, "best_model", "heads.pt"), map_location=config.device, weights_only=False)
model.detect_head.load_state_dict(sd['detect_head']); model.source_head.load_state_dict(sd['source_head'])
model.eval()

test_data = load_jsonl(config.test_path)
test_ds = DS(test_data, tok, is_train=False)
test_loader = DataLoader(test_ds, batch_size=config.batch_size*2, shuffle=False, num_workers=4, pin_memory=True)

results = []
with torch.no_grad():
    for b in tqdm(test_loader, desc="Predict"):
        d, s = model(b['input_ids'].to(config.device), b['attention_mask'].to(config.device))
        dp, sp = d.argmax(-1).cpu().numpy(), s.argmax(-1).cpu().numpy()
        for i, tid in enumerate(b['id']):
            l = int(dp[i])
            results.append({'id': int(tid), 'label': l, 'family': int(sp[i]) if l == 1 else -1})

results.sort(key=lambda x: x['id'])
with open(config.submit_path, 'w', encoding='utf-8') as f:
    for r in results: f.write(json.dumps(r, ensure_ascii=False) + '\n')

pc = Counter(r['label'] for r in results)
logger.info(f"Submit: {pc} -> {config.submit_path}")
