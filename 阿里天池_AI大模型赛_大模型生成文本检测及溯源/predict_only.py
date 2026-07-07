"""仅预测: 加载已训练最佳模型, TTA预测并生成submit"""
import os, json, logging
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from collections import Counter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 配置
model_dir = "output_v2/best_model"
test_path = "test_a_release.jsonl"
submit_path = "submit_v2.jsonl"
batch_size = 48
max_length = 512
tta_samples = 3
num_workers = 4
device = torch.device("cuda")

# 加载模型
logger.info("Loading model...")
backbone = AutoModel.from_pretrained(model_dir)
hidden = backbone.config.hidden_size

class MultiTaskModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = backbone
        pool_dim = hidden * 2  # mean_cls
        self.projection = torch.nn.Sequential(torch.nn.Linear(pool_dim, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1))
        self.detect_head = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(pool_dim, hidden), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(hidden, 3))
        self.source_head = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(pool_dim, hidden), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(hidden, 8))

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hs = outputs.last_hidden_state
        cls_vec = hs[:, 0, :]
        mask_exp = attention_mask.unsqueeze(-1).float()
        mean_vec = (hs * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1)
        pooled = torch.cat([cls_vec, mean_vec], dim=-1)
        return self.detect_head(pooled), self.source_head(pooled), pooled

model = MultiTaskModel().to(device)

ckpt = torch.load(os.path.join(model_dir, "heads.pt"), map_location=device, weights_only=False)
model.detect_head.load_state_dict(ckpt['detect_head'])
model.source_head.load_state_dict(ckpt['source_head'])
logger.info(f"Best epoch {ckpt.get('epoch','?')}: score={ckpt['score']:.4f}")

tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
model.eval()

# 加载测试集
logger.info("Loading test data...")
test_data = []
with open(test_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            test_data.append(json.loads(line))

class TestDS(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        enc = tokenizer(item['text'], max_length=max_length, padding='max_length', truncation=True, return_tensors='pt')
        return {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0), 'id': item['id']}

ds = TestDS(test_data)
loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

# TTA
logger.info(f"TTA predicting ({tta_samples} samples)...")
# 启用 dropout
for m in model.modules():
    if isinstance(m, torch.nn.Dropout):
        m.train()

results = {}
with torch.no_grad():
    for batch in tqdm(loader):
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        bids = batch['id'].numpy()
        d_probs = 0
        s_probs = 0
        for _ in range(tta_samples):
            d_logits, s_logits, _ = model(ids, mask)
            d_probs += F.softmax(d_logits, dim=-1)
            s_probs += F.softmax(s_logits, dim=-1)
        d_probs /= tta_samples
        s_probs /= tta_samples
        d_preds = d_probs.argmax(-1).cpu().numpy()
        s_preds = s_probs.argmax(-1).cpu().numpy()
        for i, tid in enumerate(bids):
            label = int(d_preds[i])
            family = int(s_preds[i]) if label == 1 else -1
            results[int(tid)] = {'id': int(tid), 'label': label, 'family': family}

# 写入
results_sorted = sorted(results.values(), key=lambda x: x['id'])
with open(submit_path, 'w', encoding='utf-8') as f:
    for r in results_sorted:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

dist = Counter(r['label'] for r in results_sorted)
logger.info(f"Done: {len(results_sorted)} predictions, label dist: {dist}, -> {submit_path}")
