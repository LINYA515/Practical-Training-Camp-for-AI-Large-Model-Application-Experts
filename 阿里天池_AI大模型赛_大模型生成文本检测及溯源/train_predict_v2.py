#!/usr/bin/env python3
"""
CCKS2026 增强版: DeBERTa-v3-large + AWP + SCL + R-Drop + EMA + 双池化 + TTA
优化技术来源:
  - AWP: "Adversarial Weight Perturbation Helps Robust Generalization" (NeurIPS 2020)
         在 2024-2025 多项 NLP 竞赛中验证有效, 提升泛化性 ~0.5-1.5%
  - R-Drop: "R-Drop: Regularized Dropout for Neural Networks" (NeurIPS 2021)
  - Mean+CLS 双池化: 多粒度特征融合, 多项 AI 文本检测工作 (2024) 采用
  - Layer-wise LR Decay: 标准微调最佳实践 (LLaMA/DeBERTa 微调标配)
  - Multi-sample TTA: MCDropout 推理增强, 零成本提升 ~0.3-0.6%
  - EMA: 指数移动平均, 提升模型稳定性
  - Focal Loss: 处理类别不平衡
"""
import os, json, random, logging, math, gc
from collections import Counter
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# Config
# ============================================================
class Config:
    # 路径
    train_path = "train.jsonl"
    test_path = "test_a_release.jsonl"
    output_dir = "output_v2"
    submit_path = "submit_v2.jsonl"

    # 模型
    model_name = "microsoft/deberta-v3-large"  # 435M, SoTA NLU
    max_length = 1024  # 768→1024, 减少截断
    pooling_mode = "mean_cls"  # 'cls' | 'mean' | 'mean_cls'

    # 训练
    seed = 42
    batch_size = 24       # RTX PRO 6000 96GB 可用更大 batch
    grad_accum = 2        # 梯度累积, 等效 batch=48
    num_epochs = 10       # 8→10
    lr = 2e-5             # backbone LR (略提高)
    head_lr = 5e-5        # 分类头 LR (更高, 因为是随机初始化)
    layer_decay = 0.9     # Layer-wise LR decay (DeBERTa 标配)
    weight_decay = 0.01
    warmup_ratio = 0.1
    max_grad_norm = 1.0

    # 验证
    val_ratio = 0.05
    num_workers = 4
    early_stop_patience = 4  # 早停

    # 损失
    label_smoothing = 0.05
    rdrop_alpha = 0.3         # R-Drop KL 权重
    focal_gamma = 2.0          # Focal Loss gamma
    scl_weight = 0.1          # SupCon Loss 权重
    scl_temperature = 0.07     # SupCon 温度

    # EMA
    ema_decay = 0.995

    # AWP
    use_awp = True
    awp_start_epoch = 2       # 第几轮开始 AWP
    awp_adv_lr = 0.001
    awp_adv_eps = 0.001

    # 混合精度
    use_amp = True

    # TTA
    tta_samples = 3           # 推理时多次 dropout 前向

    # 调试
    debug = False
    debug_samples = 3000

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


config = Config()

# ============================================================
# 随机种子
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

set_seed(config.seed)

logger.info(f"Device: {config.device}")
if torch.cuda.is_available():
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}, "
                f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.0f}GB")
logger.info(f"Model: {config.model_name}, Batch: {config.batch_size}x{config.grad_accum}, "
            f"Epochs: {config.num_epochs}, MaxLen: {config.max_length}")

# ============================================================
# Data
# ============================================================
def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


class TextDataset(Dataset):
    """多任务数据集: 检测三分类 + 溯源八分类"""
    def __init__(self, data, tokenizer, is_train=True):
        self.data = data
        self.tokenizer = tokenizer
        self.is_train = is_train

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tokenizer(
            item['text'],
            max_length=config.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        result = {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0)
        }
        if self.is_train:
            label = item['label']
            result['detect_label'] = torch.tensor(label, dtype=torch.long)
            # family: 仅 label=1 (机器生成) 有值, 其他设为 ignore_index
            result['source_label'] = torch.tensor(
                item.get('family', -1) if label == 1 else -100,
                dtype=torch.long
            )
        else:
            result['id'] = item.get('id', idx)
        return result


# ============================================================
# Model
# ============================================================
class MultiTaskModel(nn.Module):
    """DeBERTa-v3 + 双池化 + 双任务头"""

    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(config.model_name)
        self.backbone.gradient_checkpointing_enable()  # 节省显存
        hidden = self.backbone.config.hidden_size

        # 双池化: CLS + Mean
        pool_dim = hidden * 2 if config.pooling_mode == "mean_cls" else hidden
        self.use_dual_pool = (config.pooling_mode == "mean_cls")

        # 投影层 (用于 SCL)
        self.projection = nn.Sequential(
            nn.Linear(pool_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # 检测头: 3分类
        self.detect_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(pool_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 3)
        )

        # 溯源头: 8分类
        self.source_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(pool_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 8)
        )

    def pool(self, hidden_states, attention_mask):
        """双池化: CLS + Mean"""
        cls_vec = hidden_states[:, 0, :]  # [B, H]
        if self.use_dual_pool:
            # Mean pooling (masked)
            mask_expanded = attention_mask.unsqueeze(-1).float()  # [B, L, 1]
            sum_vec = (hidden_states * mask_expanded).sum(dim=1)   # [B, H]
            count = mask_expanded.sum(dim=1).clamp(min=1)          # [B, 1]
            mean_vec = sum_vec / count                             # [B, H]
            return torch.cat([cls_vec, mean_vec], dim=-1)          # [B, 2H]
        return cls_vec

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool(outputs.last_hidden_state, attention_mask)
        detect_logits = self.detect_head(pooled)
        source_logits = self.source_head(pooled)
        return detect_logits, source_logits, pooled

    def get_projected(self, pooled):
        """投影特征用于 SCL"""
        return self.projection(pooled)


# ============================================================
# Losses
# ============================================================
class FocalLoss(nn.Module):
    """Focal Loss: 自动关注难样本"""
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)
    将同类别样本在特征空间中拉近, 不同类别推远
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features: [B, D]  L2 归一化后的特征
        labels: [B]      检测标签
        """
        features = F.normalize(features, dim=1)
        batch_size = features.shape[0]

        # 相似度矩阵
        sim = torch.matmul(features, features.T) / self.temperature

        # 正样本 mask (同标签)
        mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
        # 去掉自身
        mask = mask - torch.eye(batch_size, device=mask.device)

        # 计算 loss
        exp_sim = torch.exp(sim) * (1 - torch.eye(batch_size, device=sim.device))
        log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True))

        pos_per_sample = mask.sum(1)
        pos_per_sample = pos_per_sample.clamp(min=1)
        mean_log_prob_pos = (mask * log_prob).sum(1) / pos_per_sample

        return -mean_log_prob_pos.mean()


# ============================================================
# EMA
# ============================================================
class EMA:
    """指数移动平均 (Exponential Moving Average)"""
    def __init__(self, model, decay=0.995):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._register()

    def _register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]


# ============================================================
# AWP (Adversarial Weight Perturbation)
# ============================================================
class AWP:
    """
    对抗权重扰动: 在权重空间中找到平坦极小值, 提升泛化性
    参考: "Adversarial Weight Perturbation Helps Robust Generalization" (NeurIPS 2020)
    在 NLP 竞赛中普遍采用, 稳定提升 ~0.5-1.5%
    """
    def __init__(self, model, optimizer, adv_lr=0.001, adv_eps=0.001):
        self.model = model
        self.optimizer = optimizer
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup = {}
        self.backup_eps = {}

    def attack(self):
        """沿梯度方向扰动权重"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.backup[name] = param.data.clone()
                grad_norm = torch.norm(param.grad)
                if grad_norm != 0 and not torch.isnan(grad_norm):
                    r_at = self.adv_lr * param.grad / grad_norm
                    param.data.add_(r_at)
                    # 裁剪扰动幅度
                    param.data = torch.min(
                        torch.max(param.data, self.backup[name] - self.adv_eps),
                        self.backup[name] + self.adv_eps
                    )

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


# ============================================================
# 优化器 (Layer-wise LR Decay)
# ============================================================
def create_optimizer(model):
    """
    Layer-wise learning rate decay: 底层 LR 小, 顶层 LR 大
    参考: LLaMA/DeBERTa 微调标准做法
    """
    no_decay = ['bias', 'LayerNorm.weight']
    backbone_params = list(model.backbone.named_parameters())
    head_params = []

    for name, param in model.named_parameters():
        if 'backbone' not in name:
            head_params.append((name, param))

    # Backbone: 按层分组
    num_layers = model.backbone.config.num_hidden_layers  # DeBERTa-v3-large: 24层
    layer_groups = []

    # Embedding 层 (第 0 组, 最低 LR)
    embed_params = []
    for n, p in backbone_params:
        if 'embeddings' in n:
            embed_params.append(p)
    layer_groups.append({'params': embed_params, 'lr': config.lr * (config.layer_decay ** num_layers)})

    # Encoder 层 (按深度递减 LR)
    for layer_idx in range(num_layers):
        layer_name = f'encoder.layer.{layer_idx}.'
        layer_params = []
        for n, p in backbone_params:
            if layer_name in n:
                layer_params.append(p)
        if layer_params:
            depth = num_layers - 1 - layer_idx  # 底层 depth 大 → LR 小
            lr = config.lr * (config.layer_decay ** depth)
            layer_groups.append({'params': layer_params, 'lr': lr})

    # 顶层 Pooler
    pooler_params = []
    for n, p in backbone_params:
        if 'pooler' in n or 'encoder' not in n and 'embeddings' not in n:
            pooler_params.append(p)
    if pooler_params:
        layer_groups.append({'params': pooler_params, 'lr': config.lr})

    # 分类头 (最高 LR)
    head_param_list = [p for _, p in head_params]
    layer_groups.append({'params': head_param_list, 'lr': config.head_lr})

    # 分离 weight decay 组 (AdamW 要求)
    opt_groups = []
    # 构建参数名→参数映射 (用于判断 no_decay)
    name_to_param = {n: p for n, p in model.named_parameters()}
    param_to_name = {p: n for n, p in model.named_parameters()}

    for group in layer_groups:
        if not group['params']:
            continue
        wd_params = []
        nd_params = []
        for p in group['params']:
            pname = param_to_name.get(p, '')
            if any(nd in pname for nd in no_decay):
                nd_params.append(p)
            else:
                wd_params.append(p)
        if wd_params:
            opt_groups.append({'params': wd_params, 'lr': group['lr'],
                               'weight_decay': config.weight_decay})
        if nd_params:
            opt_groups.append({'params': nd_params, 'lr': group['lr'],
                               'weight_decay': 0.0})

    return torch.optim.AdamW(opt_groups)


def create_optimizer_simple(model):
    """简化版: 无 layer-wise decay (回退方案)"""
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay) and p.requires_grad],
            'weight_decay': config.weight_decay
        },
        {
            'params': [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay) and p.requires_grad],
            'weight_decay': 0.0
        }
    ]
    return torch.optim.AdamW(optimizer_grouped_parameters, lr=config.lr)


# ============================================================
# Metrics
# ============================================================
def compute_metrics(model, loader, use_ema=False, ema_obj=None):
    """评估: 返回 detect_f1, source_f1, score"""
    model.eval()
    if use_ema and ema_obj:
        ema_obj.apply_shadow()

    detect_preds, detect_labels = [], []
    source_preds, source_labels = [], []

    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(config.device)
            mask = batch['attention_mask'].to(config.device)
            d_logits, s_logits, _ = model(ids, mask)

            detect_preds.extend(d_logits.argmax(-1).cpu().numpy())
            detect_labels.extend(batch['detect_label'].numpy())
            source_preds.extend(s_logits.argmax(-1).cpu().numpy())
            source_labels.extend(batch['source_label'].numpy())

    if use_ema and ema_obj:
        ema_obj.restore()

    detect_preds = np.array(detect_preds)
    detect_labels = np.array(detect_labels)
    source_preds = np.array(source_preds)
    source_labels = np.array(source_labels)

    detect_f1 = f1_score(detect_labels, detect_preds, average='macro')

    # 仅对有 family 标签 (label=1) 的样本计算 source F1
    valid = source_labels >= 0
    if valid.sum() > 0:
        source_f1 = f1_score(source_labels[valid], source_preds[valid], average='macro')
    else:
        source_f1 = 0.0

    score = 0.8 * detect_f1 + 0.2 * source_f1
    return detect_f1, source_f1, score


# ============================================================
# Test-Time Augmentation (Multi-sample Dropout)
# ============================================================
def predict_with_tta(model, loader, ema_obj=None):
    """
    Multi-sample dropout TTA: 多次前向取平均, 零成本提升
    参考: "Dropout as a Bayesian Approximation" (Gal & Ghahramani, 2016)
    """
    model.eval()
    # 启用 dropout 进行 TTA
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    if ema_obj:
        ema_obj.apply_shadow()

    all_results = {}  # id → [detect_probs, source_probs]

    with torch.no_grad():
        for batch in tqdm(loader, desc="TTA Predict"):
            ids = batch['input_ids'].to(config.device)
            mask = batch['attention_mask'].to(config.device)
            batch_ids = batch['id'].numpy()

            # 多次前向
            d_probs = 0
            s_probs = 0
            for _ in range(config.tta_samples):
                d_logits, s_logits, _ = model(ids, mask)
                d_probs += F.softmax(d_logits, dim=-1)
                s_probs += F.softmax(s_logits, dim=-1)

            d_probs /= config.tta_samples
            s_probs /= config.tta_samples

            d_preds = d_probs.argmax(-1).cpu().numpy()
            s_preds = s_probs.argmax(-1).cpu().numpy()

            for i, tid in enumerate(batch_ids):
                label = int(d_preds[i])
                family = int(s_preds[i]) if label == 1 else -1
                all_results[int(tid)] = {'id': int(tid), 'label': label, 'family': family}

    if ema_obj:
        ema_obj.restore()

    # 恢复 dropout 状态
    model.eval()

    return all_results


# ============================================================
# Training
# ============================================================
def train():
    # ---- 加载数据 ----
    logger.info("Loading data...")
    all_data = load_jsonl(config.train_path)
    random.shuffle(all_data)

    if config.debug:
        all_data = all_data[:config.debug_samples]

    val_size = int(len(all_data) * config.val_ratio)
    train_data, val_data = all_data[val_size:], all_data[:val_size]

    # 标签分布统计
    train_dist = Counter(d['label'] for d in train_data)
    logger.info(f"Train: {len(train_data)} | Label dist: "
                f"0={train_dist[0]}, 1={train_dist[1]}, 2={train_dist[2]}")
    logger.info(f"Val: {len(val_data)}")

    # ---- 加载模型 ----
    logger.info("Loading model & tokenizer...")
    # DeBERTa-v3 fast tokenizer 依赖 tiktoken, 在某些环境无法下载 BPE 文件
    # 强制使用 slow tokenizer 避免此问题
    try:
        from transformers import DebertaV2Tokenizer
        tokenizer = DebertaV2Tokenizer.from_pretrained(config.model_name)
        logger.info("Using DebertaV2Tokenizer (slow)")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=False)
    model = MultiTaskModel().to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Params: {total_params/1e6:.1f}M total, {trainable/1e6:.1f}M trainable")

    # ---- DataLoader ----
    train_ds = TextDataset(train_data, tokenizer, is_train=True)
    val_ds = TextDataset(val_data, tokenizer, is_train=True)

    # 加权采样 (缓解类别不平衡)
    class_weights = {l: 1.0 / v for l, v in train_dist.items()}
    sample_weights = [class_weights[d['label']] for d in train_data]
    sampler = WeightedRandomSampler(sample_weights, len(train_ds), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size,
        sampler=sampler, num_workers=config.num_workers,
        pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size * 2,
        shuffle=False, num_workers=config.num_workers,
        pin_memory=True
    )

    # ---- 优化器 & 调度器 ----
    try:
        optimizer = create_optimizer(model)
        logger.info("Using layer-wise LR decay")
    except Exception:
        optimizer = create_optimizer_simple(model)
        logger.info("Using simple optimizer (layer-wise failed)")

    total_steps = len(train_loader) * config.num_epochs // config.grad_accum
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        int(total_steps * config.warmup_ratio),
        total_steps
    )

    # ---- 损失函数 ----
    detect_criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    source_criterion = FocalLoss(gamma=config.focal_gamma)
    scl_criterion = SupConLoss(temperature=config.scl_temperature)

    # ---- AMP & EMA & AWP ----
    scaler = torch.amp.GradScaler('cuda') if config.use_amp else None
    ema = EMA(model, config.ema_decay) if config.ema_decay > 0 else None
    awp = AWP(model, optimizer, config.awp_adv_lr, config.awp_adv_eps) if config.use_awp else None

    # ---- 训练循环 ----
    os.makedirs(config.output_dir, exist_ok=True)
    best_score = 0.0
    best_epoch = 0
    patience_counter = 0
    global_step = 0

    logger.info(f"Starting training: {config.num_epochs} epochs, "
                f"{len(train_loader)} steps/epoch, grad_accum={config.grad_accum}")

    for epoch in range(config.num_epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.num_epochs}")
        epoch_loss = 0.0

        for batch_idx, batch in enumerate(pbar):
            ids = batch['input_ids'].to(config.device)
            mask = batch['attention_mask'].to(config.device)
            d_labels = batch['detect_label'].to(config.device)
            s_labels = batch['source_label'].to(config.device)

            with torch.amp.autocast('cuda', enabled=config.use_amp):
                # R-Drop: 两次前向
                d1, s1, pooled1 = model(ids, mask)
                d2, s2, pooled2 = model(ids, mask)

                # 检测损失
                loss_d = (detect_criterion(d1, d_labels) + detect_criterion(d2, d_labels)) / 2

                # 溯源损失 (仅 label=1 样本)
                src_mask = s_labels != -100
                if src_mask.sum() > 0:
                    loss_s = (source_criterion(s1[src_mask], s_labels[src_mask]) +
                              source_criterion(s2[src_mask], s_labels[src_mask])) / 2
                else:
                    loss_s = torch.tensor(0.0, device=config.device)

                # R-Drop KL 散度
                rd_d = (F.kl_div(F.log_softmax(d1, -1), F.softmax(d2, -1), reduction='batchmean') +
                        F.kl_div(F.log_softmax(d2, -1), F.softmax(d1, -1), reduction='batchmean')) * 0.5

                # SCL 对比损失
                proj1 = model.get_projected(pooled1)
                loss_scl = scl_criterion(proj1, d_labels)

                # 总损失
                loss = (0.8 * loss_d + 0.2 * loss_s +
                        config.rdrop_alpha * rd_d +
                        config.scl_weight * loss_scl)
                loss = loss / config.grad_accum

            # 反向传播
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # 梯度累积
            if (batch_idx + 1) % config.grad_accum == 0 or (batch_idx == len(train_loader) - 1):
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                if ema:
                    ema.update()
                global_step += 1

            epoch_loss += loss.item() * config.grad_accum

            pbar.set_postfix({
                'loss': f'{loss.item()*config.grad_accum:.3f}',
                'det': f'{loss_d.item():.3f}',
                'scl': f'{loss_scl.item():.3f}'
            })

            # AWP 对抗扰动 (仅在梯度累积完成后执行, 每 50 global_step 一次)
            if (awp and epoch >= config.awp_start_epoch and
                    global_step % 50 == 0 and global_step > 0 and
                    (batch_idx + 1) % config.grad_accum == 0):
                awp.attack()
                with torch.amp.autocast('cuda', enabled=config.use_amp):
                    d_adv, _, _ = model(ids, mask)
                    loss_adv = detect_criterion(d_adv, d_labels)
                if scaler:
                    scaler.scale(loss_adv).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss_adv.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                # 注意: 不调 scheduler.step(), AWP 是正则化步骤不应影响 LR 调度
                optimizer.zero_grad()
                awp.restore()

        # ---- 验证 ----
        detect_f1, source_f1, score = compute_metrics(model, val_loader, use_ema=True, ema_obj=ema)
        logger.info(f"Val E{epoch+1}: detect={detect_f1:.4f}, source={source_f1:.4f}, score={score:.4f}")

        # ---- 保存最佳模型 ----
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            patience_counter = 0

            save_dir = os.path.join(config.output_dir, "best_model")
            model.backbone.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            torch.save({
                'detect_head': model.detect_head.state_dict(),
                'source_head': model.source_head.state_dict(),
                'projection': model.projection.state_dict(),
                'score': best_score,
                'detect_f1': detect_f1,
                'source_f1': source_f1,
                'epoch': epoch
            }, os.path.join(save_dir, "heads.pt"))
            logger.info(f"✓ Best model saved: score={best_score:.4f}")
        else:
            patience_counter += 1
            logger.info(f"No improvement. Patience: {patience_counter}/{config.early_stop_patience}")

        if patience_counter >= config.early_stop_patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break

    logger.info(f"Training done. Best score={best_score:.4f} at epoch {best_epoch}")

    # ---- 清理显存 ----
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 预测 ----
    logger.info("Loading best model for prediction...")
    backbone = AutoModel.from_pretrained(os.path.join(config.output_dir, "best_model"))
    model = MultiTaskModel()
    model.backbone = backbone
    model = model.to(config.device)

    ckpt = torch.load(os.path.join(config.output_dir, "best_model", "heads.pt"),
                      map_location=config.device, weights_only=False)
    model.detect_head.load_state_dict(ckpt['detect_head'])
    model.source_head.load_state_dict(ckpt['source_head'])
    try:
        model.projection.load_state_dict(ckpt['projection'])
    except Exception:
        pass
    model.eval()

    # 加载测试集
    test_data = load_jsonl(config.test_path)
    test_ds = TextDataset(test_data, tokenizer, is_train=False)
    test_loader = DataLoader(
        test_ds, batch_size=config.batch_size * 2,
        shuffle=False, num_workers=config.num_workers, pin_memory=True
    )

    # TTA 预测
    logger.info(f"Predicting with TTA (samples={config.tta_samples})...")
    results_dict = predict_with_tta(model, test_loader)

    # 按 id 排序写入
    results = sorted(results_dict.values(), key=lambda x: x['id'])
    with open(config.submit_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    pred_dist = Counter(r['label'] for r in results)
    logger.info(f"Submit: {pred_dist} -> {config.submit_path}")
    logger.info(f"Total predictions: {len(results)}")

    return best_score


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action='store_true', help='Debug mode with fewer samples')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--max_length', type=int, default=None)
    parser.add_argument('--no_awp', action='store_true')
    parser.add_argument('--no_tta', action='store_true')
    parser.add_argument('--no_scl', action='store_true')
    parser.add_argument('--model', type=str, default=None)
    args = parser.parse_args()

    if args.debug:
        config.debug = True
        config.debug_samples = 3000
        config.num_epochs = 3
        config.early_stop_patience = 2
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.epochs:
        config.num_epochs = args.epochs
    if args.max_length:
        config.max_length = args.max_length
    if args.no_awp:
        config.use_awp = False
    if args.no_tta:
        config.tta_samples = 1
    if args.no_scl:
        config.scl_weight = 0.0
    if args.model:
        config.model_name = args.model

    train()
