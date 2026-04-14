"""attention_viz.py — HW9 Task 3.

Trains a Vision Transformer from scratch on a 20-class Food-101 subset,
extracts attention weights from each encoder layer, and visualizes the
class-token attention as both a full 65x65 heatmap and an 8x8 spatial
overlay on the original image.

Autograder contract (PDF §4.3.3): exposes
``extract_attention_weights(model, input_tensor)`` that returns a list of
length ``num_basic_encoders``, each entry a tensor of shape
``(num_atten_heads, seq_len, seq_len)`` whose rows sum to 1.

--------------------------------------------------------------------------
The AttentionHead, SelfAttention, BasicEncoder, MasterEncoder, and
PatchEmbeddingGenerator classes below are adapted from DLStudio 2.5.6
(Avi Kak, Transformers.py, class visTransformer). Modifications:
  (1) flattened inner classes to module level for a DLStudio-free API
  (2) replaced hardcoded .cuda() with device-agnostic .to(device)
  (3) replaced fixed max_seq_length buffers with runtime-shaped buffers
  (4) added self.attention_weights storage in AttentionHead.forward
  (5) added get_attention_weights() methods threading up the encoder stack
Source: https://engineering.purdue.edu/kak/distDLS/
--------------------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):
    """Single-head scaled dot-product self-attention.

    Stores the post-softmax attention matrix as ``self.attention_weights``
    on every forward pass (PDF §3.3.2).
    """

    def __init__(self, qkv_size: int):
        super().__init__()
        self.qkv_size = qkv_size
        self.WQ = nn.Linear(qkv_size, qkv_size, bias=False)
        self.WK = nn.Linear(qkv_size, qkv_size, bias=False)
        self.WV = nn.Linear(qkv_size, qkv_size, bias=False)
        self.softmax = nn.Softmax(dim=-1)
        self.attention_weights: torch.Tensor | None = None

    def forward(self, sent_embed_slice: torch.Tensor) -> torch.Tensor:
        Q = self.WQ(sent_embed_slice)
        K = self.WK(sent_embed_slice)
        V = self.WV(sent_embed_slice)
        QK_dot_prod = Q @ K.transpose(-2, -1)
        rowwise_softmax_normalizations = self.softmax(QK_dot_prod)
        self.attention_weights = rowwise_softmax_normalizations.detach()
        Z = rowwise_softmax_normalizations @ V
        coeff = 1.0 / math.sqrt(self.qkv_size)
        return coeff * Z


class SelfAttention(nn.Module):
    """Multi-head self-attention: splits embedding into ``num_atten_heads``
    slices of size ``qkv_size = embedding_size // num_atten_heads``, runs an
    ``AttentionHead`` per slice, and concatenates outputs.

    Unlike DLStudio's version, the concat buffer is allocated at runtime shape
    (using ``sentence_tensor.shape[1]``) so the same instance works for any
    sequence length — required by the autograder's ``seq_len=5`` dummy input.
    """

    def __init__(self, embedding_size: int, num_atten_heads: int):
        super().__init__()
        assert embedding_size % num_atten_heads == 0
        self.embedding_size = embedding_size
        self.num_atten_heads = num_atten_heads
        self.qkv_size = embedding_size // num_atten_heads
        self.attention_heads_arr = nn.ModuleList(
            [AttentionHead(self.qkv_size) for _ in range(num_atten_heads)])

    def forward(self, sentence_tensor: torch.Tensor) -> torch.Tensor:
        B, T, _ = sentence_tensor.shape
        concat = torch.zeros(
            B, T, self.num_atten_heads * self.qkv_size,
            device=sentence_tensor.device, dtype=sentence_tensor.dtype)
        for i, head in enumerate(self.attention_heads_arr):
            s, e = i * self.qkv_size, (i + 1) * self.qkv_size
            concat[:, :, s:e] = head(sentence_tensor[:, :, s:e])
        return concat

    def get_attention_weights(self) -> torch.Tensor:
        """Stack per-head attention into ``(num_heads, seq_len, seq_len)``.

        Squeezes the batch dimension — the autograder contract tests batch=1.
        """
        return torch.stack(
            [h.attention_weights.squeeze(0) for h in self.attention_heads_arr],
            dim=0)


class BasicEncoder(nn.Module):
    """One transformer encoder block (post-LN / TransformerFG variant):
    self-attention + residual + LayerNorm + 2-layer FFN + residual + LayerNorm.
    """

    def __init__(self, embedding_size: int, num_atten_heads: int):
        super().__init__()
        self.self_attention_layer = SelfAttention(embedding_size, num_atten_heads)
        self.norm1 = nn.LayerNorm(embedding_size)
        self.W1 = nn.Linear(embedding_size, 4 * embedding_size)
        self.W2 = nn.Linear(4 * embedding_size, embedding_size)
        self.norm2 = nn.LayerNorm(embedding_size)

    def forward(self, sentence_tensor: torch.Tensor) -> torch.Tensor:
        x = sentence_tensor.float()
        attn_out = self.self_attention_layer(x)
        n1 = self.norm1(attn_out + x)
        ffn_out = self.W2(F.relu(self.W1(n1)))
        return self.norm2(ffn_out + n1)

    def get_attention_weights(self) -> torch.Tensor:
        return self.self_attention_layer.get_attention_weights()


class MasterEncoder(nn.Module):
    """Stack of ``num_basic_encoders`` BasicEncoder blocks."""

    def __init__(self, embedding_size: int, num_basic_encoders: int, num_atten_heads: int):
        super().__init__()
        self.basic_encoder_arr = nn.ModuleList(
            [BasicEncoder(embedding_size, num_atten_heads)
             for _ in range(num_basic_encoders)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for be in self.basic_encoder_arr:
            x = be(x)
        return x

    def get_attention_weights(self) -> list[torch.Tensor]:
        """One ``(num_heads, seq_len, seq_len)`` tensor per BasicEncoder."""
        return [be.get_attention_weights() for be in self.basic_encoder_arr]


class PatchEmbeddingGenerator(nn.Module):
    """Linear patch embedding + learned absolute positional encoding.

    Input  shape: ``(B, num_patches, patch_dim)`` where ``patch_dim = patch_size**2 * 3``.
    Output shape: ``(B, num_patches, embedding_size)``.
    """

    def __init__(self, num_patches: int, patch_dimen: int, embedding_size: int):
        super().__init__()
        self.num_patches = num_patches
        self.patch_dimen = patch_dimen
        self.embed = nn.Linear(patch_dimen, embedding_size)
        self.positional_encodings = nn.Parameter(
            torch.randn(1, num_patches, embedding_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x) + self.positional_encodings


class VisionTransformer(nn.Module):
    """DLStudio-free Vision Transformer.

    Two forward paths:
      - ``forward(images)`` for training: (B, 3, H, W) -> class logits.
      - ``forward_from_embeddings(x)`` for the autograder: (B, seq_len, E) -> encoder output.
    """

    def __init__(self, image_size: int = 64, patch_size: int = 8,
                 embedding_size: int = 128, num_basic_encoders: int = 2,
                 num_atten_heads: int = 4, num_classes: int = 20,
                 device: str | torch.device = 'cpu'):
        super().__init__()
        assert image_size % patch_size == 0, \
            f"image_size ({image_size}) must be divisible by patch_size ({patch_size})"
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dimen = patch_size * patch_size * 3
        self.embedding_size = embedding_size
        self.num_basic_encoders = num_basic_encoders
        self.num_atten_heads = num_atten_heads
        self.num_classes = num_classes

        self.patch_embed = PatchEmbeddingGenerator(
            self.num_patches, self.patch_dimen, embedding_size)
        self.class_token = nn.Parameter(torch.randn(1, 1, embedding_size))
        self.master_encoder = MasterEncoder(
            embedding_size, num_basic_encoders, num_atten_heads)
        self.fc = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(embedding_size, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def unfold_patches(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, num_patches, patch_dim)."""
        p = self.patch_size
        x = images.unfold(2, p, p).unfold(3, p, p)              # (B, 3, H/p, W/p, p, p)
        x = x.contiguous().view(images.shape[0], 3, -1, p, p)   # (B, 3, num_patches, p, p)
        x = x.permute(0, 2, 1, 3, 4).contiguous()               # (B, num_patches, 3, p, p)
        return x.view(images.shape[0], -1, self.patch_dimen)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B = images.shape[0]
        patches = self.unfold_patches(images)
        embeds = self.patch_embed(patches)
        class_tokens = self.class_token.expand(B, -1, -1)
        x = torch.cat([class_tokens, embeds], dim=1)
        x = self.master_encoder(x)
        return self.fc(x[:, 0])

    def forward_from_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Runs only the encoder stack on a pre-embedded sequence."""
        return self.master_encoder(x)


def extract_attention_weights(model: VisionTransformer, input_tensor: torch.Tensor) -> list[torch.Tensor]:
    """Runs a forward pass through ``model.master_encoder`` and returns the
    per-layer attention weights.

    Args:
        model: A VisionTransformer instance with ``.master_encoder``.
        input_tensor: Tensor of shape ``(B, seq_len, embedding_size)`` already
            including the class-token row at position 0.

    Returns:
        A list of length ``num_basic_encoders``. Each entry is a tensor of
        shape ``(num_atten_heads, seq_len, seq_len)`` where each row sums to 1
        (softmax-normalized).
    """
    model.train(False)  # inference mode
    with torch.no_grad():
        model.master_encoder(input_tensor)
    return model.master_encoder.get_attention_weights()


# ---------------------------------------------------------------------------
# Training and visualization (not imported by the autograder)
# ---------------------------------------------------------------------------

def _build_transforms():
    import torchvision.transforms as T
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = T.Compose([
        T.RandomResizedCrop(64),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    test_tf = T.Compose([
        T.Resize(72),
        T.CenterCrop(64),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    return train_tf, test_tf


def _remap_labels(labels: torch.Tensor, label_map: dict) -> torch.Tensor:
    return torch.tensor([label_map[int(l)] for l in labels], dtype=torch.long)


def _train_one_epoch(model, loader, optimizer, criterion, label_map, device):
    model.train()
    total_loss = 0.0
    n = 0
    for images, labels in loader:
        labels = _remap_labels(labels, label_map).to(device)
        images = images.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        bs = images.size(0)
        total_loss += loss.item() * bs
        n += bs
    return total_loss / max(n, 1)


@torch.no_grad()
def _evaluate_test(model, loader, label_map, device, num_classes: int = 20):
    model.train(False)
    correct = 0
    total = 0
    per_class_correct = [0] * num_classes
    per_class_total = [0] * num_classes
    for images, labels in loader:
        labels = _remap_labels(labels, label_map).to(device)
        images = images.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        for p, t in zip(preds.cpu().tolist(), labels.cpu().tolist()):
            per_class_total[t] += 1
            if p == t:
                per_class_correct[t] += 1
    acc = correct / max(total, 1)
    per_class_acc = [c / max(n, 1) for c, n in zip(per_class_correct, per_class_total)]
    return acc, per_class_acc


def _save_loss_curve(train_losses, test_accs, out_path):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(range(1, len(train_losses) + 1), train_losses, marker='o')
    ax1.set_xlabel('epoch'); ax1.set_ylabel('train loss'); ax1.grid(True)
    ax1.set_title('Task 3 — training loss')
    ax2.plot(range(1, len(test_accs) + 1), [a * 100 for a in test_accs], marker='o', color='tab:orange')
    ax2.set_xlabel('epoch'); ax2.set_ylabel('test accuracy (%)'); ax2.grid(True)
    ax2.set_title('Task 3 — test accuracy')
    fig.tight_layout()
    from hw9_utils import save_fig
    save_fig(fig, out_path)


def _parse_args():
    p = argparse.ArgumentParser(description='HW9 Task 3: visTransformer on Food-101/20')
    p.add_argument('--results-dir', default='results/task3')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--skip-viz', action='store_true')
    return p.parse_args()


def main():
    from hw9_utils import FOOD20_CLASSES, make_food20, pick_device, save_json, set_seed
    from torch.utils.data import DataLoader, Subset

    args = _parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    device = pick_device()
    print(f'[task3] device={device}  epochs={args.epochs}  batch={args.batch_size}  lr={args.lr}')

    train_tf, test_tf = _build_transforms()
    train_set, label_map = make_food20('train', train_tf)
    test_set, _ = make_food20('test', test_tf)
    if args.smoke:
        train_set = Subset(train_set, list(range(min(256, len(train_set)))))
        test_set = Subset(test_set, list(range(min(128, len(test_set)))))
        args.epochs = 1
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=2, pin_memory=True)

    model = VisionTransformer(
        image_size=64, patch_size=8, embedding_size=128,
        num_basic_encoders=2, num_atten_heads=4, num_classes=20,
        device=str(device)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[task3] trainable params: {param_count:,}')

    train_losses: list[float] = []
    test_accs: list[float] = []
    per_class_acc: list[float] = []
    for epoch in range(args.epochs):
        tl = _train_one_epoch(model, train_loader, optimizer, criterion, label_map, device)
        acc, per_class_acc = _evaluate_test(model, test_loader, label_map, device)
        train_losses.append(tl)
        test_accs.append(acc)
        print(f'[task3] epoch {epoch+1}/{args.epochs}  train_loss={tl:.4f}  test_acc={acc*100:.2f}%')

    torch.save({
        'state_dict': model.state_dict(),
        'config': dict(image_size=64, patch_size=8, embedding_size=128,
                       num_basic_encoders=2, num_atten_heads=4, num_classes=20),
    }, results_dir / 'checkpoint.pt')
    _save_loss_curve(train_losses, test_accs, results_dir / 'loss_curve.pdf')
    save_json({
        'test_accuracy': test_accs[-1] if test_accs else 0.0,
        'per_class_accuracy': {FOOD20_CLASSES[i]: a for i, a in enumerate(per_class_acc)},
        'train_losses': train_losses,
        'test_accuracies': test_accs,
        'param_count': param_count,
        'epochs': args.epochs,
        'config': {'image_size': 64, 'patch_size': 8, 'embedding_size': 128,
                   'num_basic_encoders': 2, 'num_atten_heads': 4, 'num_classes': 20,
                   'batch_size': args.batch_size, 'lr': args.lr,
                   'weight_decay': args.weight_decay},
    }, results_dir / 'summary.json')

    (results_dir / 'notes_attention_mods.md').write_text(
        "# Attention extraction modifications\n\n"
        "Five classes from DLStudio's `visTransformer` (AttentionHead, SelfAttention,\n"
        "BasicEncoder, MasterEncoder, PatchEmbeddingGenerator) were copied into\n"
        "`attention_viz.py` and flattened from inner-class nesting to module-level.\n"
        "In `AttentionHead.forward`, after the softmax line produces\n"
        "`rowwise_softmax_normalizations`, a detached copy is stored as\n"
        "`self.attention_weights`. A `get_attention_weights()` method on `SelfAttention`\n"
        "stacks the per-head tensors (squeezing the batch dimension) into shape\n"
        "`(num_heads, seq_len, seq_len)`; `BasicEncoder` exposes the same via its\n"
        "self-attention layer; `MasterEncoder` returns a list with one such tensor per\n"
        "basic encoder layer. The public `extract_attention_weights(model, input_tensor)`\n"
        "function runs the encoder forward under `torch.no_grad()` and returns that\n"
        "list. Hardcoded `.cuda()` calls were replaced with device-agnostic `.to(device)`\n"
        "and the self-attention output buffer is now allocated at runtime shape so the\n"
        "same model accepts any sequence length (needed for the autograder's seq_len=5\n"
        "test input).\n")

    if not args.skip_viz:
        _run_visualization(model, test_set, label_map, device, results_dir)

    print('[task3] done.')


# ---------------------------------------------------------------------------
# Visualization — Part A (4 images) + Part B (2 similarity pairs)
# ---------------------------------------------------------------------------

_PART_A_CLASSES = ['pizza', 'ramen', 'steak', 'donuts']
_PART_B_PAIRS = [
    ('spaghetti_bolognese', 'spaghetti_carbonara'),
    ('filet_mignon', 'steak'),
]


def _denormalize(img: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (img.cpu() * std + mean).clamp(0, 1)


@torch.no_grad()
def _find_correctly_classified(model, dataset, label_map, device, target_class_name: str,
                               max_samples: int = 500):
    from hw9_utils import FOOD20_CLASSES
    target_idx = FOOD20_CLASSES.index(target_class_name)
    model.train(False)
    checked = 0
    for idx in range(len(dataset)):
        img, raw_label = dataset[idx]
        if label_map[int(raw_label)] != target_idx:
            continue
        pred = model(img.unsqueeze(0).to(device)).argmax(dim=1).item()
        checked += 1
        if pred == target_idx:
            return img, idx
        if checked >= max_samples:
            break
    return None, None


def _render_part_a_image(model, img: torch.Tensor, class_name: str, out_dir: Path, device):
    import matplotlib.pyplot as plt
    from hw9_utils import save_fig
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train(False)
    with torch.no_grad():
        _ = model(img.unsqueeze(0).to(device))
    attn = model.master_encoder.basic_encoder_arr[-1].get_attention_weights().cpu()  # (4,65,65)
    torch.save(attn, out_dir / 'attention_sample.pt')
    head_idx = 0
    full = attn[head_idx].numpy()
    cls_row = full[0, 1:]
    spatial = cls_row.reshape(8, 8)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(_denormalize(img).permute(1, 2, 0).numpy()); ax.axis('off'); ax.set_title(class_name)
    save_fig(fig, out_dir / 'original.png')

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(full, cmap='viridis')
    ax.set_title(f'{class_name}: attention (last encoder, head 0)')
    ax.set_xlabel('key position (0 = class token, 1-64 = patches)')
    ax.set_ylabel('query position')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, out_dir / 'heatmap.png')

    spatial_t = torch.tensor(spatial).unsqueeze(0).unsqueeze(0)
    upsampled = F.interpolate(spatial_t, size=(64, 64), mode='bilinear',
                              align_corners=False)[0, 0].numpy()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(_denormalize(img).permute(1, 2, 0).numpy())
    ax.imshow(upsampled, cmap='inferno', alpha=0.5)
    ax.axis('off'); ax.set_title(f'{class_name}: class-token spatial attention')
    save_fig(fig, out_dir / 'overlay.png')

    top5 = np.argsort(cls_row)[-5:][::-1].tolist()
    return {'class': class_name, 'top5_patches': top5,
            'max_attention': float(cls_row.max()),
            'mean_attention': float(cls_row.mean())}


def _run_part_a(model, dataset, label_map, device, results_dir: Path) -> list[dict]:
    part_a_dir = results_dir / 'partA'
    part_a_dir.mkdir(parents=True, exist_ok=True)
    notes = ['# Part A — per-image attention analysis\n']
    infos = []
    for cls in _PART_A_CLASSES:
        img, _ = _find_correctly_classified(model, dataset, label_map, device, cls)
        if img is None:
            print(f'[task3][partA] no correctly-classified test image for {cls}')
            notes.append(f'\n## {cls}\n\n_No correctly classified image found._\n')
            continue
        info = _render_part_a_image(model, img, cls, part_a_dir / cls, device)
        infos.append(info)
        notes.append(
            f"\n## {cls}\n\n"
            f"- Top-5 attended patches (0-63 on the 8x8 grid): {info['top5_patches']}\n"
            f"- Max / mean class-token attention over patches: "
            f"{info['max_attention']:.4f} / {info['mean_attention']:.4f}\n\n"
            f"[FILL IN — 2-3 sentences describing where the class token focuses,\n"
            f"informed by the overlay in `{cls}/overlay.png`.]\n")
    (part_a_dir / 'notes_partA.md').write_text(''.join(notes))
    return infos


def _render_part_b_pair(model, img_a, img_b, name_a, name_b, out_dir: Path, device):
    import matplotlib.pyplot as plt
    from hw9_utils import save_fig
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train(False)
    with torch.no_grad():
        _ = model(img_a.unsqueeze(0).to(device))
        attn_a = model.master_encoder.basic_encoder_arr[-1].get_attention_weights().cpu()
        _ = model(img_b.unsqueeze(0).to(device))
        attn_b = model.master_encoder.basic_encoder_arr[-1].get_attention_weights().cpu()
    torch.save({'a': attn_a, 'b': attn_b}, out_dir / 'attention_samples.pt')

    spa = attn_a[0, 0, 1:].reshape(8, 8).numpy()
    spb = attn_b[0, 0, 1:].reshape(8, 8).numpy()
    upa = F.interpolate(torch.tensor(spa)[None, None], size=(64, 64),
                        mode='bilinear', align_corners=False)[0, 0].numpy()
    upb = F.interpolate(torch.tensor(spb)[None, None], size=(64, 64),
                        mode='bilinear', align_corners=False)[0, 0].numpy()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, img, up, name in zip(axes, [img_a, img_b], [upa, upb], [name_a, name_b]):
        ax.imshow(_denormalize(img).permute(1, 2, 0).numpy())
        ax.imshow(up, cmap='inferno', alpha=0.5)
        ax.axis('off'); ax.set_title(name)
    fig.suptitle(f'Class-token attention: {name_a} vs {name_b}')
    save_fig(fig, out_dir / 'pair_overlay.pdf')

    top_a = np.argsort(attn_a[0, 0, 1:].numpy())[-5:][::-1].tolist()
    top_b = np.argsort(attn_b[0, 0, 1:].numpy())[-5:][::-1].tolist()
    na = attn_a[0, 0, 1:].numpy(); nb = attn_b[0, 0, 1:].numpy()
    na = na / (na.sum() + 1e-9); nb = nb / (nb.sum() + 1e-9)
    l1 = float(np.abs(na - nb).sum())
    return {'top_a': top_a, 'top_b': top_b, 'l1_diff': l1}


def _run_part_b(model, dataset, label_map, device, results_dir: Path) -> list[dict]:
    part_b_dir = results_dir / 'partB'
    part_b_dir.mkdir(parents=True, exist_ok=True)
    notes = ['# Part B — comparative analysis for similar pairs\n']
    infos = []
    for (name_a, name_b) in _PART_B_PAIRS:
        img_a, _ = _find_correctly_classified(model, dataset, label_map, device, name_a)
        img_b, _ = _find_correctly_classified(model, dataset, label_map, device, name_b)
        if img_a is None or img_b is None:
            notes.append(f'\n## {name_a} vs {name_b}\n\n_One or both classes had no correctly classified image._\n')
            continue
        tag = f'pair_{name_a.split("_")[0]}'
        info = _render_part_b_pair(model, img_a, img_b, name_a, name_b, part_b_dir / tag, device)
        infos.append({'pair': f'{name_a} vs {name_b}', **info})
        notes.append(
            f"\n## {name_a} vs {name_b}\n\n"
            f"- Top-5 attended patches ({name_a}): {info['top_a']}\n"
            f"- Top-5 attended patches ({name_b}): {info['top_b']}\n"
            f"- L1 distance between normalized class-token attention vectors: {info['l1_diff']:.4f}\n\n"
            f"[FILL IN — 3-5 sentences comparing where the model looks in these two classes.]\n")
    (part_b_dir / 'notes_partB.md').write_text(''.join(notes))
    return infos


def _run_visualization(model, dataset, label_map, device, results_dir: Path):
    print('[task3][viz] Part A')
    _run_part_a(model, dataset, label_map, device, results_dir)
    print('[task3][viz] Part B')
    _run_part_b(model, dataset, label_map, device, results_dir)

    summary = json.loads((results_dir / 'summary.json').read_text())
    acc = summary['test_accuracy']
    (results_dir / 'notes.md').write_text(
        f"# Task 3 — training observations\n\n"
        f"- Final test accuracy: **{acc*100:.2f}%** (random-guess baseline: 5.00%)\n"
        f"- Ratio over random: {acc/0.05:.2f}x\n"
        f"- Final train loss: {summary['train_losses'][-1]:.4f}\n"
        f"- Epochs: {summary['epochs']}\n"
        f"- Trainable parameters: {summary['param_count']:,}\n\n"
        f"## Did the model converge?\n\n"
        f"[FILL IN — 2 sentences; reference `loss_curve.pdf`.]\n\n"
        f"## Accuracy vs random guessing\n\n"
        f"[FILL IN — 1-2 sentences contextualizing vs the PDF's 20-50% expected range.]\n")


if __name__ == '__main__':
    main()
