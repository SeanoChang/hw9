"""finetune_vit.py — HW9 Task 4.

Fine-tune a pretrained ViT-Base (vit_base_patch16_224 from timm) on the
same 20-class Food-101 subset used in Task 3, at 224x224 resolution.
Produces training-loss + validation-accuracy curves, a 4x4 prediction
grid, a parameter count, and a two-row comparison table against Task 3.
"""
from __future__ import annotations

import argparse
import json
import random as _random
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset


def _build_transforms():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    test_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    return train_tf, test_tf


def _parse_args():
    p = argparse.ArgumentParser(description='HW9 Task 4: ViT-Base fine-tune on Food-101/20')
    p.add_argument('--results-dir', default='results/task4')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--freeze-early', action='store_true',
                   help='Freeze patch embed + first 6 blocks for epochs 0-1')
    return p.parse_args()


def _remap(labels, label_map):
    return torch.tensor([label_map[int(l)] for l in labels], dtype=torch.long)


def _freeze_early_blocks(model, freeze: bool):
    for p in model.patch_embed.parameters():
        p.requires_grad_(not freeze)
    for i, block in enumerate(model.blocks):
        for p in block.parameters():
            p.requires_grad_(not (freeze and i < 6))


def _train_one_epoch(model, loader, optimizer, criterion, label_map, device):
    model.train()
    total = 0
    loss_sum = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = _remap(labels, label_map).to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        bs = images.size(0)
        total += bs
        loss_sum += loss.item() * bs
    return loss_sum / max(total, 1)


@torch.no_grad()
def _collect_predictions(model, loader, label_map, device):
    """Return (accuracy, preds, trues, imgs). ``imgs`` is a list of CPU tensors
    of per-sample shape (3, 224, 224)."""
    model.train(False)
    preds_all, trues_all, imgs_all = [], [], []
    correct = 0
    total = 0
    for images, labels in loader:
        images_dev = images.to(device)
        labels_dev = _remap(labels, label_map).to(device)
        preds = model(images_dev).argmax(dim=1)
        correct += (preds == labels_dev).sum().item()
        total += labels_dev.size(0)
        preds_all.extend(preds.cpu().tolist())
        trues_all.extend(labels_dev.cpu().tolist())
        imgs_all.extend(list(images.cpu()))
    return correct / max(total, 1), preds_all, trues_all, imgs_all


def _pick_grid_indices(preds, trues, n: int = 16, seed: int = 42):
    rng = _random.Random(seed)
    correct_idx = [i for i, (p, t) in enumerate(zip(preds, trues)) if p == t]
    wrong_idx = [i for i, (p, t) in enumerate(zip(preds, trues)) if p != t]
    rng.shuffle(correct_idx); rng.shuffle(wrong_idx)
    n_wrong = min(n // 2, len(wrong_idx))
    n_right = n - n_wrong
    return correct_idx[:n_right] + wrong_idx[:n_wrong]


def _denormalize(img):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (img * std + mean).clamp(0, 1)


def _save_grid(imgs, preds, trues, class_names, out_path):
    import matplotlib.pyplot as plt
    from hw9_utils import save_fig
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for i, ax in enumerate(axes.flat):
        ax.imshow(_denormalize(imgs[i]).permute(1, 2, 0).numpy())
        ax.axis('off')
        is_correct = preds[i] == trues[i]
        color = 'green' if is_correct else 'red'
        ax.set_title(f'pred: {class_names[preds[i]]}\ntrue: {class_names[trues[i]]}',
                     color=color, fontsize=9)
    fig.suptitle('Task 4 — sample test predictions (red = wrong)')
    fig.tight_layout()
    save_fig(fig, out_path)


def _save_curves(train_losses, test_accs, out_path):
    import matplotlib.pyplot as plt
    from hw9_utils import save_fig
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(range(1, len(train_losses) + 1), train_losses, marker='o')
    ax1.set_xlabel('epoch'); ax1.set_ylabel('train loss'); ax1.grid(True)
    ax1.set_title('Task 4 — training loss')
    ax2.plot(range(1, len(test_accs) + 1), [a * 100 for a in test_accs], marker='o', color='tab:orange')
    ax2.set_xlabel('epoch'); ax2.set_ylabel('test accuracy (%)'); ax2.grid(True)
    ax2.set_title('Task 4 — test accuracy')
    fig.tight_layout()
    save_fig(fig, out_path)


def _build_comparison_table(results_dir: Path):
    t3 = Path('results/task3/summary.json')
    t4j = json.loads((results_dir / 'summary.json').read_text())
    rows = [
        ('Model', 'Size', 'Pretrained?', 'Accuracy', 'Params'),
        ('---', '---', '---', '---', '---'),
    ]
    if t3.exists():
        t3j = json.loads(t3.read_text())
        rows.append(('visTransformer (Task 3)', '64^2', 'No',
                     f"{t3j['test_accuracy']*100:.2f}%",
                     f"{t3j['param_count']/1e6:.2f}M"))
    else:
        rows.append(('visTransformer (Task 3)', '64^2', 'No',
                     'TBD — task3 summary missing', 'TBD'))
    rows.append(('ViT-Base fine-tuned (Task 4)', '224^2', 'Yes',
                 f"{t4j['test_accuracy']*100:.2f}%",
                 f"{t4j['param_count']/1e6:.2f}M"))
    md = '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'
    (results_dir / 'comparison_table.md').write_text('# Task 4 — Model comparison\n\n' + md)


def main():
    from hw9_utils import FOOD20_CLASSES, make_food20, pick_device, save_json, set_seed

    args = _parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    device = pick_device()
    print(f'[task4] device={device}  epochs={args.epochs}  batch={args.batch_size}  lr={args.lr}')

    train_tf, test_tf = _build_transforms()
    train_set, label_map = make_food20('train', train_tf)
    test_set, _ = make_food20('test', test_tf)
    if args.smoke:
        train_set = Subset(train_set, list(range(min(256, len(train_set)))))
        test_set = Subset(test_set, list(range(min(128, len(test_set)))))
        args.epochs = 1
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    model = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=20).to(device)
    _freeze_early_blocks(model, args.freeze_early)
    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[task4] total params: {param_count:,}   trainable: {trainable_count:,}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_losses, test_accs = [], []
    for epoch in range(args.epochs):
        if args.freeze_early and epoch == 2:
            _freeze_early_blocks(model, False)
            print('[task4] unfroze all layers')
        tl = _train_one_epoch(model, train_loader, optimizer, criterion, label_map, device)
        acc, _, _, _ = _collect_predictions(model, test_loader, label_map, device)
        train_losses.append(tl); test_accs.append(acc)
        print(f'[task4] epoch {epoch+1}/{args.epochs}  train_loss={tl:.4f}  test_acc={acc*100:.2f}%')

    acc, preds, trues, imgs = _collect_predictions(model, test_loader, label_map, device)
    idxs = _pick_grid_indices(preds, trues, n=16, seed=42)
    grid_imgs = [imgs[i] for i in idxs]
    grid_preds = [preds[i] for i in idxs]
    grid_trues = [trues[i] for i in idxs]

    torch.save({'state_dict': model.state_dict(),
                'config': {'model': 'vit_base_patch16_224', 'num_classes': 20}},
               results_dir / 'checkpoint.pt')
    _save_curves(train_losses, test_accs, results_dir / 'loss_and_acc_curves.pdf')
    _save_grid(grid_imgs, grid_preds, grid_trues, FOOD20_CLASSES,
               results_dir / 'predictions_grid.pdf')
    save_json({
        'test_accuracy': test_accs[-1] if test_accs else 0.0,
        'param_count': param_count,
        'trainable_param_count': trainable_count,
        'train_losses': train_losses,
        'test_accuracies': test_accs,
        'epochs': args.epochs,
        'config': {'model': 'vit_base_patch16_224',
                   'batch_size': args.batch_size, 'lr': args.lr,
                   'weight_decay': args.weight_decay,
                   'freeze_early': args.freeze_early},
    }, results_dir / 'summary.json')

    _build_comparison_table(results_dir)

    final_acc = test_accs[-1] if test_accs else 0.0
    t3_path = Path('results/task3/summary.json')
    t3_acc = json.loads(t3_path.read_text())['test_accuracy'] if t3_path.exists() else None
    gap_str = (f"{(final_acc - t3_acc)*100:+.2f} percentage points"
               if t3_acc is not None else 'TBD (run task3 first)')
    (results_dir / 'notes.md').write_text(
        f"# Task 4 — analysis stubs\n\n"
        f"- Final test accuracy: **{final_acc*100:.2f}%**\n"
        f"- Task 3 test accuracy: {('%.2f%%' % (t3_acc*100)) if t3_acc is not None else 'N/A'}\n"
        f"- Accuracy gap (Task 4 - Task 3): {gap_str}\n"
        f"- ViT-Base total params: {param_count:,}\n\n"
        f"## Accuracy gap (§4.1.4.f)\n\n"
        f"[FILL IN - 1-2 paragraphs. Factors: model size (86M vs ~X M), image\n"
        f"resolution (224 vs 64), pretraining (ImageNet-1k vs none). Which factor\n"
        f"contributes most to the observed gap?]\n\n"
        f"## Model capacity and data requirements (§4.1.4.g)\n\n"
        f"[FILL IN - 1 paragraph. What would happen if you trained ViT-Base from\n"
        f"scratch on only 15k images? Reason about overfitting vs the need for\n"
        f"massive pretraining data for transformers without CNN-style inductive bias.]\n\n"
        f"## Connection to language-model pretraining (§4.1.4.h)\n\n"
        f"[FILL IN - 1 paragraph. Parallels between pretraining ViT on ImageNet and\n"
        f"pretraining a language model on a large text corpus.]\n")
    print('[task4] done.')


if __name__ == '__main__':
    main()
