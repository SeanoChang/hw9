"""task2_run.py — HW9 Task 2.

Thin wrapper around DLStudio's visTransformer on CIFAR-10. Training uses
DLStudio's function (via os.chdir into results/task2/); the final test pass
is hand-written so we get a clean integer confusion matrix.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch


HYPERPARAMS = dict(
    image_size=(32, 32),
    patch_size=(8, 8),
    embedding_size=256,
    num_basic_encoders=8,
    num_atten_heads=4,
    batch_size=48,
    learning_rate=1e-4,
    epochs=40,
)


def _parse_args():
    p = argparse.ArgumentParser(description='HW9 Task 2: DLStudio visTransformer on CIFAR-10')
    p.add_argument('--results-dir', default='results/task2')
    p.add_argument('--epochs', type=int, default=HYPERPARAMS['epochs'])
    p.add_argument('--dataroot', default=None,
                   help='Absolute path to CIFAR-10 root. Default: <project>/data/CIFAR-10')
    return p.parse_args()


def _self_written_test(vit, device) -> tuple[float, list[float], np.ndarray]:
    """Reload DLStudio's saved checkpoints and compute accuracy + confusion."""
    from Transformers import visTransformer
    patch_embed = visTransformer.PatchEmbeddingGenerator(vit)
    patch_embed.load_state_dict(torch.load(vit.dl_studio.path_saved_model + '_1',
                                            map_location=device))
    patch_embed.to(device)
    vit.load_state_dict(torch.load(vit.dl_studio.path_saved_model + '_0',
                                   map_location=device))
    vit.to(device)
    vit.train(False)
    patch_embed.train(False)
    n_classes = len(vit.dl_studio.class_labels)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    correct = 0; total = 0
    per_class_correct = [0] * n_classes
    per_class_total = [0] * n_classes
    with torch.no_grad():
        for images, labels in vit.test_data_loader:
            images = images.to(device)
            patches = images.unfold(2, vit.patch_size[0], vit.patch_size[1]) \
                            .unfold(3, vit.patch_size[0], vit.patch_size[1])
            patch_embeds = patch_embed(patches)
            class_tokens = vit.class_token.expand(labels.shape[0], -1, -1)
            x = torch.cat([class_tokens, patch_embeds], dim=1)
            enc_out = vit.master_encoder(x)
            preds = vit.fc(enc_out[:, 0]).argmax(dim=1)
            for p, t in zip(preds.cpu().numpy(), labels.cpu().numpy()):
                confusion[int(t), int(p)] += 1
                per_class_total[int(t)] += 1
                if int(p) == int(t):
                    per_class_correct[int(t)] += 1
                    correct += 1
                total += 1
    acc = correct / max(total, 1)
    per_class_acc = [c / max(n, 1) for c, n in zip(per_class_correct, per_class_total)]
    return acc, per_class_acc, confusion


def _save_confusion_matrix(confusion: np.ndarray, class_names: list[str],
                           out_pdf: Path, out_csv: Path):
    import matplotlib.pyplot as plt
    from hw9_utils import save_fig
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(confusion, cmap='Blues')
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    ax.set_xlabel('predicted'); ax.set_ylabel('true')
    ax.set_title('Task 2 — CIFAR-10 confusion matrix (counts)')
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            ax.text(j, i, str(confusion[i, j]), ha='center', va='center',
                    color='white' if confusion[i, j] > confusion.max() / 2 else 'black',
                    fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, out_pdf)
    header = ',' + ','.join(class_names) + '\n'
    lines = [header]
    for i, row in enumerate(confusion):
        lines.append(class_names[i] + ',' + ','.join(str(v) for v in row) + '\n')
    out_csv.write_text(''.join(lines))


def _parse_losses_from_stdout(path: Path) -> list[dict]:
    if not path.exists():
        return []
    pat = re.compile(r'epoch:\s*(\d+)/\d+\s+(?:iter|i):\s*(\d+).*loss:\s*([\d.]+)')
    out = []
    for line in path.read_text().splitlines():
        m = pat.search(line)
        if m:
            out.append({'epoch': int(m.group(1)), 'iter': int(m.group(2)),
                        'loss': float(m.group(3))})
    return out


def main():
    from hw9_utils import set_seed
    args = _parse_args()
    set_seed(0)
    project_root = Path(__file__).resolve().parent
    cifar_root = Path(args.dataroot).resolve() if args.dataroot else (project_root / 'data' / 'CIFAR-10')
    results_dir = (project_root / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    cwd_before = os.getcwd()
    try:
        os.chdir(results_dir)
        from DLStudio import DLStudio
        from Transformers import visTransformer

        classes = ('plane', 'car', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')
        try:
            dls = DLStudio(
                dataroot=str(cifar_root) + os.sep,
                image_size=HYPERPARAMS['image_size'],
                path_saved_model='./saved_visTran_model',
                learning_rate=HYPERPARAMS['learning_rate'],
                epochs=args.epochs,
                batch_size=HYPERPARAMS['batch_size'],
                classes=classes,
                use_gpu=True,
            )
        except Exception as e:
            print(f'[task2] use_gpu=True failed ({e!r}); falling back to use_gpu=False')
            dls = DLStudio(
                dataroot=str(cifar_root) + os.sep,
                image_size=HYPERPARAMS['image_size'],
                path_saved_model='./saved_visTran_model',
                learning_rate=HYPERPARAMS['learning_rate'],
                epochs=args.epochs,
                batch_size=HYPERPARAMS['batch_size'],
                classes=classes,
                use_gpu=False,
            )
        vit = visTransformer(
            dl_studio=dls,
            patch_size=HYPERPARAMS['patch_size'],
            embedding_size=HYPERPARAMS['embedding_size'],
            num_basic_encoders=HYPERPARAMS['num_basic_encoders'],
            num_atten_heads=HYPERPARAMS['num_atten_heads'],
            save_checkpoints=True,
            checkpoint_freq=10,
        )
        vit.load_cifar_10_dataset()
        dls.load_cifar_10_dataset()
        param_count = sum(p.numel() for p in vit.parameters() if p.requires_grad)
        print(f'[task2] trainable params: {param_count:,}')

        vit.run_code_for_training_visTransformer(
            dls, vit,
            display_train_loss=True,
            checkpoint_dir='checkpoints_visTrans')

        device = vit.dl_studio.device
        acc, per_class_acc, confusion = _self_written_test(vit, device)
        print(f'[task2] test accuracy: {acc*100:.2f}%')

        for candidate in [Path(f'training_loss_{args.epochs}.png'),
                          Path(f'training_loss_visTransformer_{args.epochs}.png'),
                          Path(f'training_loss_vit_{args.epochs}.png')]:
            if candidate.exists():
                candidate.replace('loss_curve.png')
                break

        class_names = list(dls.class_labels)
        _save_confusion_matrix(confusion, class_names,
                               Path('confusion_matrix.pdf'),
                               Path('confusion_matrix.csv'))

        losses = _parse_losses_from_stdout(Path('stdout.log'))
        Path('train_loss_per_iter.json').write_text(json.dumps({'losses': losses}, indent=2))

        Path('summary.json').write_text(json.dumps({
            'test_accuracy': acc,
            'per_class_accuracy': {c: a for c, a in zip(class_names, per_class_acc)},
            'param_count': param_count,
            'epochs': args.epochs,
            'hyperparameters': {k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in HYPERPARAMS.items()},
        }, indent=2))

        Path('notes.md').write_text(
            f"# Task 2 — notes and report stubs\n\n"
            f"- Overall test accuracy: **{acc*100:.2f}%**\n"
            f"- Epochs: {args.epochs}\n"
            f"- Trainable parameters: {param_count:,}\n\n"
            f"## Patch embedding (§4.1.2.e)\n\n"
            f"[FILL IN — CIFAR-10 is 32x32x3. With 8x8 patches, how many patches P\n"
            f"per image? Raw-pixel dimensionality per patch before embedding?\n"
            f"Shape of the tensor after the Linear embedding (ignoring batch)?]\n\n"
            f"## Class token (§4.1.2.f)\n\n"
            f"[FILL IN — Shape of the tensor fed into MasterEncoder after class-token\n"
            f"prepending. Why does the class token, after all self-attention layers,\n"
            f"contain enough info to predict the image class?]\n\n"
            f"## Positional encoding (§4.1.2.g)\n\n"
            f"[FILL IN — Why are positional encodings necessary for a ViT? What\n"
            f"happens if you remove them? (Self-attention treats input as a set.)]\n")
    finally:
        os.chdir(cwd_before)
    print('[task2] done.')


if __name__ == '__main__':
    main()
