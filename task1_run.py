"""task1_run.py — HW9 Task 1.

Thin wrapper around DLStudio's TransformerFG. All DLStudio side-effect files
(loss PNG, checkpoints, translations TXT) land in ``results/task1/`` because
we ``os.chdir`` there before invoking DLStudio. Dataroot is kept as an
absolute path so DLStudio still finds the English-Spanish archive.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


HYPERPARAMS = dict(
    batch_size=50,
    embedding_size=256,
    num_basic_encoders=4,
    num_basic_decoders=4,
    num_atten_heads=4,
    num_warmup_steps=4000,
    masking=True,
    epochs=4,
)


def _parse_args():
    p = argparse.ArgumentParser(description='HW9 Task 1: DLStudio TransformerFG on en-es')
    p.add_argument('--results-dir', default='results/task1')
    p.add_argument('--epochs', type=int, default=HYPERPARAMS['epochs'])
    p.add_argument('--data-archive', default='en_es_xformer_8_90000.tar.gz')
    p.add_argument('--data-root', default=None,
                   help='Absolute path to data dir (default: <project>/data).')
    return p.parse_args()


def _parse_translations_file(path: Path) -> list[tuple[str, str, str]]:
    text = path.read_text()
    pat = re.compile(
        r"The input sentence pair:\s*\[(['\"])(.*?)\1\]\s*\[(['\"])(.*?)\3\]\s*\n\s*"
        r"The translation produced by TransformerFG:\s*(.+?)(?=(?:\n{2,}The input sentence pair:|\Z))",
        re.DOTALL)
    triples = []
    for m in pat.finditer(text):
        src = m.group(2).strip()
        tgt = m.group(4).strip()
        pred = m.group(5).strip()
        triples.append((src, tgt, pred))
    return triples


def _normalize_tokens(sentence: str) -> list[str]:
    toks = sentence.strip().split()
    if toks and toks[0] == 'SOS':
        toks = toks[1:]
    while toks and toks[-1] == 'EOS':
        toks.pop()
    return [t.lower() for t in toks]


def _label(pred: str, tgt: str) -> str:
    return 'CORRECT' if _normalize_tokens(pred) == _normalize_tokens(tgt) else 'ERROR'


def _parse_losses_from_stdout(path: Path) -> list[dict]:
    if not path.exists():
        return []
    pat = re.compile(r'epoch:\s*(\d+)/\d+\s+(?:iter|i):\s*(\d+).*loss:\s*([\d.]+)')
    out = []
    for line in path.read_text().splitlines():
        m = pat.search(line)
        if m:
            out.append({'epoch': int(m.group(1)), 'iter': int(m.group(2)), 'loss': float(m.group(3))})
    return out


def _write_notes(results_dir: Path, accuracy_fraction: str, epochs: int):
    (results_dir / 'notes.md').write_text(
        f"# Task 1 — notes and report stubs\n\n"
        f"- Accuracy fraction on 20 random sampled pairs: **{accuracy_fraction}**\n"
        f"- Epochs trained: {epochs}\n"
        f"- Warmup steps: {HYPERPARAMS['num_warmup_steps']}\n\n"
        f"## Warm-up phase observations (§4.1.1.d)\n\n"
        f"[FILL IN — 1 paragraph. Read `train_loss_per_iter.json` and look at\n"
        f"`loss_curve.png`; comment on how the loss behaves during the first\n"
        f"{HYPERPARAMS['num_warmup_steps']} iterations (warm-up) vs after.]\n\n"
        f"## Self-attention computation (§4.1.1.e)\n\n"
        f"[FILL IN — Referring to Eq. (3) on Slide 20: explain how Q*K^T produces\n"
        f"an N_w x N_w attention map; what row i represents after `nn.Softmax`\n"
        f"normalization; and why the result is divided by sqrt(M).]\n\n"
        f"## Multi-headed attention (§4.1.1.f)\n\n"
        f"[FILL IN — With embedding_size=256 and 4 heads, qkv_size=64. Explain\n"
        f"why multiple heads can capture different attention patterns vs a single\n"
        f"head operating on the full embedding.]\n\n"
        f"## TransformerFG vs TransformerPreLN (§4.1.1.g)\n\n"
        f"[FILL IN — Describe where LayerNorm is applied in each variant\n"
        f"(Slide 68). Explain why post-LN TransformerFG requires learning-rate\n"
        f"warm-up while pre-LN does not (Slides 70-75).]\n")


def main():
    from hw9_utils import set_seed
    args = _parse_args()
    set_seed(0)  # DLStudio example default

    project_root = Path(__file__).resolve().parent
    data_root_abs = Path(args.data_root).resolve() if args.data_root else (project_root / 'data')
    if not (data_root_abs / args.data_archive).exists():
        sys.exit(f"[task1] ERROR: {args.data_archive} not found in {data_root_abs}. "
                 "Download from https://engineering.purdue.edu/kak/distDLS/ (see setup.sh).")

    results_dir = (project_root / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    cwd_before = os.getcwd()
    try:
        os.chdir(results_dir)
        print(f'[task1] cwd={results_dir}')
        print(f'[task1] dataroot={data_root_abs}')

        from DLStudio import DLStudio
        from Transformers import TransformerFG

        path_saved_model = {
            'encoder_FG': './saved_encoder_FG',
            'decoder_FG': './saved_decoder_FG',
            'embeddings_generator_en_FG': './saved_embeddings_generator_en_FG',
            'embeddings_generator_es_FG': './saved_embeddings_generator_es_FG',
        }
        try:
            dls = DLStudio(
                dataroot=str(data_root_abs) + os.sep,
                path_saved_model=path_saved_model,
                batch_size=HYPERPARAMS['batch_size'],
                use_gpu=True,
                epochs=args.epochs,
            )
        except Exception as e:
            print(f'[task1] use_gpu=True failed ({e!r}); retrying with use_gpu=False')
            dls = DLStudio(
                dataroot=str(data_root_abs) + os.sep,
                path_saved_model=path_saved_model,
                batch_size=HYPERPARAMS['batch_size'],
                use_gpu=False,
                epochs=args.epochs,
            )

        xformer = TransformerFG(
            dl_studio=dls,
            dataroot=str(data_root_abs) + os.sep,
            data_archive=args.data_archive,
            max_seq_length=10,
            embedding_size=HYPERPARAMS['embedding_size'],
            save_checkpoints=True,
            num_warmup_steps=HYPERPARAMS['num_warmup_steps'],
            optimizer_params={'beta1': 0.9, 'beta2': 0.98, 'epsilon': 1e-6},
        )

        master_encoder = TransformerFG.MasterEncoder(
            dls, xformer,
            num_basic_encoders=HYPERPARAMS['num_basic_encoders'],
            num_atten_heads=HYPERPARAMS['num_atten_heads'])
        master_decoder = TransformerFG.MasterDecoderWithMasking(
            dls, xformer,
            num_basic_decoders=HYPERPARAMS['num_basic_decoders'],
            num_atten_heads=HYPERPARAMS['num_atten_heads'],
            masking=HYPERPARAMS['masking'])

        xformer.run_code_for_training_TransformerFG(
            dls, master_encoder, master_decoder,
            display_train_loss=True,
            checkpoints_dir='checkpoints_with_masking_FG')
        xformer.run_code_for_evaluating_TransformerFG(
            master_encoder, master_decoder, 'myoutput.txt')

        # --- post-processing ---
        loss_png = Path(f'training_loss_FG_{args.epochs}.png')
        if loss_png.exists():
            loss_png.replace('loss_curve.png')

        tx_file = Path(f'translations_with_FG_{args.epochs}.txt')
        triples = _parse_translations_file(tx_file) if tx_file.exists() else []
        n_correct = sum(1 for src, tgt, pred in triples if _label(pred, tgt) == 'CORRECT')
        n_total = len(triples)
        accuracy_fraction = f'{n_correct}/{n_total}' if n_total else '0/0'
        lines = [f'# Task 1 — 20 sampled translations (accuracy {accuracy_fraction})\n']
        for i, (src, tgt, pred) in enumerate(triples, start=1):
            lines.append(
                f'[{i:02d}] [{_label(pred, tgt)}]\n'
                f'    EN  : {src}\n'
                f'    GOLD: {tgt}\n'
                f'    PRED: {pred}\n')
        Path('translations.txt').write_text('\n'.join(lines))

        losses = _parse_losses_from_stdout(Path('stdout.log'))
        Path('train_loss_per_iter.json').write_text(json.dumps({'losses': losses}, indent=2))

        Path('summary.json').write_text(json.dumps({
            'accuracy_fraction': accuracy_fraction,
            'n_correct': n_correct,
            'n_total': n_total,
            'epochs': args.epochs,
            'hyperparameters': HYPERPARAMS,
        }, indent=2))

        _write_notes(Path('.'), accuracy_fraction, args.epochs)
    finally:
        os.chdir(cwd_before)
    print('[task1] done.')


if __name__ == '__main__':
    main()
