#!/usr/bin/env python3
"""Texture-anchored six-CDM fusion. CPU only; numpy/torch, no sklearn required.

fit uses validation/development predictions ONLY, with stratified internal CV.
This CV is not base-model OOF: checkpoints may already have used validation.
evaluate loads a frozen JSON model and never selects parameters on test labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROUTES = ['vis0', 'vis1', 'vis2', 'vis3', 'vis4', 'texture']
EPS = 1e-6


def load_routes(directory, split, mc=20):
    if split not in ('valid', 'test'):
        raise ValueError('Only held-out valid/test CDM predictions are supported')
    packs, provenance = [], []
    for route in ROUTES:
        path = Path(directory) / f'{split}_{route}_mc{mc}.npz'
        with np.load(path, allow_pickle=False) as d:
            keys = d['keys'].astype(str)
            y = d['y'].astype(np.int64)
            votes = np.asarray(d['pred_mc'])
            p = np.asarray(d['p_off'], dtype=np.float64)
        if keys.ndim != 1 or y.shape != keys.shape or len(set(keys)) != len(keys):
            raise ValueError(f'{path}: invalid or duplicate IDs')
        if not len(y) or not np.isin(y, [0, 1]).all():
            raise ValueError(f'{path}: expected binary nonempty labels')
        expected = ('validation', 'valid', 'val') if split == 'valid' else ('testing', 'test')
        if any(len(k.replace('\\', '/').split('/')) < 3 or
               k.replace('\\', '/').split('/')[-3] not in expected for k in keys):
            raise ValueError(f'{path}: ID split disagrees with requested split')
        if votes.shape != (len(y), mc) or not np.isin(votes, [0, 1]).all():
            raise ValueError(f'{path}: invalid MC labels/shape')
        if p.shape != (len(y), 2):
            raise ValueError(f'{path}: invalid probability shape {p.shape}, expected ({len(y)}, 2)')
        if not np.isfinite(p).all():
            n_bad = int((~np.isfinite(p).all(axis=1)).sum())
            raise ValueError(
                f'{path}: {n_bad}/{len(y)} rows have non-finite p_off. Possible causes include '
                'legacy float32 distance-softmax overflow and non-finite diffusion samples. '
                'Audit the stored y0_mc and inspect the sampling trace before evaluating metrics: '
                'python mapping/inspect_layer/audit_p_off_nan.py --dir <eval dir> '
                f'--split {split} --mc {mc}'
            )
        if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-4):
            raise ValueError(f'{path}: expected normalized probabilities')
        if packs and (not np.array_equal(keys, packs[0][0]) or not np.array_equal(y, packs[0][1])):
            raise ValueError(f'{path}: sample order or label mismatch')
        packs.append((keys, y, votes.mean(1), p[:, 1]))
        provenance.append({'route': route, 'path': str(path.resolve()),
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return {'keys': packs[0][0], 'y': packs[0][1],
            'q': np.stack([d[2] for d in packs], 1),
            'p': np.stack([d[3] for d in packs], 1), 'mc': mc, 'sources': provenance}


def features(p, q):
    """26 prediction-only cues; MC entropy is label disagreement, not y0 variance."""
    pc = np.clip(p, EPS, 1-EPS)
    entropy = -(pc*np.log(pc) + (1-pc)*np.log(1-pc)) / np.log(2)
    return np.concatenate([2*p-1, entropy, 2*q-1, p-q,
                           np.std(p[:, :5], axis=1, keepdims=True),
                           ((q[:, :5] > .5) != (q[:, 5:] > .5)).mean(1, keepdims=True)], 1).astype(np.float32)


def upward_conflict_score(p, visual_mass=.5):
    """Fixed, label-free hypothesis: permit Normal->TB visual correction only.

    Retains the Texture probability unless Texture<=0.5 and visual mean>0.5.
    Hence it cannot reduce sensitivity relative to Texture *soft* decisions at
    the same threshold, but can increase false positives. No test guarantee.
    This hypothesis was developed after inspecting validation results.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 6 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite (N,6) probabilities in [0,1]')
    if not 0 <= visual_mass <= 1:
        raise ValueError('visual_mass must be in [0,1]')
    visual = p[:, :5].mean(1)
    alpha = float(visual_mass)*((p[:, 5] <= .5) & (visual > .5))
    return p[:, 5]+alpha*(visual-p[:, 5]), alpha


class ResidualGate(nn.Module):
    """32 parameters: five visual weights and a 26-input scalar linear gate."""
    def __init__(self):
        super().__init__()
        self.visual_logits = nn.Parameter(torch.zeros(5))
        self.gate = nn.Linear(26, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.)

    def forward(self, p, f):
        weights = self.visual_logits.softmax(0)
        visual = (p[:, :5]*weights).sum(1)
        alpha = self.gate(f).sigmoid().squeeze(1)
        fused = p[:, 5] + alpha*(visual-p[:, 5])
        return fused, alpha, weights


def train_gate(p, q, y, protection=1., epochs=300, seed=4444):
    torch.manual_seed(seed)
    model = ResidualGate()
    pt = torch.tensor(p, dtype=torch.float32)
    ft = torch.tensor(features(p, q))
    yt = torch.tensor(y, dtype=torch.float32)
    protected = torch.tensor(((q[:, 5] > .5).astype(int) == y), dtype=torch.float32)
    base_loss = F.binary_cross_entropy(pt[:, 5].clamp(EPS, 1-EPS), yt, reduction='none')
    opt = torch.optim.Adam(model.parameters(), lr=.02)
    for _ in range(epochs):
        opt.zero_grad()
        fused, alpha, _ = model(pt, ft)
        ce = F.binary_cross_entropy(fused.clamp(EPS, 1-EPS), yt, reduction='none')
        # Supervised training penalty; it provides no guarantee on unseen cases.
        damage = ((ce-base_loss-.02).relu()*protected).sum()/protected.sum().clamp_min(1)
        regularizer = sum((v*v).sum() for name, v in model.named_parameters() if 'bias' not in name)
        loss = ce.mean() + protection*damage + .002*alpha.mean() + .001*regularizer
        loss.backward()
        opt.step()
    return model.eval()


def gate_output(model, p, q):
    with torch.no_grad():
        score, alpha, weights = model(torch.tensor(p, dtype=torch.float32), torch.tensor(features(p, q)))
    return score.numpy(), alpha.numpy(), weights.numpy()


def binary_metrics(y, score, pred=None):
    score = np.asarray(score, dtype=float)
    pred = (score > .5).astype(int) if pred is None else np.asarray(pred)
    y = np.asarray(y)
    tp = int(((y == 1) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    sens = tp/max(tp+fn, 1); spec = tn/max(tn+fp, 1)
    p = np.clip(score, EPS, 1-EPS)
    ece_p = np.clip(score, 1e-4, 1-1e-4)  # same input clamp as ira_calibration.official_ece
    confidence = np.maximum(ece_p, 1-ece_p); score_pred = (p > .5).astype(int)
    ece = 0.
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean()*abs((score_pred[mask] == y[mask]).mean()-confidence[mask].mean())
    # Tie-aware AUROC and threshold-grouped AP, without sklearn.
    order = np.argsort(-score, kind='stable')
    ys = y[order]; ss = score[order]
    ends = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss)-1]
    tp_curve = np.cumsum(ys)[ends]; fp_curve = ends+1-tp_curve
    auc = ap = None
    if (y == 1).any() and (y == 0).any():
        tpr = np.r_[0, tp_curve/(y == 1).sum()]; fpr = np.r_[0, fp_curve/(y == 0).sum()]
        auc = float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2))
        recall = tp_curve/(y == 1).sum()
        ap = float(np.sum(np.diff(np.r_[0, recall])*tp_curve/(ends+1)))
    return {'acc': float((pred == y).mean()), 'sens': sens, 'spec': spec,
            'bacc': (sens+spec)/2, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'auc': auc, 'ap': ap, 'ece': float(ece),
            'nll': float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean()),
            'brier': float(((score-y)**2).mean())}


def baselines(data):
    p, q, y = data['p'], data['q'], data['y']
    out = {}
    for i, name in enumerate(ROUTES):
        out[name+'_hard'] = binary_metrics(y, p[:, i], (q[:, i] > .5).astype(int))
        out[name+'_soft'] = binary_metrics(y, p[:, i])
    mc = data.get('mc', 20)
    counts = np.rint(q*mc).astype(np.int64)
    out['visual5_hard'] = binary_metrics(y, p[:, :5].mean(1), (counts[:, :5].sum(1) > 5*mc/2).astype(int))
    out['six_hard'] = binary_metrics(y, p.mean(1), (counts.sum(1) > 6*mc/2).astype(int))
    return out


def folds_for(y, n_folds, seed):
    rng = np.random.RandomState(seed)
    folds = np.empty(len(y), dtype=int)
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        if len(idx) < n_folds:
            raise ValueError('Each class must contain at least n_folds development examples')
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def state_json(model):
    return {k: v.detach().tolist() for k, v in model.state_dict().items()}


def model_from_json(state):
    model = ResidualGate()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in state.items()})
    return model.eval()


def fit(data, out_dir, epochs=300, n_folds=5, seed=4444, metric='acc'):
    if (Path(out_dir)/'fusion_model.json').exists():
        raise ValueError('Fusion model already exists; use a new out-dir to preserve the frozen run')
    if epochs < 1 or n_folds < 2 or metric not in ('acc', 'bacc'):
        raise ValueError('Require epochs >= 1, folds >= 2 and metric acc/bacc')
    if any(k.replace('\\', '/').split('/')[-3] not in ('validation', 'valid', 'val') for k in data['keys']):
        raise ValueError('Fusion fitting accepts development/validation IDs only')
    p, q, y = data['p'], data['q'], data['y']
    fold = folds_for(y, n_folds, seed)
    candidates = []
    for lam in (1/6, .5, .75, .9, .95):
        s = p[:, 5]+(1-lam)*(p[:, :5].mean(1)-p[:, 5])
        candidates.append({'kind': 'fixed', 'texture_weight': lam, 'score': s})
    candidates.append({'kind': 'upward_conflict', 'visual_mass': .5,
                       'score': upward_conflict_score(p, .5)[0]})
    for protection in (0., 1.):
        s = np.empty(len(y))
        for k in range(n_folds):
            train = fold != k; valid = ~train
            model = train_gate(p[train], q[train], y[train], protection, epochs, seed+k)
            s[valid] = gate_output(model, p[valid], q[valid])[0]
        candidates.append({'kind': 'residual_gate', 'protection': protection, 'score': s})
    for c in candidates:
        c['metrics'] = binary_metrics(y, c['score'])
    # Candidate count, metric and fixed epoch budget are set before test access.
    candidates.sort(key=lambda c: (c['metrics'][metric], c['metrics']['bacc'], -c['metrics']['nll']), reverse=True)
    chosen = candidates[0]
    model = None
    if chosen['kind'] == 'residual_gate':
        model = train_gate(p, q, y, chosen['protection'], epochs, seed)
    baseline = baselines(data)
    solo_names = [r+s for r in ROUTES for s in ('_hard', '_soft')]
    strongest = max(solo_names, key=lambda n: baseline[n][metric])
    texture = (q[:, 5] > .5).astype(int)
    pred = (chosen['score'] > .5).astype(int)
    payload = {'format': 'six_route_residual_v2', 'routes': ROUTES,
               'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'mc_trials': data.get('mc', 20),
               'chosen': {k: v for k, v in chosen.items() if k not in ('score', 'metrics')},
               'state': state_json(model) if model is not None else None,
               'selection_metric': metric, 'seed': seed, 'epochs': epochs, 'folds': n_folds,
               'development_cv_metrics': chosen['metrics'], 'baselines': baseline,
               'strongest_single_on_development': strongest,
               'development_exceeds_all_singles': chosen['metrics'][metric] > baseline[strongest][metric],
               'candidate_results': [{k: v for k, v in c.items() if k != 'score'} for c in candidates],
               'development_corrections_vs_texture_hard': int(((pred == y) & (texture != y)).sum()),
               'development_new_errors_vs_texture_hard': int(((pred != y) & (texture == y)).sum()),
               'development_ids': ['/'.join(k.replace('\\', '/').split('/')[-2:]) for k in data['keys']],
               'development_sources': data['sources'],
               'development_prediction_type': 'fusion_internal_cv' if chosen['kind'] == 'residual_gate' else 'fixed_rule_evaluation',
               'limitations': ['Internal fusion CV on existing validation; not base-model OOF or external validation.',
                               'Upward-conflict hypothesis was developed after inspecting validation results; its development score is exploratory.',
                               'Base checkpoints may already have used validation for selection.',
                               'Filename-overlap checks do not detect renamed duplicate images.',
                               'No unseen-data superiority guarantee; report unsuccessful candidates too.'],
               'score_source': 'Final fused mean IRA probabilities; gate cues also use MC hard-vote fractions.'}
    dest = Path(out_dir); dest.mkdir(parents=True, exist_ok=True)
    (dest/'fusion_model.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    np.savez_compressed(dest/'development_cv.npz', keys=data['keys'], y=y, score=chosen['score'], fold=fold)
    return payload


def freeze_upward_hypothesis(data, out_dir):
    """Evaluate/freeze only the fixed 1:1 upward hypothesis on validation."""
    if (Path(out_dir)/'fusion_model.json').exists():
        raise ValueError('Model exists; choose a new out-dir')
    if any(k.replace('\\', '/').split('/')[-3] not in ('validation', 'valid', 'val') for k in data['keys']):
        raise ValueError('Hypothesis development accepts validation IDs only')
    score, alpha = upward_conflict_score(data['p'], .5)
    y = data['y']; pred = (score > .5).astype(int)
    tex = (data['q'][:, 5] > .5).astype(int)
    baseline = baselines(data)
    metrics = binary_metrics(y, score)
    singles = [r+s for r in ROUTES for s in ('_hard', '_soft')]
    strongest = max(singles, key=lambda name: baseline[name]['acc'])
    payload = {
        'format': 'six_route_residual_v2', 'routes': ROUTES,
        'chosen': {'kind': 'upward_conflict', 'visual_mass': .5}, 'state': None,
        'mc_trials': data['mc'], 'selection_metric': 'acc',
        'development_metrics': metrics, 'baselines': baseline,
        'development_exceeds_all_singles': metrics['acc'] > baseline[strongest]['acc'],
        'development_corrections_vs_texture_hard': int(((pred == y) & (tex != y)).sum()),
        'development_new_errors_vs_texture_hard': int(((pred != y) & (tex == y)).sum()),
        'development_ids': ['/'.join(k.replace('\\', '/').split('/')[-2:]) for k in data['keys']],
        'development_sources': data['sources'], 'development_prediction_type': 'fixed_rule_evaluation',
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations': ['Rule developed after validation inspection; development score is exploratory, not independent CV.',
                        'Sensitivity preservation applies to Texture soft decisions at 0.5, not automatically MC hard votes.',
                        'Normal false positives and calibration can worsen on new data.'],
        'score_source': 'Texture mean IRA probability; 1:1 mean with visual probability only for upward conflicts.'}
    dest = Path(out_dir); dest.mkdir(parents=True, exist_ok=True)
    (dest/'fusion_model.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    with (dest/'development_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['key', 'y', 'p_fused', 'pred_fused', 'pred_texture_hard', 'visual_gate'])
        writer.writerows(zip(data['keys'], y, score, pred, tex, alpha))
    return payload


def evaluate(data, model_payload, out_dir):
    if (Path(out_dir)/'evaluation.json').exists():
        raise ValueError('Evaluation already exists; use a new out-dir to preserve the result')
    if model_payload.get('format') not in ('six_route_residual_v1', 'six_route_residual_v2') or model_payload['routes'] != ROUTES:
        raise ValueError('Unsupported frozen fusion model')
    if data.get('mc', 20) != model_payload['mc_trials']:
        raise ValueError('Evaluation MC budget differs from development')
    ids = {'/'.join(k.replace('\\', '/').split('/')[-2:]) for k in data['keys']}
    if ids & set(model_payload['development_ids']):
        raise ValueError('Evaluation IDs overlap fusion development IDs')
    p, q, y = data['p'], data['q'], data['y']
    c = model_payload['chosen']
    if c['kind'] == 'fixed':
        alpha = np.full(len(y), 1-c['texture_weight'])
        weights = np.full(5, .2)
        score = p[:, 5]+alpha*(p[:, :5].mean(1)-p[:, 5])
    elif c['kind'] == 'upward_conflict':
        score, alpha = upward_conflict_score(p, c['visual_mass'])
        weights = np.full(5, .2)
    elif c['kind'] == 'residual_gate':
        score, alpha, weights = gate_output(model_from_json(model_payload['state']), p, q)
    else:
        raise ValueError('Unknown frozen fusion kind')
    pred = (score > .5).astype(int); tex = (q[:, 5] > .5).astype(int)
    baseline = baselines(data); metrics = binary_metrics(y, score)
    singles = [r+s for r in ROUTES for s in ('_hard', '_soft')]
    metric = model_payload['selection_metric']
    strongest = max(singles, key=lambda n: baseline[n][metric])
    out = {'fusion': metrics, 'baselines': baseline, 'selection_metric': metric,
           'exceeds_all_singles': metrics[metric] > baseline[strongest][metric],
           'strongest_single': strongest, 'delta_vs_strongest': metrics[metric]-baseline[strongest][metric],
           'corrections_vs_texture_hard': int(((pred == y) & (tex != y)).sum()),
           'new_errors_vs_texture_hard': int(((pred != y) & (tex == y)).sum()),
           'visual_weights': weights.tolist(), 'visual_gate_mean': float(alpha.mean()),
           'score_source': model_payload['score_source'], 'sources': data['sources'],
           'ece_note': '10-bin L1 on argmax of the reported score; hard-vote baseline Acc can use a different decision.',
           'test_used_for_selection': False,
           'frozen_development_model_sha256': hashlib.sha256(
               json.dumps(model_payload, sort_keys=True).encode('utf-8')).hexdigest()}
    dest = Path(out_dir); dest.mkdir(parents=True, exist_ok=True)
    (dest/'evaluation.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    with (dest/'predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['key', 'y', 'p_fused', 'pred_fused', 'pred_texture_hard', 'visual_gate'])
        writer.writerows(zip(data['keys'], y, score, pred, tex, alpha))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('fit')
    train.add_argument('--dev-dir', type=Path, required=True)
    train.add_argument('--out-dir', type=Path, required=True)
    train.add_argument('--epochs', type=int, default=300)
    train.add_argument('--folds', type=int, default=5)
    train.add_argument('--seed', type=int, default=4444)
    train.add_argument('--select-metric', choices=['acc', 'bacc'], default='acc')
    train.add_argument('--mc-trials', type=int, default=20)
    directional = sub.add_parser('check-upward', help='Validate/freeze the fixed 1:1 upward-conflict hypothesis; no gate training')
    directional.add_argument('--dev-dir', type=Path, required=True)
    directional.add_argument('--out-dir', type=Path, required=True)
    directional.add_argument('--mc-trials', type=int, default=20)
    test = sub.add_parser('evaluate')
    test.add_argument('--in-dir', type=Path, required=True)
    test.add_argument('--model', type=Path, required=True)
    test.add_argument('--out-dir', type=Path, required=True)
    test.add_argument('--mc-trials', type=int, default=20)
    test.add_argument('--confirm-final-test', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'fit':
        result = fit(load_routes(args.dev_dir, 'valid', args.mc_trials), args.out_dir,
                     args.epochs, args.folds, args.seed, args.select_metric)
        print(json.dumps({k: result[k] for k in ('chosen', 'development_cv_metrics', 'development_exceeds_all_singles')}, indent=2))
    elif args.command == 'check-upward':
        result = freeze_upward_hypothesis(load_routes(args.dev_dir, 'valid', args.mc_trials), args.out_dir)
        print(json.dumps({k: result[k] for k in ('chosen', 'development_metrics', 'development_exceeds_all_singles',
              'development_corrections_vs_texture_hard', 'development_new_errors_vs_texture_hard')}, indent=2))
    else:
        if not args.confirm_final_test:
            raise SystemExit('evaluate requires --confirm-final-test')
        payload = json.loads(args.model.read_text(encoding='utf-8'))
        result = evaluate(load_routes(args.in_dir, 'test', args.mc_trials), payload, args.out_dir)
        print(json.dumps({k: result[k] for k in ('fusion', 'strongest_single', 'delta_vs_strongest', 'exceeds_all_singles')}, indent=2))


if __name__ == '__main__':
    main()
