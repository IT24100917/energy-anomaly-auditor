"""How well does the engine recover KNOWN injected faults? Runs several random seeds and noise levels.

    python scripts/evaluate_synthetic.py

This measures the engine against synthetic buildings with clean fault signatures. It says nothing about real buildings;
it exists to catch regressions and to show how results degrade as the data gets noisier.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')

import pandas as pd  # noqa: E402

from energy_auditor import demo  # noqa: E402
from energy_auditor.audit import run_audit  # noqa: E402
from energy_auditor.cli import load_model  # noqa: E402
from energy_auditor.config import AuditConfig  # noqa: E402


def run(seeds=(0, 1, 2, 3, 4), noises=(1.0, 2.0, 3.0), detector='hybrid', model=None):
    rows = []
    for noise in noises:
        for seed in seeds:
            df, truth = demo.demo_portfolio(days=300, seed=100 + seed, noise_scale=noise)
            res = run_audit(df.to_csv(index=False).encode(), 'p.csv', AuditConfig(detector=detector), model)
            m = demo.score_against_truth(res, truth)
            regime = sum(len(b.nrm.level_shifts) for b in res.buildings if b.name == 'Warehouse')
            rows.append({'noise': noise, 'seed': seed, 'recall': m['recall'], 'cause_accuracy': m['cause_accuracy'],
                         'false_findings': m['false_findings'], 'fragments': m['fragments'], 'warehouse_regime_found': regime >= 1,
                         'missed': m['missed'], 'wrong': m['wrong_cause']})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    model = load_model()
    for det in ('hybrid', 'statistical', 'model'):
        r = run(detector=det, model=None if det == 'statistical' else model)
        print(f'\n=== detector = {det} ({len(r) // r.noise.nunique()} seeds x {r.noise.nunique()} noise levels; 13 injected faults + 2 clean buildings per run) ===')
        g = r.groupby('noise').agg(recall=('recall', 'mean'), cause_accuracy=('cause_accuracy', 'mean'),
                                   false_findings_per_run=('false_findings', 'mean'), fragments_per_run=('fragments', 'mean'), regime_found=('warehouse_regime_found', 'mean'))
        print(g.round(2).to_string())
        if det == 'hybrid':
            for _, x in r[r.noise == 3.0].iterrows():
                if x.missed or x.wrong:
                    print(f"   noise 3.0 seed {x.seed}: missed={x.missed} wrong_cause={x.wrong}")
