"""Soil + water table from one run with a partly known well: table and figure for a set of runs.

Prints, per run: the well setup, the water-table error against the truth inside the well's range, outside it and over
the whole window, and the soil estimate as a ratio to the record's soil. Figure: water table (truth and each run) and,
for runs with sparse readings, the readings as points. Lines only (points for readings).

Usage (via sbatch): hpc/run_script_cpu.slurm scripts/plot_wellfit.py --runs runs/wf_cont_1m,runs/wf_sparse3d_1m \
        --labels "continuous well, days 35-56,sparse well every 3 d" --out output/compare/wellfit
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#8a4fd1', '#c2185b', '#5d6d7e', '#a0522d', '#eda100']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--labels', default=None, help='comma-separated, one per run (default: run names)')
    ap.add_argument('--out', required=True, help='path without extension')
    args = ap.parse_args()
    runs = args.runs.split(',')
    labels = args.labels.split(',') if args.labels else [os.path.basename(r) for r in runs]
    rep = {}
    fig, ax = plt.subplots(figsize=(11, 5))
    truth_done = False
    for i, (r, lab) in enumerate(zip(runs, labels)):
        with open(os.path.join(r, 'summary.json')) as f:
            s = json.load(f)
        p = np.load(os.path.join(r, 'predictions.npz'))
        ta = p['t_days'] + float(p['t_offset'])
        if not truth_done:
            ax.plot(ta, p['zb_true'], color='k', lw=2.2, label='truth')
            truth_done = True
        col = COLORS[i % len(COLORS)]
        ax.plot(ta, p['zb_est'], color=col, lw=1.5, label=lab)
        if p['well_t'].size and s.get('well', {}).get('every_hours'):
            ax.plot(p['well_t'] + float(p['t_offset']), p['well_zb'], ls='none', marker='o', ms=4, color=col,
                    label=f'{lab}: readings')
        row = {'label': lab, 'whole_rmse_cm': 100 * s['zb_vs_truth']['rmse_m'],
               'whole_bias_cm': 100 * s['zb_vs_truth']['bias_m']}
        if 'zb_vs_truth_well_range' in s:
            row['well_range_rmse_cm'] = 100 * s['zb_vs_truth_well_range']['rmse_m']
        if 'zb_vs_truth_outside_well_range' in s:
            row['outside_rmse_cm'] = 100 * s['zb_vs_truth_outside_well_range']['rmse_m']
            row['outside_bias_cm'] = 100 * s['zb_vs_truth_outside_well_range']['bias_m']
        if 'soil_fit' in s:
            row['soil_ratio'] = {k: round(v, 3) for k, v in s['soil_fit']['ratio_to_record'].items()}
        row['well'] = s.get('well')
        rep[r] = row
        txt = ' | '.join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()
                         if k not in ('label', 'well'))
        print(f"[wellfit] {r} ({lab}; well {row['well']}): {txt}", flush=True)
    ax.invert_yaxis()
    ax.set_xlabel('time (days from the start of the record)')
    ax.set_ylabel('water-table depth (m)')
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(True, color='#e1e0d9', lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out + '.png', dpi=130)
    plt.close(fig)
    with open(args.out + '.json', 'w') as f:
        json.dump(rep, f, indent=1)
    print(f"[wellfit] wrote {args.out}.png / .json", flush=True)


if __name__ == '__main__':
    main()
