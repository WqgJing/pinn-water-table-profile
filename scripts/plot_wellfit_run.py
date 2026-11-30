"""One soil + water-table run (soil_fit with a well): its inputs and its result, three panels.
(a) water table: the well readings given to the run, the start path, the estimate and the truth;
(b) soil moisture at every sensor: the readings given to the run (thin) and the fit (thick);
(c) retention curve theta(suction): the start soil, the learned soil and the record's soil.
Lines only (sparse well readings as points).

Usage (via sbatch): hpc/run_script_cpu.slurm scripts/plot_wellfit_run.py --run runs/wf_cont_1m \
        --out output/compare/wf_cont_1m_inputs_result.png
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from wpinn.spline import CubicBSpline1D, ZbSplineNumpy   # noqa: E402

COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#8a4fd1', '#c2185b']


def vg_theta(H, p):
    m = 1.0 - 1.0 / p['n']
    return p['theta_r'] + (p['theta_s'] - p['theta_r']) * (1.0 + (p['alpha'] * H) ** p['n']) ** (-m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    with open(os.path.join(args.run, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(args.run, 'summary.json')) as f:
        s = json.load(f)
    p = np.load(os.path.join(args.run, 'predictions.npz'))
    t0 = float(p['t_offset'])
    ta = p['t_days'] + t0
    w, zs = cfg['window'], cfg['zb_spline']
    sp = CubicBSpline1D(0.0, float(w['end_day']) - float(w['start_day']), float(zs['knot_days']))
    z_start = ZbSplineNumpy(sp, p['coef_start'], float(zs['zb_min'])).zb(p['t_days'])

    fig, ax = plt.subplots(3, 1, figsize=(11, 12), gridspec_kw={'height_ratios': [1.0, 1.3, 1.1]})
    a = ax[0]
    a.plot(ta, p['zb_true'], color='k', lw=2.2, label='truth')
    if p['well_t'].size:
        if (s.get('well') or {}).get('every_hours'):
            a.plot(p['well_t'] + t0, p['well_zb'], ls='none', marker='o', ms=5, color='#8a4fd1',
                   label='well readings given to the run')
        else:
            a.plot(p['well_t'] + t0, p['well_zb'], color='#8a4fd1', lw=0.8, label='well readings given to the run')
    a.plot(ta, z_start, color='#898781', lw=1.2, ls='--', label='start')
    a.plot(ta, p['zb_est'], color='#eb6834', lw=1.8, label='PINN estimate')
    a.invert_yaxis()
    a.set_xlabel('time (days from the start of the record)')
    a.set_ylabel('water-table depth (m)')

    a = ax[1]
    for j, d in enumerate(p['depths_m']):
        col = COLORS[j % len(COLORS)]
        a.plot(ta, p['theta_obs'][:, j], color=col, lw=0.5, alpha=0.6)
        a.plot(ta, p['theta_est'][:, j], color=col, lw=1.8, label=f'{100 * d:.0f} cm')
    a.set_xlabel('time (days from the start of the record)')
    a.set_ylabel('soil moisture (m$^3$/m$^3$)')

    a = ax[2]
    H = np.logspace(-2, 1, 400)
    names = ['theta_s', 'theta_r', 'alpha', 'n', 'Ks']
    record = dict(zip(names, (float(v) for v in np.load(cfg['data']['npz'])['soil'])))
    if 'soil_fit' in s:
        sf = s['soil_fit']
        curves = (('start', sf['start'], '#898781', '--', 'start soil'),
                  ('estimate', sf['estimate'], '#eb6834', '-', 'learned soil'), ('record', record, 'k', '-', 'true soil'))
    else:                                                       # soil held fixed: the soil the run used
        used = dict(record)
        for k, f in (cfg.get('soil_factor') or {}).items():
            used[k] *= float(f)
        curves = (('used', used, '#eb6834', '-' if not cfg.get('soil_factor') else '--', 'soil used (fixed)'),
                  ('record', record, 'k', '-', 'true soil'))
    for key, p_, col, ls, lab in curves:
        a.plot(vg_theta(H, p_), H, color=col, lw=2.0 if key == 'record' else 1.6, ls=ls, label=lab)
    a.set_yscale('log')
    a.set_xlabel('soil moisture (m$^3$/m$^3$)')
    a.set_ylabel('suction (m)')
    for a in ax:
        a.legend(frameon=False, fontsize=9, ncol=2)
        a.grid(True, color='#e1e0d9', lw=0.6)
        a.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=120)
    plt.close(fig)
    print(f"[wellfit-run] wrote {args.out}", flush=True)


if __name__ == '__main__':
    main()
