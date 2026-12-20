"""One-command fNIRS processing of a BIDS-NIRS dataset, driven by a config file in the MNE-BIDS-Pipeline style.

MNE-BIDS-Pipeline (https://mne.tools/mne-bids-pipeline) only accepts ch_types meg/mag/grad/eeg, so it cannot process fNIRS.
This script runs the standard MNE fNIRS chain with the same config conventions (bids_root, deriv_root, subjects, sessions,
task, conditions, epochs_tmin/tmax, baseline, l_freq/h_freq, reject) and writes BIDS derivatives:

  per recording : mne_bids.read_raw_bids -> (raw intensity) optical density -> scalp-coupling index (bad if < sci_threshold)
                  -> TDDR motion correction (optional) -> modified Beer-Lambert law (ppf) -> optional short-channel regression
                  -> band-pass l_freq..h_freq -> events from events.tsv (annotations) -> epochs -> evoked per condition
  outputs       : <deriv_root>/sub-*/[ses-*/]nirs/*_proc-haemo_raw.fif, *_epo.fif, *_ave.fif, *_qc.json; group summary.json

usage: python fnirs_pipeline.py --config code/processing/config.py [--steps all|preprocess|epochs] [--n-jobs N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import runpy
import sys

DEFAULTS = dict(bids_root='.', deriv_root=None, subjects='all', sessions='all', task=None, runs='all',
                conditions=None, epochs_tmin=-5.0, epochs_tmax=15.0, baseline=(None, 0), l_freq=0.01, h_freq=0.5,
                sci_threshold=0.5, tddr=True, ppf=6.0, short_channel_regression=False, reject=None,
                hb_already=False, n_jobs=1)


def load_config(path):
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in runpy.run_path(path).items() if k in DEFAULTS})
    base = os.path.dirname(os.path.abspath(path))
    if not os.path.isabs(cfg['bids_root']):
        cfg['bids_root'] = os.path.normpath(os.path.join(base, cfg['bids_root']))
    cfg['deriv_root'] = cfg['deriv_root'] or os.path.join(cfg['bids_root'], 'derivatives', 'fnirs-pipeline')
    return cfg


def recordings(cfg):
    import mne_bids
    fns = sorted(glob.glob(os.path.join(cfg['bids_root'], 'sub-*', '**', '*_nirs.snirf'), recursive=True))
    out = []
    for fn in fns:
        bp = mne_bids.get_bids_path_from_fname(fn)
        if cfg['subjects'] != 'all' and bp.subject not in cfg['subjects']:
            continue
        if cfg['sessions'] != 'all' and bp.session not in cfg['sessions']:
            continue
        if cfg['task'] and bp.task not in ([cfg['task']] if isinstance(cfg['task'], str) else cfg['task']):
            continue
        if cfg['runs'] != 'all' and bp.run not in cfg['runs']:
            continue
        out.append(bp.update(root=cfg['bids_root']))
    return out


def process(bp, cfg, steps):
    import numpy as np
    import mne
    import mne_bids
    from mne.preprocessing.nirs import (beer_lambert_law, optical_density, scalp_coupling_index,
                                        temporal_derivative_distribution_repair)
    mne.set_log_level('ERROR')
    qc = {'file': os.path.relpath(str(bp.fpath), cfg['bids_root'])}
    raw = mne_bids.read_raw_bids(bp, verbose=False)
    raw.load_data()
    types = set(raw.get_channel_types())
    qc['input_types'] = sorted(types)
    if 'fnirs_cw_amplitude' in types:
        raw = optical_density(raw)
    if 'fnirs_od' in set(raw.get_channel_types()):
        if raw.info['sfreq'] > 3.7:   # SCI band-passes 0.7-1.5 Hz (transition to 1.8 Hz): needs Nyquist above it
            sci = scalp_coupling_index(raw)
            bads = [raw.ch_names[i] for i in np.where(sci < cfg['sci_threshold'])[0]]
            raw.info['bads'] = sorted(set(raw.info['bads']) | set(bads))
            qc['sci_median'] = float(np.median(sci))
            qc['n_bad_sci'] = len(bads)
        else:
            qc['sci'] = f"skipped: sampling rate {raw.info['sfreq']:g} Hz too low for the cardiac band"
        if cfg['tddr']:
            raw = temporal_derivative_distribution_repair(raw)
        try:
            raw = beer_lambert_law(raw, ppf=cfg['ppf'])
        except ValueError as ex:   # no optode positions -> no source-detector distances: stay in optical density
            qc['beer_lambert'] = f'skipped, data kept as optical density: {str(ex)[:120]}'
    elif not types & {'hbo', 'hbr'}:
        raise RuntimeError(f'no fNIRS channel types: {sorted(types)}')
    if cfg['short_channel_regression']:
        try:
            from mne_nirs.signal_enhancement import short_channel_regression
            raw = short_channel_regression(raw)
            qc['short_channel_regression'] = True
        except ImportError:
            qc['short_channel_regression'] = 'skipped (mne_nirs not installed)'
    h = cfg['h_freq'] if cfg['h_freq'] is None or cfg['h_freq'] < raw.info['sfreq'] / 2 * 0.8 else raw.info['sfreq'] / 2 * 0.8
    raw = raw.filter(cfg['l_freq'], h, picks='fnirs', verbose=False)
    out = bp.copy().update(root=cfg['deriv_root'], check=False)
    os.makedirs(os.path.dirname(str(out.fpath)), exist_ok=True)
    stem = str(out.fpath).replace('_nirs.snirf', '')
    raw.save(stem + ('_proc-haemo_raw.fif' if 'beer_lambert' not in qc else '_proc-od_raw.fif'), overwrite=True)
    if steps in ('all', 'epochs') and len(raw.annotations):
        ev, ev_id = mne.events_from_annotations(raw, verbose=False)
        if cfg['conditions']:
            ev_id = {k: v for k, v in ev_id.items() if k in cfg['conditions']}
        if ev_id:
            ep = mne.Epochs(raw, ev, event_id=ev_id, tmin=cfg['epochs_tmin'], tmax=cfg['epochs_tmax'], baseline=cfg['baseline'],
                            reject=cfg['reject'], preload=True, verbose=False, on_missing='ignore')
            ep.save(stem + '_epo.fif', overwrite=True)
            mne.write_evokeds(stem + '_ave.fif', [ep[c].average() for c in ep.event_id if len(ep[c])], overwrite=True)
            qc['epochs'] = {c: len(ep[c]) for c in ep.event_id}
    with open(stem + '_qc.json', 'w') as fh:
        json.dump(qc, fh, indent=1)
    return qc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', default='all', choices=['all', 'preprocess', 'epochs'])
    ap.add_argument('--n-jobs', type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    bps = recordings(cfg)
    res = []
    for bp in bps:
        try:
            res.append(process(bp, cfg, a.steps))
        except Exception as ex:  # noqa: BLE001
            res.append({'file': os.path.relpath(str(bp.fpath), cfg['bids_root']), 'error': f'{type(ex).__name__}: {str(ex)[:200]}'})
    os.makedirs(cfg['deriv_root'], exist_ok=True)
    with open(os.path.join(cfg['deriv_root'], 'summary.json'), 'w') as fh:
        json.dump({'config': {k: v for k, v in cfg.items() if k != 'reject'}, 'recordings': res}, fh, indent=1, default=str)
    ok = sum(1 for r in res if 'error' not in r)
    print(f'FNIRS_PIPELINE_DONE recordings={len(res)} ok={ok} deriv={cfg["deriv_root"]}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
