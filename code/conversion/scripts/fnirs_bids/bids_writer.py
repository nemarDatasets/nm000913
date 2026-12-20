"""BIDS-NIRS (BIDS 1.10) sidecars and dataset-level files."""
from __future__ import annotations

import csv
import json
import math
import os
import re

import numpy as np

from .model import UNITS_BY_BIDS_TYPE, Recording

BIDS_VERSION = '1.10.0'


def slug(s: str, default: str = 'unknown', maxlen: int = 40) -> str:
    v = re.sub(r'[^A-Za-z0-9]+', '', s or '')
    return (v[:maxlen] or default)


def _nan_free(o):
    if isinstance(o, float) and not math.isfinite(o):
        return 'n/a'
    if isinstance(o, dict):
        return {k: _nan_free(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_nan_free(v) for v in o]
    return o


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(_nan_free(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def write_tsv(path, header, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(header)
        for r in rows:
            w.writerow(['n/a' if (v is None or (isinstance(v, float) and not math.isfinite(v))) else v for v in r])


def _fmt(x):
    return float(f'{x:.6g}')


def nirs_sidecar(rec: Recording, task: str, extra: dict | None = None) -> dict:
    types = [c.bids_type() for c in rec.channels]
    used_s = sorted({c.source for c in rec.channels})
    used_d = sorted({c.detector for c in rec.channels})
    fs = rec.sampling_frequency()
    side = {
        'TaskName': task,
        'SamplingFrequency': _fmt(fs),
        'NIRSChannelCount': sum(t != 'MISC' for t in types),
        'NIRSSourceOptodeCount': max(rec.n_sources, len(used_s)),
        'NIRSDetectorOptodeCount': max(rec.n_detectors, len(used_d)),
        'RecordingDuration': _fmt(float(rec.time[-1] - rec.time[0]) + (1.0 / fs if fs == fs and fs > 0 else 0.0)),
        'RecordingType': 'continuous',
    }
    if any(t == 'MISC' for t in types):
        side['MiscChannelCount'] = sum(t == 'MISC' for t in types)
    if rec.meta.get('ManufacturerName'):
        side['Manufacturer'] = rec.meta['ManufacturerName']
    if rec.meta.get('Model'):
        side['ManufacturersModelName'] = rec.meta['Model']
    if not rec.is_regular():
        side['SamplingFrequencyNote'] = ('SamplingFrequency is 1 / median sample interval: the time vector is not '
                                         'exactly regular; the exact sample times are in the SNIRF time array')
    if extra:
        side.update({k: v for k, v in extra.items() if v not in (None, '', 'unknown')})
    return side


def channels_rows(rec: Recording):
    rows = []
    names = rec.channel_names()
    for i, c in enumerate(rec.channels):
        bt = c.bids_type()
        wl = rec.wavelengths[c.wavelength - 1] if c.wavelength and not c.data_type_label.lower().startswith('hb') else None
        unit = c.data_unit or UNITS_BY_BIDS_TYPE.get(bt, 'n/a')
        allnan = bool(rec.data.shape[0]) and bool(np.all(np.isnan(rec.data[:, i])))
        rows.append([names[i], bt, f'S{c.source}', f'D{c.detector}',
                     _fmt(wl) if wl else 'n/a', unit, 'bad' if allnan else 'good'])
    return ['name', 'type', 'source', 'detector', 'wavelength_nominal', 'units', 'status'], rows


def merge_source_channels(head, rows, src):
    """Take type/units/status/status_description from a source BIDS channels.tsv (head, rows) when its channel names
    are exactly ours; the source's own statement beats our dataType-derived defaults. Returns (head, rows, n_merged)."""
    sh, sr = src
    if 'name' not in sh:
        return head, rows, 0
    sr = [r for r in sr if len(r) == len(sh)]
    si = {r[sh.index('name')]: r for r in sr}
    if set(si) != {r[0] for r in rows}:
        # names spelled differently (S1-D1_760, or S1-D1 for both wavelengths, vs our 'S1_D1 760'): match on
        # (source, detector, wavelength) when that key is unique on both sides and covers the same channels
        def _num(v):
            m = re.search(r'(\d+(?:\.\d+)?)', str(v))
            return float(m.group(1)) if m else None

        def skey(r):
            nm = r[sh.index('name')]
            m = re.match(r'(?i)\s*S(\d+)\s*[-_ ]\s*D(\d+)(?:[-_ ]+(\d+(?:\.\d+)?))?', nm)
            s_ = _num(r[sh.index('source')]) if 'source' in sh else (float(m.group(1)) if m else None)
            d_ = _num(r[sh.index('detector')]) if 'detector' in sh else (float(m.group(2)) if m else None)
            w_ = _num(r[sh.index('wavelength_nominal')]) if 'wavelength_nominal' in sh else None
            if w_ is None and m and m.group(3):
                w_ = float(m.group(3))
            return (s_, d_, w_)
        ours = {(_num(r[2]), _num(r[3]), _num(r[4])): r[0] for r in rows}
        theirs = {}
        for r in sr:
            k_ = skey(r)
            if None in k_[:2]:
                continue          # rows without source/detector (aux/other channels of the source) are not optical
            theirs.setdefault(k_, []).append(r)
        # the source may list more channels than its SNIRF file holds (zenodo_22911601: 32 rows, 26 SNIRF channels):
        # every SNIRF channel must have exactly one source row; extra source rows are ignored
        if len(ours) != len(rows) or any(len(theirs.get(k, [])) != 1 for k in ours):
            return head, rows, 0
        si = {ours[k]: theirs[k][0] for k in ours}
    extra = [c for c in ('status_description', 'short_channel', 'component') if c in sh and c not in head]
    head = head + extra
    out = []
    for r in rows:
        s_ = si[r[0]]
        r = list(r)
        for col in ('type', 'units', 'status'):
            if col in sh and s_[sh.index(col)].strip():
                r[head.index(col)] = s_[sh.index(col)].strip()
        for col in extra:
            r.append(s_[sh.index(col)].strip() or 'n/a')
        out.append(r)
    return head, out, len(out)


def optodes_rows(rec: Recording):
    """name, type, x, y, z[, template_x, template_y, template_z]. Coordinates only when the source file stores non-zero
    positions; otherwise n/a. BIDS requires template_* columns whenever x/y/z are n/a; they are n/a too (no template
    position is stated by the source, and none is invented)."""
    rows = []
    for kind, n, pos, lab in (('source', rec.n_sources, rec.source_pos, rec.source_labels),
                              ('detector', rec.n_detectors, rec.detector_pos, rec.detector_labels)):
        pre = 'S' if kind == 'source' else 'D'
        for i in range(n):
            if pos is not None and rec.pos_dim and i < pos.shape[0]:
                p = list(pos[i]) + ([None] if pos.shape[1] == 2 else [])
                xyz = [_fmt(v) if v is not None and math.isfinite(v) else 'n/a' for v in p[:3]]
            else:
                xyz = ['n/a', 'n/a', 'n/a']
            rows.append([f'{pre}{i + 1}', kind, *xyz])
    head = ['name', 'type', 'x', 'y', 'z']
    if any('n/a' in r[2:5] for r in rows):
        head += ['template_x', 'template_y', 'template_z']
        rows = [r + ['n/a', 'n/a', 'n/a'] for r in rows]
    return head, rows


def events_rows(rec: Recording, stats: dict | None = None):
    """events.tsv rows from the stim groups. Placeholder groups (Homer3 writes [[0]] for a condition without trials;
    fewer than 3 columns) are skipped, and rows repeated exactly (Homer3 exports carry stim01.. and stim1.. copies of the
    same conditions) are written once; counts go to `stats`."""
    rows, seen = [], {}
    st = {'raw_rows': 0, 'placeholder_rows': 0, 'duplicate_rows': 0}
    t0 = float(rec.time[0]) if len(rec.time) else 0.0      # BIDS onsets are relative to the first sample
    for s in rec.stims:
        d = np.atleast_2d(np.asarray(s.data, dtype=float)) if np.asarray(s.data).size else np.zeros((0, 3))
        if d.size == 0:
            continue
        if d.shape[1] < 3 or (d.shape[0] == 1 and not np.any(d)):
            st['placeholder_rows'] += d.shape[0]
            continue
        for r in d:
            st['raw_rows'] += 1
            key = (round(float(r[0]), 6), s.name)
            dur = _fmt(r[1]) if s.duration_known and len(r) > 1 and math.isfinite(r[1]) else 'n/a'
            val = _fmt(r[2]) if len(r) > 2 and math.isfinite(r[2]) else 'n/a'
            if key in seen:
                # the same event in a second stim group (Homer3 stim0N/stimN copies): listed once, longest duration
                st['duplicate_rows'] += 1
                old = rows[seen[key]]
                if dur != 'n/a' and (old[1] == 'n/a' or float(dur) > float(old[1])):
                    old[1] = dur
                continue
            seen[key] = len(rows)
            rows.append([float(f'{float(r[0]) - t0:.10g}'), dur, s.name, val])
    rows.sort(key=lambda x: x[0])
    if stats is not None:
        stats.update(st)
    return ['onset', 'duration', 'trial_type', 'value'], rows


EVENTS_JSON = {
    'onset': {'Description': 'Onset of the event relative to the first sample of the SNIRF time vector (SNIRF stim '
                       'onsets minus time[0])', 'Units': 's'},
    'duration': {'Description': 'Duration of the event; n/a when the source marks onsets only', 'Units': 's'},
    'trial_type': {'Description': 'Condition / stimulus name as stored in the source file (SNIRF stim name, Homer '
                                  'CondNames or condition index, NIRx trigger code)'},
    'value': {'Description': 'Stimulus amplitude / marker value as stored in the source file'},
}
