"""Reader for NIRS Brain AnalyzIR toolbox ('nirs-toolbox', Santosa et al. 2018) nirs.core.Data object arrays saved in
MATLAB v5/v7 MAT files (MCOS classdef objects, which scipy.io cannot decode; read with the mat-io package `matio`).

One MAT variable holds an array of nirs.core.Data, one element per recording (nirs.io.loadDirectory output). Per element:
  data (time x channel), time (s), probe.link (MATLAB table: source, detector, type = wavelength in nm or hbo/hbr/hbt),
  stimulus (Dictionary of nirs.design.StimulusEvents: onset, dur, amp), demographics (Dictionary), description
  (the source file path on the depositor's computer: used to select the element, never written).
Config block `ntb`:
  var             MAT variable holding the object array ('*' = the file's only variable)
  select_regex    regex on the element description, formatted with the expanded part ({axis}); exactly one element
                  (within index_range) must match
  index_range     [lo, hi): 0-based element indices to search (e.g. the .wl1 half of an array that also holds .nirs copies)
  time_from_zero  True: a time vector that does not start at 0 (a trimmed segment) is shifted to start at 0, and the
                  stimulus onsets by the same amount (noted with the offset)
  unit, unit_source  unit of the values when stated (raw intensities: n/a)
Stimulus durations are written as n/a (duration_known False) unless durations_known is True.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

from .model import CW_AMPLITUDE, PROCESSED, Channel, Recording, Stim

MATIO_PATH = os.environ.get('FNIRS_MATIO_PATH',
                            '<workspace>')
_CACHE = {}
_HB = {'hbo': 'HbO', 'hbr': 'HbR', 'hbt': 'HbT'}


def _matio():
    try:
        import matio
    except ImportError:
        if MATIO_PATH not in sys.path:
            sys.path.insert(0, MATIO_PATH)
        import matio
    return matio


def _props(o):
    return o.properties if hasattr(o, 'properties') else o


def _str(v):
    a = np.asarray(v, dtype=object).ravel()
    if not a.size:
        return ''
    x = a[0]
    if isinstance(x, np.ndarray):
        return _str(x)
    return x.decode('utf-8', 'replace') if isinstance(x, bytes) else str(x)


def _dictionary(d):
    """MATLAB containers/Dictionary object (keys, values) -> list of (key, value)."""
    p = _props(d)
    keys = [_str(k) for k in np.asarray(p['keys'], dtype=object).ravel()]
    vals = list(np.asarray(p['values'], dtype=object).ravel())
    if len(keys) != len(vals):
        raise ValueError(f'Dictionary with {len(keys)} keys and {len(vals)} values')
    return list(zip(keys, vals))


def _table(t):
    """MATLAB table object -> {varname: column array}."""
    p = _props(t)
    names = [_str(n) for n in np.asarray(p['varnames'], dtype=object).ravel()]
    cols = list(np.asarray(p['data'], dtype=object).ravel())
    if len(names) != len(cols):
        raise ValueError(f'table with {len(names)} names and {len(cols)} columns')
    return dict(zip(names, cols))


def load(path):
    if path not in _CACHE:              # one file read once for all its expanded recordings
        _CACHE.clear()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _CACHE[path] = _matio().load_from_mat(path)
    return _CACHE[path]


def elements(m, var):
    if var == '*':
        ks = [k for k in m if not str(k).startswith('__')]
        if len(ks) != 1:
            raise KeyError(f'* needs exactly one variable, found {ks}')
        var = ks[0]
    return list(np.asarray(m[var], dtype=object).ravel())


def _fmt(s, part):
    return s.format(**part) if part else s


def read_element(el, cfg, label=''):
    p = _props(el)
    x = np.asarray(p['data'], dtype=float)
    t = np.asarray(p['time'], dtype=float).ravel()
    if x.ndim != 2 or x.shape[0] != t.size:
        raise ValueError(f'data {x.shape} does not match time ({t.size} samples)')
    link = _table(_props(p['probe'])['link'])
    src = np.asarray(link['source'], dtype=float).ravel()
    det = np.asarray(link['detector'], dtype=float).ravel()
    typ = np.asarray(link['type'], dtype=object).ravel()
    if not (src.size == det.size == typ.size == x.shape[1]):
        raise ValueError(f'probe.link has {src.size} rows for {x.shape[1]} data columns')
    unit = cfg.get('unit', '')
    numeric = all(isinstance(v, (int, float, np.integer, np.floating)) or
                  (isinstance(v, np.ndarray) and v.dtype.kind in 'fiu') for v in typ)
    chans, wl = [], []
    if numeric:
        tv = np.array([float(np.asarray(v).ravel()[0]) for v in typ])
        wl = sorted(set(tv.tolist()))
        for s_, d_, w_ in zip(src, det, tv):
            chans.append(Channel(int(s_), int(d_), wl.index(w_) + 1, CW_AMPLITUDE, '', unit))
    else:
        for s_, d_, v in zip(src, det, typ):
            k = _HB.get(_str(v).strip().lower())
            if not k:
                raise ValueError(f'probe.link type {_str(v)!r} is neither a wavelength nor hbo/hbr/hbt')
            chans.append(Channel(int(s_), int(d_), 0, PROCESSED, k, unit))
    known = bool(cfg.get('durations_known'))
    stims = []
    for name, ev in _dictionary(p['stimulus']):
        e = _props(ev)
        on = np.asarray(e['onset'], dtype=float).ravel()
        du = np.asarray(e['dur'], dtype=float).ravel()
        am = np.asarray(e['amp'], dtype=float).ravel()
        if not (on.size == du.size == am.size):
            raise ValueError(f'stimulus {name!r}: onset/dur/amp sizes differ')
        if on.size:
            stims.append(Stim(name, np.column_stack([on, du if known else np.zeros_like(on), am]),
                              duration_known=known))
    # per-recording values (element index, time offset) go to meta['_ntb'], not to the notes: the README lists the
    # notes of all recordings and de-duplicates identical ones only
    notes = ['nirs-toolbox nirs.core.Data objects (MATLAB MCOS objects read with mat-io); channels from probe.link '
             '(source, detector, type)']
    info = {'element': label, 'time_offset_s': 0.0}
    if cfg.get('time_from_zero') and t.size and t[0] != 0:
        t0 = float(t[0])
        t = t - t0
        for s_ in stims:
            s_.data[:, 0] -= t0
        info['time_offset_s'] = t0
        notes.append('source time vectors that do not start at 0 s (segments of longer recordings) are written '
                     'relative to their first sample, event onsets shifted by the same amount')
    ns = int(max(c.source for c in chans))
    nd = int(max(c.detector for c in chans))
    rec = Recording(x, t, chans, [float(w) for w in wl], ns, nd, stims=stims, source_format='nirstoolbox:mat')
    rec.notes += notes
    rec.notes.append('optode positions of the toolbox probe (probe.optodes) are not converted')
    forb = []
    for k, v in _dictionary(p['demographics']) if 'demographics' in p else []:
        if k.lower() == 'name':
            forb.append(_str(v))
    rec.meta['_forbidden'] = [f for f in forb if f]
    rec.meta['_ntb'] = info
    return rec


def read_nirstoolbox(path, cfg, part=None) -> Recording:
    els = elements(load(path), cfg.get('var', '*'))
    lo, hi = cfg.get('index_range') or [0, len(els)]
    rx = re.compile(_fmt(cfg['select_regex'], part)) if cfg.get('select_regex') else None
    if rx is None:
        if 'index' not in cfg:
            raise ValueError('ntb needs select_regex or index')
        hits = [int(_fmt(str(cfg['index']), part))]
    else:
        hits = [i for i in range(lo, min(hi, len(els))) if rx.search(_str(_props(els[i])['description']))]
    if len(hits) != 1:
        raise ValueError(f'ntb select {getattr(rx, "pattern", None)!r}: {len(hits)} matching elements in [{lo}, {hi})')
    i = hits[0]
    return read_element(els[i], cfg, label=f'{i + 1} of {len(els)}')
