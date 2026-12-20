"""Readers for releases whose signals are neither one table per file nor a vendor format already covered (lane 7 code E).

* read_arrays(path, cfg)  MATLAB / NumPy .npz containers holding the signals as separate arrays (one per wavelength or
  Hb kind, or one channel x time array with a names array). Config block `arrays`:
    container   mat | npz | h5 (plain HDF5, read lazily; '@name' walks an attribute; datasets as stored)
    signals     list of {var, kind, transpose} (kind HbO|HbR|HbT|raw:<nm>, one array = one kind, column k = channel k)
                or {var, transpose, names_var, kind_regex {kind: regex on the name}, pair_regex (2 groups: source,
                detector)}; `var` walks struct fields / dict keys with '.', cells / lists with '[i]' (0-based)
                or, for one variable per channel (BBCI MATLAB export ch1..chN), {var_template: 'ch{i}', names_var, ...}:
                column k is the 1-D variable var_template with i = k + 1, one per name in names_var; instead of
                pair_regex, channel_regex (1 group) takes the release's channel number as source = detector index
    labels_var  channel labels (notes only; never used as source/detector)
    time_var    time vector (seconds after time_scale); or fs (number, fs_source) or fs_var (+ fs_var_is_period)
    events      list of {var, mode: samples|codes|onset_code, name, index_base (0|1 for sample indices), optional}
                samples: var = sample indices of one event type `name`; codes: var = per-sample code vector (non-zero
                rows = events); onset_code: var = n x >=2 array (onset s, code); boxcar: var = per-sample 0/1 vector (or
                column `column` of a samples x conditions array) -> one event `name` per run of 1s with its duration; bbci_mrk: var = a BBCI marker struct
                (time in ms, y = classes x events one-hot, className), trial name = className of each event, sample =
                ceil(time * fs / 1000) as in bbci_public proc_segmentation (1-based, index_base default 1); optional
                duration (s, stated task length) and duration_source
    skip_if_zero_var  a scalar var; when 0 the file holds no fNIRS signals (raises NoSignal)
    unit, unit_source, pairs (explicit [source, detector] per channel k, pairs_source)
    dims        (per signal) axis names of a 3-D array, e.g. ['detector', 'source', 'time'] as the release states them:
                every source-detector combination becomes one channel of that signal's kind (S<s>_D<d>)
* read_mne_fif(path)     MNE-Python FIF raw with fnirs channels ('S<s>_D<d> hbo|hbr|<nm>'), positions and annotations.
* read_group(paths, cfg) one recording released as several tables (e.g. oxy + deoxy + event files): config block `group`
                roles: {role: {regex on the file path, table: <readers_table config>}} for signal roles and optional
                events {regex, sample_col, code_cols, index_base} (rows = sample index + code columns). Signal parts must
                have the same number of samples; channels are concatenated in role order, time from the first part.
"""
from __future__ import annotations

import re

import numpy as np

from .model import CW_AMPLITUDE, PROCESSED, Channel, Recording, Stim


class NoSignal(ValueError):
    pass


_TOK = re.compile(r'([^.\[\]]+)|\[(\d+)\]')


def walk(obj, path):
    """'a.b[1].c' over dicts / MATLAB structs (attributes) / cells (object arrays, lists); indices are 0-based."""
    o = obj
    for name, idx in _TOK.findall(path):
        if name:
            if name == '*' and isinstance(o, dict):
                ks = [k for k in o if not str(k).startswith('__')]
                if len(ks) != 1:
                    raise KeyError(f'* needs exactly one top-level variable, found {ks}')
                o = o[ks[0]]           # the file's single variable, whatever its name (cnt_<task>)
            elif name.startswith('@'):
                o = o.attrs[name[1:]]          # HDF5 attribute
            elif isinstance(o, dict) or (hasattr(o, 'keys') and hasattr(o, 'attrs')):
                o = o[name]
            elif isinstance(o, np.ndarray) and o.dtype.names and name in o.dtype.names:
                o = o[name]
            else:
                o = getattr(o, name)
        else:
            i = int(idx)
            if isinstance(o, np.ndarray):
                o = o.ravel()[i] if o.dtype == object or o.ndim > 1 else o[i]
            else:
                o = o[i]
    return o


def _load(path, container):
    if container == 'h5':
        import h5py
        return h5py.File(path, 'r')          # read lazily: only the walked datasets are loaded
    if container == 'npz':
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    from .readers import _load_mat
    return _load_mat(path)[0]


def _names(v):
    if isinstance(v, bytes):
        v = v.decode('utf-8', 'replace')
    if isinstance(v, str):
        return [v] if '\n' not in v else [x for x in v.splitlines() if x.strip()]
    a = np.asarray(v, dtype=object).ravel()
    out = []
    for x in a:
        if isinstance(x, np.ndarray):
            x = x.ravel()
            x = x[0] if x.size == 1 and not np.issubdtype(x.dtype, np.number) else \
                ''.join(map(chr, x.astype(int))) if x.dtype.kind in 'iuf' else ''.join(map(str, x))
        out.append(x.decode('utf-8', 'replace').strip() if isinstance(x, bytes) else str(x).strip())
    return out


def _kind_channel(kind, s, d, wl, unit):
    if kind.startswith('raw:'):
        return Channel(s, d, wl.index(float(kind.split(':')[1])) + 1, CW_AMPLITUDE, '', unit)
    return Channel(s, d, 0, PROCESSED, kind, unit)


def _stims_from(m, t, evs):
    stims = []
    for ev in evs or []:
        try:
            v = walk(m, ev['var'])
            v = v if ev.get('mode') == 'bbci_mrk' else np.asarray(v, dtype=float)
        except (KeyError, AttributeError, IndexError):
            if ev.get('optional'):
                continue        # this file has no such marker field
            raise
        mode = ev.get('mode', 'samples')
        if mode == 'samples':
            idx = v.ravel().astype(int) - int(ev.get('index_base', 0))
            idx = idx[(idx >= 0) & (idx < len(t))]
            if len(idx):
                stims.append(Stim(str(ev['name']), np.column_stack([t[idx], np.zeros(len(idx)), np.ones(len(idx))]),
                                  duration_known=False))
        elif mode == 'codes':
            v = v.ravel()
            if v.size != len(t):
                raise ValueError(f"event code vector {ev['var']} has {v.size} samples, signals {len(t)}")
            for c in sorted(set(v[np.nan_to_num(v) != 0].tolist())):
                sel = np.flatnonzero(v == c)
                stims.append(Stim(str(int(c)) if float(c).is_integer() else str(c),
                                  np.column_stack([t[sel], np.zeros(len(sel)), np.ones(len(sel))]), duration_known=False))
        elif mode == 'bbci_mrk':
            stims += _bbci_mrk(walk(m, ev['var']), t, ev)
        elif mode == 'boxcar':
            # per-sample 0/1 stimulus vector (column `column` of a samples x conditions array): one event per run of
            # non-zero samples, onset = first sample, duration = run length in samples x sample interval
            if v.ndim == 2 and 'column' in ev:
                v = v[:, int(ev['column'])]
            v = np.nan_to_num(v.ravel()) != 0
            if v.size != len(t):
                raise ValueError(f"boxcar vector {ev['var']} has {v.size} samples, signals {len(t)}")
            d = np.diff(np.r_[0, v.astype(int), 0])
            on, off = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            if len(on):
                dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
                stims.append(Stim(str(ev['name']), np.column_stack([t[on], (off - on) * dt, np.ones(len(on))]),
                                  duration_known=True))
        elif mode == 'onset_code':
            v = np.atleast_2d(v)
            for c in sorted(set(v[:, 1].tolist())):
                on = v[v[:, 1] == c, 0]
                stims.append(Stim(str(int(c)) if float(c).is_integer() else str(c),
                                  np.column_stack([on, np.zeros(len(on)), np.ones(len(on))]), duration_known=False))
        else:
            raise ValueError(f'unknown event mode {mode}')
    return stims


def _bbci_mrk(mk, t, ev):
    """BBCI toolbox marker struct -> one Stim per class (className), onsets on the sample grid t."""
    tm = np.asarray(walk(mk, 'time'), dtype=float).ravel()
    y = np.asarray(walk(mk, 'y'), dtype=float)
    y = y.reshape(1, -1) if y.ndim == 1 else y
    names = _names(walk(mk, 'className'))
    if y.shape != (len(names), tm.size):
        raise ValueError(f'mrk.y has shape {y.shape}, expected (classes {len(names)}, events {tm.size})')
    if not np.all(y.sum(0) == 1):
        raise ValueError('mrk.y is not one class per event')
    fs = (len(t) - 1) / (t[-1] - t[0])
    si = 1000.0 / fs
    idx = np.ceil((tm - si / 100) / si).astype(int) - int(ev.get('index_base', 1))
    if np.any((idx < 0) | (idx >= len(t))):
        raise ValueError(f'{int(np.sum((idx < 0) | (idx >= len(t))))} BBCI markers outside the recording')
    dur = ev.get('duration')
    out = []
    for k, nm in enumerate(names):
        sel = idx[y[k] == 1]
        if len(sel):
            out.append(Stim(nm, np.column_stack([t[sel], np.full(len(sel), float(dur or 0.0)), np.ones(len(sel))]),
                            duration_known=dur is not None))
    return out


def _fmt_paths(cfg, part):
    """Variable paths with '{axis}' placeholders filled by the 0-based indices of one expanded recording."""
    if not part:
        return cfg
    import json as _json
    txt = _json.dumps(cfg)
    for k, v in part.items():
        txt = txt.replace('{' + k + '}', str(v))
    return _json.loads(txt)


_CACHE = {}


def read_arrays(path, cfg, part=None) -> Recording:
    tvar = cfg.get('time_var')      # unformatted: the note is the same for every expanded recording of one file
    cfg = _fmt_paths(cfg, part)
    if isinstance(path, (list, tuple)):
        # one recording released as several MATLAB files (BBCI export VPnnn/cnt.mat + mrk.mat; convert.py config reader
        # 'arrays' + group.key_regex): the files' variables form one namespace; a name in two files is an error
        m = {}
        for p_ in path:
            for k_, v_ in _load(p_, cfg.get('container', 'mat')).items():
                if str(k_).startswith('__'):
                    continue
                if k_ in m:
                    raise ValueError(f'variable {k_} is in two files of one recording')
                m[k_] = v_
    else:
        key = (path, cfg.get('container', 'mat'))
        if key not in _CACHE:          # one file read once for all its expanded recordings
            _CACHE.clear()
            _CACHE[key] = _load(path, key[1])
        m = _CACHE[key]
    if cfg.get('skip_if_zero_var'):
        try:
            z = np.asarray(walk(m, cfg['skip_if_zero_var']), dtype=float)
        except (KeyError, AttributeError, IndexError):
            z = np.zeros(1)
        if not z.size or not np.any(z):
            raise NoSignal(f"{cfg['skip_if_zero_var']} is 0/absent: the file holds no fNIRS signals")
    unit = cfg.get('unit', '')
    parts = []        # (array time x ch, [kinds], [(s,d) or None])
    for sp in cfg['signals']:
        if sp.get('var_template'):     # one 1-D variable per channel (BBCI MATLAB export: ch1..chN)
            nv = len(_names(walk(m, sp['names_var'])))
            a = np.column_stack([np.asarray(walk(m, sp['var_template'].format(i=k + 1)), dtype=float).ravel()
                                 for k in range(nv)])
        else:
            a = np.asarray(walk(m, sp['var']), dtype=float)
        if sp.get('dims'):
            # one 3-D array per wavelength/kind whose axes the release names (e.g. MATLAB detector x source x time):
            # column (s, d) = source s + 1, detector d + 1, all source-detector combinations, source-major order
            dims = [str(x) for x in sp['dims']]
            if sorted(dims) != ['detector', 'source', 'time'] or a.ndim != 3:
                raise ValueError(f"dims {dims} need a 3-D array with axes detector/source/time, got shape {a.shape}")
            a = np.transpose(a, [dims.index('time'), dims.index('source'), dims.index('detector')])
            ns_, nd_ = a.shape[1], a.shape[2]
            parts.append((a.reshape(a.shape[0], ns_ * nd_), [sp['kind']] * (ns_ * nd_),
                          [(s_ + 1, d_ + 1) for s_ in range(ns_) for d_ in range(nd_)]))
            continue
        if a.ndim == 1:
            a = a[:, None]
        if sp.get('transpose'):
            a = a.T
        if sp.get('names_var'):
            nm = _names(walk(m, sp['names_var']))
            if len(nm) != a.shape[1]:
                raise ValueError(f"{len(nm)} names for {a.shape[1]} channels in {sp['var']}")
            kinds, sds = [], []
            prx = re.compile(sp['pair_regex']) if sp.get('pair_regex') else None
            crx = re.compile(sp['channel_regex']) if sp.get('channel_regex') else None
            for n in nm:
                hits = [k for k, rx in sp['kind_regex'].items() if re.search(rx, n)]
                if len(hits) != 1:
                    raise ValueError(f'channel name {n!r} matches {len(hits)} kinds')
                kinds.append(hits[0])
                if prx:
                    mm = prx.search(n)
                    if not mm:
                        raise ValueError(f'pair_regex does not match channel name {n!r}')
                    sds.append((int(mm.group(1)), int(mm.group(2))))
                elif crx:
                    mm = crx.search(n)
                    if not mm:
                        raise ValueError(f'channel_regex does not match channel name {n!r}')
                    sds.append((int(mm.group(1)), int(mm.group(1))))
                else:
                    sds.append(None)
            parts.append((a, kinds, sds))
        else:
            # 'channel': the release states which channel this one-column array is (cell column k = channel k)
            parts.append((a, [sp['kind']] * a.shape[1],
                          [(int(sp['channel']), int(sp['channel']))] if 'channel' in sp and a.shape[1] == 1 else
                          [None] * a.shape[1]))
    nt = {p[0].shape[0] for p in parts}
    if len(nt) != 1:
        raise ValueError(f'signal arrays differ in samples: {sorted(nt)}')
    nt = nt.pop()
    if cfg.get('time_var'):
        t = np.asarray(walk(m, cfg['time_var']), dtype=float).ravel() * float(cfg.get('time_scale', 1.0))
        if t.size != nt:
            raise ValueError(f'time vector has {t.size} samples, signals {nt}')
        fs_note = f"time from {tvar}"
    else:
        if cfg.get('fs_var'):
            v = float(np.asarray(walk(m, cfg['fs_var']), dtype=float).ravel()[0])
            fs = 1.0 / v if cfg.get('fs_var_is_period') else v
            fs_note = f"fs {fs:g} Hz from {cfg['fs_var']}" + (' (sampling period)' if cfg.get('fs_var_is_period') else '')
        else:
            fs = float(cfg['fs'])
            fs_note = f"time = sample index / {cfg['fs']} Hz ({cfg.get('fs_source', 'fs source not given')})"
        t = np.arange(nt) / fs
    wl = sorted({float(k.split(':')[1]) for p in parts for k in p[1] if k.startswith('raw:')})
    plist = cfg.get('pairs')
    chans, cols = [], []
    for a, kinds, sds in parts:
        if plist is not None and len(plist) != a.shape[1] and not any(sds):
            raise ValueError(f'pairs lists {len(plist)} channels, array has {a.shape[1]}')
        for j in range(a.shape[1]):
            s, d = sds[j] if sds[j] else (tuple(plist[j]) if plist is not None else (j + 1, j + 1))
            chans.append(_kind_channel(kinds[j], int(s), int(d), wl, unit))
            cols.append(a[:, j])
    # channel-major order (all kinds of channel 1, then channel 2 ...) as SNIRF readers expect
    order = sorted(range(len(chans)), key=lambda i: (chans[i].source, chans[i].detector, chans[i].wavelength,
                                                       chans[i].data_type_label))
    chans = [chans[i] for i in order]
    x = np.column_stack([cols[i] for i in order])
    stims = _stims_from(m, t, cfg.get('events'))
    rec = Recording(x, t, chans, wl, max(c.source for c in chans), max(c.detector for c in chans), stims=stims,
                    source_format='arrays:' + cfg.get('container', 'mat'))
    rec.notes.append(fs_note)
    if plist is not None:
        rec.notes.append(f"source/detector of each channel as stated by the release ({cfg.get('pairs_source', 'config')})")
    elif any('channel' in sp for sp in cfg['signals']):
        rec.notes.append(f"one array per channel and wavelength; source/detector indices are the release's channel numbers "
                         f"({cfg.get('channels_source', 'dataset config')})")
    elif any(sp.get('channel_regex') for sp in cfg['signals']):
        rec.notes.append(f"channel names carry channel numbers only (no source/detector pairs): source/detector indices are "
                         f"the release's channel numbers ({cfg.get('channels_source', 'dataset config')})")
    elif all(s is None for p in parts for s in p[2]):
        rec.notes.append('signal arrays without a probe layout: source/detector indices are the channel numbers')
    else:
        rec.notes.append('source/detector indices from the channel names')
    if cfg.get('labels_var'):
        labs = _names(walk(m, cfg['labels_var']))
        rec.notes.append(f"channel labels in the source ({cfg['labels_var']}, channel order): {', '.join(labs)}")
    rec.meta['_forbidden'] = []
    return rec


def read_mne_fif(path, kind_map=None) -> Recording:
    """kind_map (dataset config `fif_kind_map`): re-types FIF channel labels the release itself documents as something
    else, e.g. {"hbr": {"kind": "dOD", "wavelength": 760}, "hbo": {"kind": "dOD", "wavelength": 850},
    "evidence": "<quote/location>"}. Only kind 'dOD' (optical density, SNIRF 99999/dOD with a wavelength) is supported;
    values are written unchanged."""
    import mne
    km = {k: v for k, v in (kind_map or {}).items() if k != 'evidence'}
    for k, v in km.items():
        if not isinstance(v, dict) or v.get('kind') != 'dOD' or not v.get('wavelength'):
            raise ValueError(f'fif_kind_map[{k!r}]: only {{"kind": "dOD", "wavelength": <nm>}} is supported')
    if km and not (kind_map or {}).get('evidence'):
        raise ValueError('fif_kind_map needs an "evidence" quote from the release')
    raw = mne.io.read_raw_fif(path, preload=True, verbose='ERROR')
    picks = mne.pick_types(raw.info, fnirs=True, exclude=[])
    if not len(picks):
        raise ValueError('no fnirs channels in the FIF file')
    rx = re.compile(r'^S(\d+)_D(\d+) (hbo|hbr|\d+(?:\.\d+)?)$')
    info = raw.info
    sd, kinds = [], []
    for p in picks:
        mm = rx.match(info['ch_names'][p])
        if not mm:
            raise ValueError(f"fnirs channel name {info['ch_names'][p]!r} is not 'S<s>_D<d> <kind>'")
        sd.append((int(mm.group(1)), int(mm.group(2))))
        kinds.append(mm.group(3))
    wl = sorted({float(km[k]['wavelength']) if k in km else float(k) for k in kinds if k in km or k not in ('hbo', 'hbr')})
    x = raw.get_data(picks=picks).T
    chans = []
    for (s, d), k, p in zip(sd, kinds, picks):
        if k in km:          # release-documented optical density at a stated wavelength (config fif_kind_map)
            chans.append(Channel(s, d, wl.index(float(km[k]['wavelength'])) + 1, PROCESSED, 'dOD', ''))
            continue
        unit = 'M' if k in ('hbo', 'hbr') else ''      # MNE stores hbo/hbr in mol/L (FIFF unit 'mol')
        chans.append(Channel(s, d, 0, PROCESSED, {'hbo': 'HbO', 'hbr': 'HbR'}[k], unit) if k in ('hbo', 'hbr') else
                     Channel(s, d, wl.index(float(k)) + 1, CW_AMPLITUDE, '', ''))
    ns, nd = max(c.source for c in chans), max(c.detector for c in chans)
    spos = np.full((ns, 3), np.nan)
    dpos = np.full((nd, 3), np.nan)
    for (s, d), p in zip(sd, picks):
        loc = info['chs'][p]['loc']
        if np.all(np.isfinite(loc[3:9])) and np.any(loc[3:9]):
            spos[s - 1] = loc[3:6]
            dpos[d - 1] = loc[6:9]
    t = raw.times.copy()
    stims = []
    ann = raw.annotations
    for desc in sorted(set(ann.description)):
        sel = [i for i, dd in enumerate(ann.description) if dd == desc]
        # with a measurement date, annotation onsets count from it (first_time = first sample); without one they
        # count from the first sample already
        on = np.array([ann.onset[i] for i in sel]) - (raw.first_time if ann.orig_time is not None else 0.0)
        du = np.array([ann.duration[i] for i in sel])
        stims.append(Stim(str(desc), np.column_stack([on, du, np.ones(len(on))]), duration_known=bool(np.any(du > 0))))
    rec = Recording(x, t, chans, wl, ns, nd, stims=stims, source_format='mne_fif')
    if np.all(np.isfinite(spos)) and np.all(np.isfinite(dpos)):
        rec.source_pos, rec.detector_pos, rec.pos_dim, rec.length_unit = spos, dpos, 3, 'm'
        frame = mne.io.constants.FIFF.get(info['chs'][picks[0]]['coord_frame'], info['chs'][picks[0]]['coord_frame'])
        rec.notes.append(f'optode positions from the FIF channel locations (metres, coordinate frame {frame})')
    else:
        rec.notes.append('FIF channel locations incomplete: no optode positions written')
    if km:
        rec.notes.append('MNE-Python FIF raw read with mne.io.read_raw_fif; source/detector from the channel names; '
                         'annotations -> events (onsets relative to the first sample)')
        rec.notes.append('FIF channel labels re-typed as optical density (SNIRF dataType 99999, dataTypeLabel dOD), values '
                         'unchanged: ' + ', '.join(f"'{k}' -> {float(v['wavelength']):g} nm" for k, v in km.items()) +
                         f" ({kind_map['evidence']}); BIDS channel names carry the wavelength")
    else:
        rec.notes.append('MNE-Python FIF raw read with mne.io.read_raw_fif; source/detector from the channel names; '
                         'hbo/hbr values in mol/L as stored by MNE; annotations -> events (onsets relative to the first sample)')
    rec.meta['_forbidden'] = []
    return rec


def read_group(paths, cfg, names=None) -> Recording:
    """names: {local path: release path} so the role regexes match the release file names (staged copies are hashed)."""
    from .readers_table import read_table
    g = cfg['group']
    roles = g['roles']
    parts = []
    used = set()
    nm = names or {p: p for p in paths}
    for role, rc in roles.items():
        hit = [p for p in paths if re.search(rc['regex'], nm[p])]
        if len(hit) != 1:
            raise ValueError(f'role {role}: {len(hit)} files match {rc["regex"]!r}')
        used.add(hit[0])
        parts.append((role, read_table(hit[0], rc['table'])))
    n = {r.n_times for _, r in parts}
    if len(n) != 1:
        raise ValueError(f'files of one recording differ in samples: {sorted(n)}')
    base = parts[0][1]
    t = base.time
    wl = sorted({w for _, r in parts for w in r.wavelengths})
    chans, cols = [], []
    for _, r in parts:
        for j, c in enumerate(r.channels):
            w = wl.index(r.wavelengths[c.wavelength - 1]) + 1 if c.wavelength else 0
            chans.append(Channel(c.source, c.detector, w, c.data_type, c.data_type_label, c.data_unit))
            cols.append(r.data[:, j])
    order = sorted(range(len(chans)), key=lambda i: (chans[i].source, chans[i].detector, chans[i].wavelength,
                                                       ['HbO', 'HbR', 'HbT'].index(chans[i].data_type_label)
                                                       if chans[i].data_type_label in ('HbO', 'HbR', 'HbT') else 9))
    chans = [chans[i] for i in order]
    x = np.column_stack([cols[i] for i in order])
    stims = [s for _, r in parts for s in r.stims]
    ev = g.get('events')
    if ev:
        hit = [p for p in paths if re.search(ev['regex'], nm[p])]
        if len(hit) != 1:
            raise ValueError(f'events: {len(hit)} files match {ev["regex"]!r}')
        used.add(hit[0])
        rows = [l.split() for l in open(hit[0], encoding='utf-8', errors='replace').read().splitlines() if l.strip()]
        si = int(ev.get('sample_col', 0))
        cc = [int(c) for c in ev['code_cols']]
        by = {}
        for r_ in rows:
            k = int(float(r_[si])) - int(ev.get('index_base', 0))
            code = ''.join(str(int(float(r_[c]))) for c in cc)
            by.setdefault(code, []).append(k)
        for code, ks in sorted(by.items()):
            ks = np.array([k for k in ks if 0 <= k < len(t)], dtype=int)
            if len(ks):
                stims.append(Stim(code, np.column_stack([t[ks], np.zeros(len(ks)), np.ones(len(ks))]),
                                  duration_known=False))
    rest = sorted(set(paths) - used)
    if rest:
        raise ValueError(f'{len(rest)} grouped files match no role')
    rec = Recording(x, t, chans, wl, max(c.source for c in chans), max(c.detector for c in chans), stims=stims,
                    source_format='group:' + '+'.join(roles))
    rec.notes.append(f"one recording released as {len(paths)} files ({', '.join(roles)}"
                     + (' + events' if ev else '') + '); channels merged, time from the first file')
    rec.notes += [n for n in base.notes if n not in rec.notes]
    rec.meta['_forbidden'] = []
    return rec
