"""Vendor table exports into the Recording model.

* read_shimadzu_txt(path): Shimadzu LABNIRS/FOIRE text export ([File Information] header, 'ch- N' row, then
  'Time(sec) Task Mark Count oxyHb deoxyHb totalHb ...'). Hb columns -> processed channels HbO/HbR/HbT; Mark column
  (non-zero codes) -> events. Header Name/ID/Comment values are returned as forbidden tokens, never written.
* read_nirskit_mat(path): MATLAB struct nirs_data / nirsdata with oxyData, dxyData (or deoxyData), totalData and fs
  (or sampling period T); vector_onset -> events. preprocessSet (if present) is reported as preprocessing state.
* read_homer_mat(path): a Homer-format .mat (d, t, SD) saved with a .mat extension.
"""
from __future__ import annotations

import re

import numpy as np

from .model import PROCESSED, Channel, Recording, Stim
from .readers import _field, _load_mat, read_homer_nirs

HB = {'oxyhb': 'HbO', 'deoxyhb': 'HbR', 'totalhb': 'HbT', 'oxy': 'HbO', 'deoxy': 'HbR', 'total': 'HbT'}


def read_shimadzu_txt(path, drop_leading_task_run: bool = False) -> Recording:
    """drop_leading_task_run (dataset config reader_kw): a Task-column code already set at the first sample is the level
    held over from before this export began (zenodo_18358837: code 4 'exhaustion' from t=0 in 74 of 108 files, the
    authors' own scripts skip it), not a marker sent during the recording: that first run is not written as an event."""
    raw = open(path, 'rb').read().decode('latin-1')
    lines = raw.splitlines()
    sep = '\t'
    hit = [i for i, l in enumerate(lines) if 'Time(sec)' in [c.strip() for c in l.split('\t')]]
    if not hit:                       # comma-separated export of the same layout
        sep = ','
        hit = [i for i, l in enumerate(lines) if 'Time(sec)' in [c.strip() for c in l.split(',')]]
    if not hit:
        raise ValueError('no Time(sec) column header (not a Shimadzu signal export)')
    hi = hit[0]
    header = lines[:hi]
    forb = []
    for l in header:
        parts = [x.strip() for x in l.split(sep) if x.strip() != ''] if sep == ',' else [x.strip() for x in l.split('\t')]
        for key in ('Name', 'ID'):
            if parts and parts[0] == key and len(parts) > 1 and parts[1]:
                forb.append(parts[1])
    cols = [c.strip() for c in lines[hi].split(sep)]
    chrow = [c.strip() for c in lines[hi - 1].split(sep)] if hi else []
    rows = [l.split(sep) for l in lines[hi + 1:] if l.strip().strip(sep)]
    n = len(rows)
    ti = cols.index('Time(sec)')
    t = np.array([float(r[ti]) for r in rows])
    mi = cols.index('Mark') if 'Mark' in cols else None
    # the header may list the probe pairs as '(s,d)(s,d)...' (channel k = k-th pair); reviews github_neurzg_fnirs_data,
    # zenodo_8108750, osf_93p5e: use them as source/detector instead of S<k>_D<k>
    pairs = []
    for l in header:
        pp = re.findall(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)', l)
        if len(pp) > len(pairs):
            pairs = [(int(a), int(b)) for a, b in pp]
    chans, idx = [], []
    nch = len({re.search(r'(\d+)', chrow[j]).group(1) for j, c in enumerate(cols)
               if HB.get(c.lower()) and j < len(chrow) and re.search(r'(\d+)', chrow[j])})
    use_pairs = bool(pairs) and len(pairs) == nch
    for j, c in enumerate(cols):
        k = HB.get(c.lower())
        if not k:
            continue
        m = re.search(r'(\d+)', chrow[j]) if j < len(chrow) else None
        if not m:
            raise ValueError(f'no channel number above column {j}')
        ch = int(m.group(1))
        s_, d_ = pairs[ch - 1] if use_pairs and 1 <= ch <= len(pairs) else (ch, ch)
        chans.append(Channel(s_, d_, 0, PROCESSED, k, ''))
        idx.append(j)
    x = np.full((n, len(idx)), np.nan)
    for i, r in enumerate(rows):
        for jj, j in enumerate(idx):
            if j < len(r) and r[j].strip():
                x[i, jj] = float(r[j])
    stims = []
    if mi is not None:
        codes = []
        for r in rows:
            m = re.match(r'\s*(\d+)', r[mi]) if mi < len(r) else None
            codes.append(int(m.group(1)) if m else 0)
        codes = np.array(codes)
        for c in sorted(set(codes[codes != 0].tolist())):
            sel = np.flatnonzero(codes == c)
            stims.append(Stim(str(c), np.column_stack([t[sel], np.zeros(len(sel)), np.ones(len(sel))]),
                              duration_known=False))
    note_task = False
    rec_notes_lead = []
    dropped_lead = None
    if not stims and 'Task' in cols:
        # no Mark events: the Task column holds the task code over each block (reviews: figshare_31839673, osf_jw3me,
        # github_neurzg). Each run of one non-zero code is an event: onset = first sample, duration = block length
        ti_ = cols.index('Task')
        codes = []
        for r in rows:
            m = re.match(r'\s*(\d+)', r[ti_]) if ti_ < len(r) else None
            codes.append(int(m.group(1)) if m else 0)
        codes = np.array(codes)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        starts = [i for i in range(len(codes)) if codes[i] != 0 and (i == 0 or codes[i - 1] != codes[i])]
        dropped_lead = None
        if drop_leading_task_run and starts and starts[0] == 0:
            e0 = 0
            while e0 + 1 < len(codes) and codes[e0 + 1] == codes[0]:
                e0 += 1
            dropped_lead = (int(codes[0]), float(t[e0] - t[0] + dt))
            starts = starts[1:]
        by = {}
        for s0 in starts:
            e = s0
            while e + 1 < len(codes) and codes[e + 1] == codes[s0]:
                e += 1
            by.setdefault(int(codes[s0]), []).append((t[s0], t[e] - t[s0] + dt))
        for c, ev in sorted(by.items()):
            a = np.array(ev)
            stims.append(Stim(str(c), np.column_stack([a[:, 0], a[:, 1], np.ones(len(a))]), duration_known=True))
        note_task = bool(by)
        if dropped_lead:
            # no per-recording numbers in notes (the README de-duplicates identical notes across recordings)
            rec_notes_lead = ['a Task code already set at the first sample (held over from before the export began) '
                              'is not written as an event (dataset config drop_leading_task_run)']
        else:
            rec_notes_lead = []
    ns = max(c.source for c in chans)
    nd = max(c.detector for c in chans)
    rec = Recording(x, t, chans, [], ns, nd, stims=stims, source_format='shimadzu_txt')
    if use_pairs:
        rec.notes.append(f'source/detector pairs from the export header pair list ({len(pairs)} pairs)')
    rec.notes += rec_notes_lead
    if note_task:
        rec.notes.append('events from the Shimadzu Task column (one event per block of a non-zero task code; '
                         'duration = block length); the Mark column holds no codes')
    rec.meta['ManufacturerName'] = 'Shimadzu'
    rec.meta['_forbidden'] = forb
    if note_task and dropped_lead:
        rec.meta['_dropped_leading_task_run'] = {'code': dropped_lead[0], 'duration_s': dropped_lead[1]}
    dt = next((l for l in header if 'Data Type' in l), '')
    rec.notes.append('Shimadzu text export (Hb values as exported; unit not stated in the file); '
                     + ('' if use_pairs else 'source/detector indices are the Shimadzu channel numbers; ')
                     + 'Mark column codes -> events')
    if 'Hb' not in dt:
        rec.notes.append('Shimadzu Data Type line not found')
    del ti
    return rec


def read_nirskit_mat(path) -> Recording:
    m, ver = _load_mat(path)
    # 'split_nirsdata': the struct NIRS-KIT saves for data split by condition (osf_q28za)
    key = next((k for k in ('nirs_data', 'nirsdata', 'nirsData', 'split_nirsdata') if k in m), None)
    if key is None:
        raise ValueError('no nirs_data/nirsdata/split_nirsdata struct')
    s = m[key]
    parts = []
    for fld, lab in (('oxyData', 'HbO'), ('dxyData', 'HbR'), ('deoxyData', 'HbR'), ('totalData', 'HbT')):
        v = _field(s, fld)
        if v is not None and np.asarray(v).size:
            parts.append((lab, np.atleast_2d(np.asarray(v, dtype=float))))
    if not parts:
        raise ValueError('no oxyData/dxyData')
    nch_f = _field(s, 'nch')
    if nch_f is not None and np.asarray(nch_f).size == 1:
        # orientation from the struct's channel count: arrays stored channel x time are transposed
        nch0 = int(np.asarray(nch_f, dtype=float).ravel()[0])
        parts = [(lab, a.T if a.shape[1] != nch0 and a.shape[0] == nch0 else a) for lab, a in parts]
    nt = parts[0][1].shape[0]
    fs = _field(s, 'fs')
    if fs is not None and np.asarray(fs).size:
        fs = float(np.asarray(fs).ravel()[0])
        fs_src = 'variable fs'
    else:
        T = float(np.asarray(_field(s, 'T')).ravel()[0])
        fs = 1.0 / T
        fs_src = 'variable T (sampling period)'
    t = np.arange(nt) / fs
    chans, cols = [], []
    nch = parts[0][1].shape[1]
    # channel labels 'Rx<d>-Tx<s>' (or 'S<s>-D<d>'), one per channel: the source/detector of each channel (review
    # mendeley_y7c53h45jw); otherwise the channel number is used for both
    labs = [str(x).strip() for x in _cellstr_any(_field(s, 'label'))]
    sd = []
    for lb in labs:
        m1 = re.fullmatch(r'(?i)Rx\s*(\d+)\s*-\s*Tx\s*(\d+)', lb)
        m2 = re.fullmatch(r'(?i)S\s*(\d+)\s*[-_]\s*D\s*(\d+)', lb)
        if m1:
            sd.append((int(m1.group(2)), int(m1.group(1))))
        elif m2:
            sd.append((int(m2.group(1)), int(m2.group(2))))
        else:
            sd = []
            break
    use_lab = len(sd) == nch and len(set(sd)) == nch
    grid_note = ''
    if not use_lab:
        sd, grid_note = _probe_grid_pairs(_field(_field(s, 'probe2d'), 'probeSet') if _field(s, 'probe2d') is not None
                                          else None, nch)
        use_lab = bool(sd)
    for ch in range(nch):
        s_, d_ = sd[ch] if use_lab else (ch + 1, ch + 1)
        for lab, a in parts:
            if a.shape != parts[0][1].shape:
                raise ValueError('oxy/deoxy arrays differ in shape')
            chans.append(Channel(s_, d_, 0, PROCESSED, lab, ''))
            cols.append(a[:, ch])
    x = np.column_stack(cols)
    stims = []
    vo = _field(s, 'vector_onset')
    if vo is not None and np.asarray(vo).size == nt:
        vo = np.asarray(vo).ravel().astype(float)
        for c in sorted(set(vo[vo != 0].tolist())):
            sel = np.flatnonzero(vo == c)
            stims.append(Stim(str(int(c)) if float(c).is_integer() else str(c),
                              np.column_stack([t[sel], np.zeros(len(sel)), np.ones(len(sel))]), duration_known=False))
    wl = _field(s, 'wavelength')
    wl = [float(v) for v in np.asarray(wl, dtype=float).ravel()] if wl is not None and np.asarray(wl).size else []
    wl = wl if len(wl) >= 2 and all(600 <= v <= 1000 for v in wl) else []
    ns_ = max(c.source for c in chans)
    nd_ = max(c.detector for c in chans)
    rec = Recording(x, t, chans, wl, ns_, nd_, stims=stims, source_format='nirskit_mat')
    if use_lab and grid_note:
        rec.notes.append(grid_note)
    elif use_lab:
        rec.notes.append(f'source/detector of each channel from the struct channel labels (Rx<d>-Tx<s>: {ns_} sources, '
                         f'{nd_} detectors)')
    if wl:
        rec.notes.append(f'probe wavelengths {wl} nm from the struct field wavelength')
    sysname = _field(s, 'system')
    if isinstance(sysname, str) and sysname.strip():
        rec.meta['Model'] = sysname.strip()
    pre = _field(s, 'preprocessSet')
    if pre is not None and np.asarray(pre, dtype=object).size:
        rec.notes.append('NIRS-KIT struct with a preprocessSet (the Hb values may be preprocessed: '
                         'detrend/motion correction/filter steps are listed in the source file)')
    rec.notes.append(f'NIRS-KIT-style MATLAB struct ({ver}); fs from {fs_src}' +
                     ('' if use_lab else '; source/detector indices are channel numbers'))
    subj = _field(s, 'subject')
    rec.meta['_forbidden'] = [subj] if isinstance(subj, str) and subj.strip() else []
    return rec


def _probe_grid_pairs(grid, nch):
    """NIRS-KIT probe2d.probeSet grid (Hitachi layout): optodes -1xxx (sources) and -2xxx (detectors), channels 1000+k
    placed between their two optodes (row or column neighbours). Returns ([(source, detector)] per channel k, note) or
    ([], '') when the grid does not give exactly one source and one detector neighbour for every channel."""
    if grid is None:
        return [], ''
    g = np.asarray(grid)
    if g.ndim != 2 or not g.size or g.dtype.kind not in 'iuf':
        return [], ''
    g = g.astype(int)
    srcs = sorted({-v for v in g.ravel() if -2000 < v <= -1000})
    dets = sorted({-v for v in g.ravel() if v <= -2000})
    out = {}
    for (i, j), v in np.ndenumerate(g):
        if 1000 < v < 2000:
            nb = [g[a, b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                  if 0 <= a < g.shape[0] and 0 <= b < g.shape[1] and g[a, b] < 0]
            ss = [-x for x in nb if -2000 < x <= -1000]
            dd = [-x for x in nb if x <= -2000]
            if len(ss) != 1 or len(dd) != 1:
                return [], ''
            out[v - 1000] = (srcs.index(ss[0]) + 1, dets.index(dd[0]) + 1)
    if sorted(out) != list(range(1, nch + 1)):
        return [], ''
    return [out[k] for k in range(1, nch + 1)], (
        f'source/detector of each channel from the struct probe2d.probeSet grid (optode codes -1xxx = {len(srcs)} '
        f'sources, -2xxx = {len(dets)} detectors, numbered in code order; channel 1000+k between its two optodes)')


def _cellstr_any(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)):
        return [x if isinstance(x, str) else ''.join(map(chr, np.asarray(x).ravel().astype(int)))
                if isinstance(x, np.ndarray) and x.dtype.kind in 'iuf' else str(x) for x in v]
    a = np.asarray(v, dtype=object).ravel()
    return [x if isinstance(x, str) else str(x) for x in a]


def read_homer_mat(path, **kw) -> Recording:
    rec = read_homer_nirs(path, **kw)
    rec.source_format = 'homer_mat'
    return rec


HITACHI_RX = re.compile(r'(?i)^(?P<key>.*?)[_ -]*(?:HBA_)?Probe(?P<probe>\d+)[_ -]*(?P<kind>Oxy|Deoxy|Total)\.csv$')
HITACHI_KIND = {'oxy': 'HbO', 'deoxy': 'HbR', 'total': 'HbT'}


def _hitachi_one(path):
    raw = open(path, 'rb').read().decode('latin-1')
    lines = raw.splitlines()
    di = next(i for i, l in enumerate(lines) if l.split(',')[0].strip() == 'Data')
    hdr = {}
    for l in lines[:di]:
        p = [x.strip() for x in l.split(',')]
        if p and p[0] and len(p) > 1:
            hdr[p[0]] = [x for x in p[1:] if x != '']
    cols = [c.strip() for c in lines[di + 1].split(',')]
    m = re.match(r'(?i)Probe(\d+)\((Oxy|Deoxy|Total)\)', cols[0])
    chi = [j for j, c in enumerate(cols) if re.fullmatch(r'CH\d+', c)]
    mi = cols.index('Mark') if 'Mark' in cols else None
    rows = [l.split(',') for l in lines[di + 2:] if l.strip() and l.split(',')[0].strip()]
    x = np.array([[float(r[j]) if r[j].strip() else np.nan for j in chi] for r in rows])
    marks = np.array([float(r[mi]) if mi is not None and r[mi].strip() else 0.0 for r in rows])
    period = float(hdr['Sampling Period[s]'][0])
    return {'probe': int(m.group(1)) if m else None, 'kind': m.group(2).lower() if m else None,
            'ch': [int(cols[j][2:]) for j in chi], 'x': x, 'marks': marks, 'period': period, 'hdr': hdr}


def read_hitachi_mes(path) -> Recording:
    """Hitachi ETG raw MES csv (columns CH<k>(<wavelength>)) through mne.io.read_raw_hitachi: raw intensities per
    wavelength, events from the Mark column (MNE annotations)."""
    import mne
    raw = mne.io.read_raw_hitachi(path, preload=True, verbose='ERROR')
    x = raw.get_data().T
    names = raw.ch_names
    wl = sorted({float(n.split(' ')[1]) for n in names})
    chans = []
    for n in names:
        sd, w = n.split(' ')
        s_, d_ = sd[1:].split('_D')
        chans.append(Channel(int(s_), int(d_), wl.index(float(w)) + 1, 1, '', ''))
    t = raw.times.copy()
    stims = []
    ann = raw.annotations
    for desc in sorted(set(ann.description)):
        on = np.array([o for o, d in zip(ann.onset, ann.description) if d == desc])
        stims.append(Stim(str(desc), np.column_stack([on, np.zeros(len(on)), np.ones(len(on))]), duration_known=False))
    ns = max(c.source for c in chans)
    nd = max(c.detector for c in chans)
    rec = Recording(x, t, chans, wl, ns, nd, stims=stims, source_format='hitachi_mes')
    rec.meta['ManufacturerName'] = 'Hitachi'
    rec.meta['_forbidden'] = []
    rec.notes.append('Hitachi ETG raw MES csv read with mne.io.read_raw_hitachi (source/detector pairs and nominal '
                     'wavelengths from the MNE Hitachi probe layout; values are the exported raw intensities, MNE '
                     'scaling unchanged); Mark column -> events')
    return rec


def read_hitachi_csv(paths) -> Recording:
    """Hitachi ETG HBA csv exports of ONE run (one file per probe x Hb kind), merged into one recording when every
    file has the same number of samples and sampling period (raises otherwise, so the run is converted per file)."""
    if len(paths) == 1:
        head = open(paths[0], 'rb').read(20000).decode('latin-1')
        if re.search(r'(?m)^Probe\d+,CH\d+\(\d', head):
            return read_hitachi_mes(paths[0])
    parts = sorted((_hitachi_one(p) for p in paths), key=lambda d: (d['probe'] or 0, ['oxy', 'deoxy', 'total'].index(d['kind'] or 'oxy')))
    n = {d['x'].shape[0] for d in parts}
    per = {d['period'] for d in parts}
    if len(n) != 1 or len(per) != 1:
        raise ValueError(f'files of one run differ: samples {sorted(n)} periods {sorted(per)}')
    nt = n.pop()
    period = per.pop()
    t = np.arange(nt) * period
    probes = sorted({d['probe'] for d in parts})
    maxch = {p: max(max(d['ch']) for d in parts if d['probe'] == p) for p in probes}
    off, o = {}, 0
    for p in probes:
        off[p] = o
        o += maxch[p]
    chans, cols = [], []
    order = []
    for d in parts:
        for j, c in enumerate(d['ch']):
            order.append((off[d['probe']] + c, ['oxy', 'deoxy', 'total'].index(d['kind']), d, j))
    order.sort(key=lambda z: (z[0], z[1]))
    for g, _, d, j in order:
        chans.append(Channel(g, g, 0, PROCESSED, HITACHI_KIND[d['kind']], ''))
        cols.append(d['x'][:, j])
    x = np.column_stack(cols)
    marks = parts[0]['marks']
    for d in parts[1:]:
        if not np.array_equal(d['marks'], marks):
            raise ValueError('Mark columns differ between the files of one run')
    stims = []
    for c in sorted(set(marks[marks != 0].tolist())):
        sel = np.flatnonzero(marks == c)
        stims.append(Stim(str(int(c)) if float(c).is_integer() else str(c),
                          np.column_stack([t[sel], np.zeros(len(sel)), np.ones(len(sel))]), duration_known=False))
    rec = Recording(x, t, chans, [], o, o, stims=stims, source_format='hitachi_csv')
    rec.meta['ManufacturerName'] = 'Hitachi'
    h = parts[0]['hdr']
    forb = [v for k in ('ID', 'Name') for v in h.get(k, [])[:1]]
    rec.meta['_forbidden'] = forb
    age = (h.get('Age') or [''])[0].strip().lower().rstrip('y').strip()
    sex = (h.get('Sex') or [''])[0].strip()
    rec.meta['_participant'] = {k: v for k, v in (('age', age if re.fullmatch(r'\d{1,3}', age) else ''),
                                                   ('sex', {'male': 'M', 'female': 'F'}.get(sex.lower(), ''))) if v}
    rec.notes.append(f"Hitachi ETG HBA csv exports (probes {probes}; Hb kinds per probe merged into one run); "
                     'source/detector indices are channel numbers with probe offsets; Mark column -> events; '
                     'the clock-time column is not converted (time = sample index x Sampling Period)')
    return rec
