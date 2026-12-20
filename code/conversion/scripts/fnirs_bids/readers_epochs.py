"""Epoch-only releases (lane 9 E): files that hold separate trial segments, not one continuous recording.

Each epoch (segment) becomes its own BIDS run; segments are never concatenated and no continuity between them is
invented. The planner calls epoch_keys(path, ecfg) once per release file to list its epochs, then read_epoch(path,
ecfg, part) once per epoch (part = {'epoch': 0-based index, 'epoch_label': label used for the run entity}).

Config block `epochs` (dataset config, every fact with its evidence in the config):
  source        mat3d | csv_blocks | xlsx_sheets | label_blocks
  unit, unit_source   SNIRF dataUnit of the Hb channels ('' = not stated, the default)
  mat3d         one MATLAB array epochs x time x channels per file. var ('*' = the file's single variable),
                kind_from_path {regex on the file name: HbO|HbR|HbT} (exactly one must match), fs + fs_source.
                time = sample index / fs from the first sample of each epoch (the release states no epoch time axis).
  csv_blocks    one table with all epochs stacked: a new epoch starts where the time column decreases.
                time_col, columns {column name: [kind, source, detector]}, label_col (optional: every run of equal
                labels inside an epoch becomes an event, onset = its first time stamp, duration = its sample count /
                the median sample rate). Rows with an empty time cell are skipped (trailing blank lines).
  label_blocks  one header csv per file without a time column, task blocks stacked back to back: a new block starts
                where label_col changes value (the release removed the samples between blocks). fs + fs_source (time =
                sample index / fs from the first sample of each block); column_sets {set name: {column name: [kind,
                source, detector]}}: one run per (block, set), part fields block (0-based) and set for the entity
                templates (e.g. {"run": "{block}", "acq": "{set}"}); event_from_label: one event per block covering the
                whole block, trial_type = the label value (map it with trial_type_map); expected_block_samples
                (optional): every block must have this many samples, else ValueError.
  xlsx_sheets   one workbook per file, one sheet per epoch. sheet_regex (group 1 = epoch label), cond_row and
                header_row (0-based row numbers), cond_value (only columns whose cond_row cell equals it are read),
                time_col (header text), header_regex (groups kind, source, detector), marker {time, name}: one event
                at that time of the epoch time axis when it lies inside the epoch.
  row_trials    one header-less csv per participant and Hb kind, one row per (condition, trial, channel) in the order
                condition, then trial, then channel (release legend), each row the samples of one trial of one channel.
                The file of the other Hb kind is the companion ([regex, replacement] on the data file path). kind and
                companion_kind (HbO|HbR), n_channels, conditions [[label, n_trials], ...] in row order, skip_cols (leading
                columns that are not samples, e.g. a baseline value), fs + fs_source. One run per (condition, trial):
                time = sample index / fs from the first sample of the trial; one event covering the whole trial,
                trial_type = the condition label. Both files must have the same shape. A row count other than
                n_channels x the stated trials is an error unless on_count_mismatch is 'unlabelled' and the rows are a
                multiple of n_channels: the trials are then numbered in row order and their event trial_type is
                unlabelled_trial_type (the condition of each row block is not stated).
  potato_blocks POTATo (Hitachi/NeU platform toolbox) block data: one MATLAB cell {1 x n_cells} per file, each cell
                blocks x time x channels x data kinds, with a companion header file (cell of structs with stim,
                stimTC2 (blocks x time marker rows), samplingperiod (ms), TAGs.DataTag (kind names), TAGs.filename).
                companion [regex, replacement] (convert.py maps the data file path to the header file path),
                cells {cell index: condition label} (order = run order), cell_check {cell index: regex that the
                header TAGs.filename must match}, kinds {kind index: [HbO|HbR|HbT, DataTag text]}, event_name.
                Every block is one run: time = sample index x samplingperiod from the first block sample; trailing
                samples that are NaN in every converted channel (block cut by the end of the recording) are left
                out; one event per block from the first two marker samples of its stimTC2 row (onset, end).
"""
from __future__ import annotations

import csv
import os
import re

import numpy as np

from .model import PROCESSED, Channel, Recording, Stim

_CACHE: dict = {}


def _cached(key, fn):
    if key not in _CACHE:          # one release file parsed once for all its epochs
        _CACHE.clear()
        _CACHE[key] = fn()
    return _CACHE[key]


def _kind(k):
    k = str(k).strip()
    kl = k.lower()
    for want in ('HbO', 'HbR', 'HbT'):
        if kl == want.lower():
            return want
    raise ValueError(f'unknown Hb kind {k!r}')


# ---------------------------------------------------------------- mat3d
def _mat3d(path, ecfg):
    from .readers_extra import walk, _load
    m = _load(path, 'mat')
    a = np.asarray(walk(m, ecfg.get('var', '*')), dtype=float)
    if a.ndim != 3:
        raise ValueError(f'mat3d: expected an epochs x time x channels array, got shape {a.shape}')
    return a


def _mat3d_kind(path, ecfg):
    name = os.path.basename(path)
    hits = [k for rx, k in (ecfg.get('kind_from_path') or {}).items() if re.search(rx, name)]
    if len(hits) != 1:
        raise ValueError(f'mat3d: kind_from_path matches {len(hits)} kinds for {name}')
    return _kind(hits[0])


# ---------------------------------------------------------------- csv_blocks
def _csv_blocks(path, ecfg):
    tc = ecfg['time_col']
    lc = ecfg.get('label_col')
    cols = ecfg['columns']
    with open(path, encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f)
        miss = [c for c in [tc] + list(cols) + ([lc] if lc else []) if c not in (rd.fieldnames or [])]
        if miss:
            raise ValueError(f'csv_blocks: columns missing from the header: {miss}')
        blocks, prev = [], None
        for r in rd:
            ts = (r.get(tc) or '').strip()
            if not ts:
                continue
            t = float(ts)
            if prev is None or t < prev:
                blocks.append({'t': [], 'x': [], 'lab': []})
            prev = t
            b = blocks[-1]
            b['t'].append(t)
            b['x'].append([float(r[c]) for c in cols])
            b['lab'].append((r.get(lc) or '').strip() if lc else '')
    return [{'t': np.asarray(b['t']), 'x': np.asarray(b['x'], dtype=float), 'lab': b['lab']} for b in blocks]


# ---------------------------------------------------------------- label_blocks
def _label_blocks(path, ecfg):
    lc = ecfg['label_col']
    need = [lc] + [c for cs in ecfg['column_sets'].values() for c in cs]
    with open(path, encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f)
        miss = [c for c in need if c not in (rd.fieldnames or [])]
        if miss:
            raise ValueError(f'label_blocks: columns missing from the header: {miss}')
        rows = [r for r in rd if any((r.get(c) or '').strip() for c in need)]
    lab = [(r.get(lc) or '').strip() for r in rows]
    if any(not x for x in lab):
        raise ValueError('label_blocks: empty label cell')
    blocks, k = [], 0
    while k < len(rows):
        j = k
        while j + 1 < len(rows) and lab[j + 1] == lab[k]:
            j += 1
        blocks.append((k, j + 1, lab[k]))
        k = j + 1
    want = ecfg.get('expected_block_samples')
    if want is not None:
        bad = [(i, e - s) for i, (s, e, _) in enumerate(blocks) if e - s != int(want)]
        if bad:
            raise ValueError(f'label_blocks: blocks with another sample count than {want}: {bad[:5]}')
    sets = {}
    for name, cs in ecfg['column_sets'].items():
        sets[name] = np.asarray([[float(r[c]) for c in cs] for r in rows], dtype=float)
    return {'blocks': blocks, 'sets': sets}


def _label_epoch(path, ecfg, part):
    d = _cached((path, 'label_blocks'), lambda: _label_blocks(path, ecfg))
    b, name = int(part['block']), str(part['set'])
    s0, e0, lab = d['blocks'][b]
    x = d['sets'][name][s0:e0]
    fs = float(ecfg['fs'])
    t = np.arange(e0 - s0) / fs
    unit = ecfg.get('unit', '')
    chans = [Channel(int(s), int(dd), 0, PROCESSED, _kind(k), unit) for k, s, dd in ecfg['column_sets'][name].values()]
    chans, x = _sort(chans, x)
    stims = []
    if ecfg.get('event_from_label', True):
        stims.append(Stim(lab, np.asarray([[0.0, round((e0 - s0) / fs, 6), 1.0]])))
    notes = [f"one task block per run: the table stacks the blocks back to back without a time column and a new block "
             f"starts where the {ecfg['label_col']} column changes; time = sample index / {ecfg['fs']} Hz from the first "
             f"sample of the block ({ecfg.get('fs_source', 'fs source not given')}); the samples between blocks are not "
             'in the release, so blocks are separate runs and never joined',
             f"column set '{name}' of the table in this run (one run per block and column set)",
             f"event: one per run covering the whole block, trial_type = the {ecfg['label_col']} value"]
    return x, t, chans, stims, notes


# ---------------------------------------------------------------- xlsx_sheets
def _xlsx_sheets(path, ecfg):
    import openpyxl
    rx = re.compile(ecfg['sheet_regex'])
    hrx = re.compile(ecfg['header_regex'])
    cr, hr = int(ecfg.get('cond_row', 0)), int(ecfg.get('header_row', 1))
    want = str(ecfg.get('cond_value')) if ecfg.get('cond_value') is not None else None
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = {}
    try:
        for sn in wb.sheetnames:
            m = rx.fullmatch(sn)
            if not m:
                continue
            rows = list(wb[sn].iter_rows(values_only=True))
            if len(rows) <= max(cr, hr) + 1:
                raise ValueError(f'xlsx_sheets: sheet {sn} has no data rows')
            hdr = [str(x).strip() if x is not None else '' for x in rows[hr]]
            cond = [str(x).strip() if x is not None else '' for x in rows[cr]]
            if ecfg['time_col'] not in hdr:
                raise ValueError(f"xlsx_sheets: no {ecfg['time_col']!r} column in sheet {sn}")
            ti = hdr.index(ecfg['time_col'])
            sel = []
            for j, h in enumerate(hdr):
                if j == ti or (want is not None and cond[j] != want):
                    continue
                mm = hrx.fullmatch(h)
                if mm:
                    sel.append((j, _kind(mm.group(1)), int(mm.group(2)), int(mm.group(3))))
            if not sel:
                raise ValueError(f'xlsx_sheets: no signal column selected in sheet {sn}')
            body = [r for r in rows[max(cr, hr) + 1:] if r and r[ti] is not None and str(r[ti]).strip() != '']
            t = np.asarray([float(r[ti]) for r in body])
            x = np.asarray([[float(r[j]) if r[j] is not None else np.nan for j, *_ in sel] for r in body], dtype=float)
            n_other = sum(1 for j, h in enumerate(hdr) if j != ti and hrx.fullmatch(h)) - len(sel)
            out[m.group(1)] = {'t': t, 'x': x, 'chans': [s[1:] for s in sel], 'n_other': n_other}
    finally:
        wb.close()
    return out


def _sheet_names(path, ecfg):
    import openpyxl
    rx = re.compile(ecfg['sheet_regex'])
    wb = openpyxl.load_workbook(path, read_only=True)
    try:
        return [rx.fullmatch(s).group(1) for s in wb.sheetnames if rx.fullmatch(s)]
    finally:
        wb.close()


# ---------------------------------------------------------------- potato_blocks
def _potato_cells(path, ecfg):
    """{cell index: blocks x time x channels x len(kinds) array} (only the configured kinds are kept)."""
    import scipy.io as sio
    m = sio.loadmat(path)
    vs = [v for k, v in m.items() if not k.startswith('__')]
    if len(vs) != 1 or vs[0].dtype != object:
        raise ValueError(f'potato_blocks: expected one MATLAB cell variable, got {len(vs)} variables')
    cell = vs[0].ravel()
    kidx = [int(k) for k in ecfg['kinds']]
    out = {}
    for c in ecfg['cells']:
        a = np.asarray(cell[int(c)], dtype=float)
        if a.ndim != 4:
            raise ValueError(f'potato_blocks: cell {c} is not blocks x time x channels x kinds ({a.shape})')
        out[int(c)] = a[:, :, :, kidx]
    return out


def _mstrs(o):
    """Strings of a loadmat cell / char array, flattened in order."""
    if isinstance(o, str):
        return [o]
    o = np.asarray(o)
    if o.dtype == object:
        return [s for x in o.ravel() for s in _mstrs(x)]
    if o.dtype.kind in 'US':
        return [str(x) for x in o.ravel()]
    return []


def _potato_header(path):
    import scipy.io as sio
    m = sio.loadmat(path)
    vs = [v for k, v in m.items() if not k.startswith('__')]
    if len(vs) != 1 or vs[0].dtype != object:
        raise ValueError('potato_blocks: header file is not one MATLAB cell variable')
    out = []
    for h in vs[0].ravel():
        h = h[0, 0] if h.shape else h
        tags = h['TAGs'][0, 0]
        out.append({'stimTC2': np.asarray(h['stimTC2'], dtype=float),
                    'samplingperiod': float(np.asarray(h['samplingperiod']).ravel()[0]),
                    'datatag': _mstrs(tags['DataTag']),
                    'filename': ' '.join(_mstrs(tags['filename']))})
    return out


def _potato_epoch(path, ecfg, part, companion):
    if not companion:
        raise ValueError('potato_blocks: no companion header file (config epochs.companion)')
    cells = _cached((path, 'potato'), lambda: _potato_cells(path, ecfg))
    hdr = _potato_header(companion)
    c, b = int(part['cell']), int(part['block'])
    h = hdr[c]
    rx = (ecfg.get('cell_check') or {}).get(str(c))
    if rx and not re.search(rx, h['filename']):
        raise ValueError(f'potato_blocks: header cell {c} does not match the configured condition (cell_check)')
    kinds = [(int(k), v[0], v[1]) for k, v in ecfg['kinds'].items()]
    for k, _, tag in kinds:
        if k >= len(h['datatag']) or h['datatag'][k] != tag:
            raise ValueError(f'potato_blocks: DataTag {k} is {h["datatag"][k:k + 1]!r}, config says {tag!r}')
    a = cells[c][b]                                     # time x channels x kinds
    n_t, n_ch, _ = a.shape
    if h['stimTC2'].shape != (cells[c].shape[0], n_t):
        raise ValueError(f'potato_blocks: stimTC2 shape {h["stimTC2"].shape} does not fit the block data')
    fin = np.isfinite(a).any(axis=(1, 2))
    n_keep = int(np.nonzero(fin)[0][-1]) + 1 if fin.any() else 0
    if n_keep < 2 or not fin[:n_keep].all():
        raise ValueError('potato_blocks: NaN samples inside a block (only trailing NaN samples are left out)')
    dt = h['samplingperiod'] / 1000.0
    t = np.arange(n_keep) * dt
    x = np.concatenate([a[:n_keep, :, j] for j in range(len(kinds))], axis=1)
    chans = [Channel(ch + 1, ch + 1, 0, PROCESSED, _kind(kname), ecfg.get('unit', ''))
             for _, kname, _ in kinds for ch in range(n_ch)]
    chans, x = _sort(chans, x)
    row = h['stimTC2'][b]
    mk = np.nonzero(np.nan_to_num(row) > 0)[0]
    stims = []
    if len(mk) == 2:
        stims.append(Stim(str(ecfg.get('event_name', 'stim')),
                          np.asarray([[mk[0] * dt, (mk[1] - mk[0]) * dt, 1.0]])))
    elif len(mk):
        # not exactly one onset/end pair: the onset is the first marker, the end is not known
        stims.append(Stim(str(ecfg.get('event_name', 'stim')), np.asarray([[mk[0] * dt, 0.0, 1.0]]),
                          duration_known=False))
    zero = [ch + 1 for ch in range(n_ch) if np.all(a[:n_keep, ch, :] == 0)]
    notes = [f'one POTATo block per run (cell {c + 1}, block {b + 1} of {cells[c].shape[0]}); time = sample index x '
             f'samplingperiod {h["samplingperiod"]:g} ms (header) from the first block sample; the gaps between '
             'blocks are not in the release',
             'event from the block marker row (header stimTC2): onset = first marker sample, duration = second '
             'marker sample - first (when the row holds exactly two markers)',
             'signal arrays without a probe layout: source/detector indices are the channel numbers']
    if n_keep < n_t:
        notes.append(f'{n_t - n_keep} trailing samples are NaN in every channel (block cut by the end of the '
                     'recording) and are left out')
    if zero:
        notes.append(f'channels {zero} are zero in every sample of this block (as released)')
    if len(mk) not in (0, 2):
        notes.append(f'{len(mk)} marker samples in this block (samples {mk.tolist()}): event onset = the first, '
                     'duration n/a')
    return x, t, chans, stims, notes


# ---------------------------------------------------------------- row_trials
def _row_table(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.reader(f) if any(x.strip() for x in r)]
    n = {len(r) for r in rows}
    if len(n) != 1:
        raise ValueError(f'row_trials: rows of unequal length {sorted(n)} in {os.path.basename(path)}')
    return np.asarray([[float(v) for v in r] for r in rows], dtype=float)


def _row_trials_layout(n_rows, ecfg):
    """[(first row, condition label or None, trial number within the condition)] per trial, and whether the row
    count matched the stated conditions."""
    nch = int(ecfg['n_channels'])
    want = sum(int(n) for _, n in ecfg['conditions'])
    if n_rows == nch * want:
        out = []
        for lab, n in ecfg['conditions']:
            for k in range(int(n)):
                out.append((len(out) * nch, str(lab), k + 1))
        return out, True
    if ecfg.get('on_count_mismatch') == 'unlabelled' and n_rows % nch == 0 and n_rows:
        return [(i * nch, None, i + 1) for i in range(n_rows // nch)], False
    raise ValueError(f'row_trials: {n_rows} rows, the release states {nch} channels x {want} trials = {nch * want}')


def _row_epoch(path, ecfg, part, companion):
    if not companion:
        raise ValueError('row_trials: no companion file of the other Hb kind (config epochs.companion)')
    a = _cached((path, 'row_trials'), lambda: _row_table(path))
    b = _row_table(companion)
    if a.shape != b.shape:
        raise ValueError(f'row_trials: {_kind(ecfg["kind"])} file shape {a.shape} != companion shape {b.shape}')
    lay, matched = _row_trials_layout(a.shape[0], ecfg)
    r0, cond, trial = lay[int(part['epoch'])]
    nch, sk = int(ecfg['n_channels']), int(ecfg.get('skip_cols', 0))
    fs = float(ecfg['fs'])
    xa, xb = a[r0:r0 + nch, sk:].T, b[r0:r0 + nch, sk:].T          # time x channel
    x = np.concatenate([xa, xb], axis=1)
    t = np.arange(x.shape[0]) / fs
    unit = ecfg.get('unit', '')
    chans = [Channel(j + 1, j + 1, 0, PROCESSED, _kind(k), unit)
             for k in (ecfg['kind'], ecfg['companion_kind']) for j in range(nch)]
    chans, x = _sort(chans, x)
    lab = cond if cond is not None else str(ecfg.get('unlabelled_trial_type', 'condition_not_stated'))
    stims = [Stim(lab, np.asarray([[0.0, round(x.shape[0] / fs, 6), 1.0]]))]
    notes = [f"one trial per run: each release row holds one trial of one channel; time = sample index / {ecfg['fs']} Hz "
             f"from the first sample of the trial ({ecfg.get('fs_source', 'fs source not given')}); the samples between "
             'trials are not in the release, so trials are separate runs and never joined',
             f'{_kind(ecfg["kind"])} and {_kind(ecfg["companion_kind"])} of a trial come from the two release files of '
             'the participant (same row)',
             'event: one per run covering the whole trial, trial_type = the condition of the row block',
             'signal table without a probe layout: source/detector indices are the table channel numbers']
    if sk:
        notes.append(f'the first {sk} column(s) of every row are not samples ({ecfg.get("skip_cols_note", "see dataset config")}) '
                     'and are not converted')
    if not matched:
        notes.append(f'the file holds {len(lay)} trials instead of the '
                     f"{sum(int(n) for _, n in ecfg['conditions'])} the release describes; which condition each row "
                     f'block belongs to is not stated, so runs follow the row order and the event trial_type is {lab}')
    return x, t, chans, stims, notes


# ---------------------------------------------------------------- public
def epoch_keys(path, ecfg):
    """[(0-based index, label[, extra part fields])] of the epochs in one release file, in file order."""
    src = ecfg['source']
    if src == 'potato_blocks':
        cells = _cached((path, 'potato'), lambda: _potato_cells(path, ecfg))
        out = []
        for c, lab in ecfg['cells'].items():
            for b in range(cells[int(c)].shape[0]):
                out.append((len(out), f'{lab}{b + 1}', {'cell': int(c), 'block': b, 'condition': str(lab)}))
        return out
    if src == 'row_trials':
        a = _cached((path, 'row_trials'), lambda: _row_table(path))
        lay, _ = _row_trials_layout(a.shape[0], ecfg)
        return [(i, str(i + 1), {'trial': tr, 'condition': c if c is not None else 'unlabelled'})
                for i, (_, c, tr) in enumerate(lay)]
    if src == 'mat3d':
        n = _cached((path, 'mat3d'), lambda: _mat3d(path, ecfg)).shape[0]
        return [(i, str(i + 1)) for i in range(n)]
    if src == 'csv_blocks':
        n = len(_cached((path, 'csv'), lambda: _csv_blocks(path, ecfg)))
        return [(i, str(i + 1)) for i in range(n)]
    if src == 'label_blocks':
        d = _cached((path, 'label_blocks'), lambda: _label_blocks(path, ecfg))
        out = []
        for b in range(len(d['blocks'])):
            for name in ecfg['column_sets']:
                out.append((len(out), f'{b + 1}{name}', {'block': b, 'set': name}))
        return out
    if src == 'xlsx_sheets':
        labs = _sheet_names(path, ecfg)
        if len(set(labs)) != len(labs):
            raise ValueError('xlsx_sheets: sheet_regex gives the same epoch label twice')
        return list(enumerate(labs))
    raise ValueError(f'unknown epochs source {src!r}')


def _sort(chans, cols):
    order = sorted(range(len(chans)), key=lambda i: (chans[i].source, chans[i].detector, chans[i].data_type_label))
    return [chans[i] for i in order], cols[:, order]


def read_epoch(path, ecfg, part, companion=None) -> Recording:
    src = ecfg['source']
    unit = ecfg.get('unit', '')
    i = int(part['epoch'])
    stims, notes = [], []
    if src == 'potato_blocks':
        x, t, chans, stims, notes = _potato_epoch(path, ecfg, part, companion)
    elif src == 'mat3d':
        a = _cached((path, 'mat3d'), lambda: _mat3d(path, ecfg))
        kind = _mat3d_kind(path, ecfg)
        x = a[i]
        fs = float(ecfg['fs'])
        t = np.arange(x.shape[0]) / fs
        chans = [Channel(j + 1, j + 1, 0, PROCESSED, kind, unit) for j in range(x.shape[1])]
        notes += [f"one {a.shape[1]}-sample epoch of an epochs x time x channels array per run; time = sample index / "
                  f"{ecfg['fs']} Hz from the first sample of the epoch ({ecfg.get('fs_source', 'fs source not given')}); "
                  'the epoch onset relative to the task is not stated in the release',
                  f'Hb kind from the file name ({kind} only in this file)',
                  'signal arrays without a probe layout: source/detector indices are the channel numbers']
    elif src == 'csv_blocks':
        b = _cached((path, 'csv'), lambda: _csv_blocks(path, ecfg))[i]
        t, x = b['t'], b['x']
        chans = [Channel(int(s), int(d), 0, PROCESSED, _kind(k), unit) for k, s, d in ecfg['columns'].values()]
        chans, x = _sort(chans, x)
        if ecfg.get('label_col'):
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
            ev = {}
            k = 0
            while k < len(t):
                j = k
                while j + 1 < len(t) and b['lab'][j + 1] == b['lab'][k]:
                    j += 1
                if b['lab'][k]:
                    ev.setdefault(b['lab'][k], []).append([t[k], round((j - k + 1) * dt, 6), 1.0])
                k = j + 1
            stims = [Stim(n, np.asarray(v, dtype=float)) for n, v in ev.items()]
            notes.append(f"events from the {ecfg['label_col']} column: each run of equal labels is one event (onset = "
                         'its first time stamp, duration = its sample count / sampling rate)')
        notes += [f"one epoch per run: the table stacks the epochs and the {ecfg['time_col']} column restarts at each "
                  'epoch; time as stated in that column (epochs are separate segments; the gaps between them are not '
                  'in the release)']
    elif src == 'label_blocks':
        x, t, chans, stims, notes = _label_epoch(path, ecfg, part)
    elif src == 'row_trials':
        x, t, chans, stims, notes = _row_epoch(path, ecfg, part, companion)
    elif src == 'xlsx_sheets':
        sh = _cached((path, 'xlsx'), lambda: _xlsx_sheets(path, ecfg))
        e = sh[str(part.get('epoch_label'))]
        t, x = e['t'], e['x']
        chans = [Channel(s, d, 0, PROCESSED, k, unit) for k, s, d in e['chans']]
        chans, x = _sort(chans, x)
        mk = ecfg.get('marker')
        if mk and len(t) and t[0] <= float(mk['time']) <= t[-1]:
            stims.append(Stim(str(mk['name']), np.asarray([[float(mk['time']), 0.0, 1.0]]), duration_known=False))
        notes += ['one sheet (one trial) per run; time as stated in the sheet time column, relative to the task '
                  'marker (epochs are separate segments; the gaps between them are not in the release)',
                  'source/detector of each column as stated by the release (column header)']
        if e.get('n_other'):
            notes.append(f"columns of other marker conditions than {ecfg.get('cond_value')} are not converted "
                         '(the release readme names these columns as the data)')
    else:
        raise ValueError(f'unknown epochs source {src!r}')
    if not len(chans):
        raise ValueError('epoch without channels')
    rec = Recording(np.asarray(x, dtype=float), np.asarray(t, dtype=float), chans, [],
                    max(c.source for c in chans), max(c.detector for c in chans), stims=stims,
                    source_format='epochs:' + src)
    rec.notes += notes
    rec.meta['_forbidden'] = []
    return rec
