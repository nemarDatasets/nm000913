"""Generic reader for fNIRS signal tables (CSV/TSV/TXT, XLSX, MATLAB arrays) driven by a per-dataset config.

Config block `table` (all keys from inspection of the release; nothing defaulted silently):
  kind          csv | xlsx | mat
  sep           column separator for csv (default: sniffed among , ; tab space)
  skiprows      rows to skip before the header (csv/xlsx), default 0
  header        True when the first (non-skipped) row holds column names (default True)
  sheet         xlsx sheet name or index (default 0)
  mat_var       MATLAB variable holding the (time x channel) array; 'a.b' walks struct fields; a 3-D
                (time x channel x kind) array is flattened per channel (col 3k+j = kind j of channel k+1)
  transpose     True when the array is channel x time
  time_col      column name/index of the time vector in seconds, or null
  time_scale    factor to convert time_col to seconds (e.g. 0.001 for ms), default 1
  fs            sampling rate in Hz when there is no time column (with fs_source: where it is stated)
  columns       regex selecting signal columns by name (csv/xlsx) or list of 0-based indices
  kind_map      {"HbO": regex, "HbR": regex, "HbT": regex, "raw:<wavelength>": regex} -> channel data type by column name;
                a single key applies to every selected column
  channel_regex regex with one group = channel number in the column name (default: order of appearance per kind)
  pair_regex    regex with two groups = source, detector in the column name (optional)
  unit          unit stated by the source for the signal values (else n/a), unit_source: where it is stated
  marker_col    column with event codes (non-zero rows become events, trial_type = code), optional
  pairs         explicit [source, detector] per selected signal column, in column order (the release states the
                transmitter-receiver pair of each column, e.g. T1-R1 ... T8-R2); pairs_source: where it is stated
  time_format   strptime format of a clock-time time_col (e.g. '%Y-%m-%d %H:%M:%S.%f'): parsed, first sample
                subtracted; the clock values themselves are never written
  keep_filled_rows  True: keep only rows whose signal columns are all filled (merged multi-stream exports where
                other streams' rows leave the fNIRS columns empty, e.g. iMotions)
  marker_text_col  column with text event codes (non-empty cells become events, trial_type = text)
  regular_time_from_frame  {"frame_col": index/name of a sample counter column, "fs": stated rate in Hz,
                "fs_source": where the rate is stated}: time = t0 + (frame - frame0) / fs, t0 = first time_col value.
                Only when the counter rises by exactly 1 at every row (else ValueError, nothing guessed). The source
                stamps of time_col are kept in SNIRF aux1 (name 'source_time_col_s', unit s) on the new time vector.
                For streamed stamps that bunch (LSL), where the mean of 1/period read by MNE is far from the rate
  header_comment  lines starting with this prefix before the column-name row are skipped (variable-length
                metadata block, e.g. '#' in iMotions exports)
  drop_truncated_last_row  True: a last csv row with fewer fields than the first data row (the file ends mid-row, e.g.
                a deposit cut inside the final sample) is dropped and noted; otherwise its partial cells would be read
                (a cut '0.123' can read as '0.') and the missing cells written as NaN
The source/detector indices of a table without a probe layout are the channel numbers (S<k>_D<k>); README says so.
"""
from __future__ import annotations

import csv
import io
import re

import numpy as np

from .model import CW_AMPLITUDE, PROCESSED, Channel, Recording, Stim


def _regular_time_from_frame(t_src, frame, fs):
    """Regular time vector t0 + (frame - frame0) / fs; ValueError unless the counter is finite, integer and rises by
    exactly 1 per row (a gap or repeat means the stated rate does not give the sample times)."""
    fr = np.asarray(frame, dtype=float)
    if fs <= 0 or not np.isfinite(fs):
        raise ValueError(f'regular_time_from_frame: fs {fs!r} is not a positive rate')
    if not np.all(np.isfinite(fr)) or np.any(fr != np.round(fr)):
        raise ValueError('regular_time_from_frame: frame counter has missing or non-integer values')
    d = np.diff(fr)
    if d.size and not np.all(d == 1):
        bad = int(np.sum(d != 1))
        raise ValueError(f'regular_time_from_frame: frame counter is not gap-free ({bad} step(s) other than +1)')
    t = float(t_src[0]) + (fr - fr[0]) / fs
    dev = np.abs(np.asarray(t_src, dtype=float) - t)
    # per-recording numbers stay out of rec.notes (the README de-duplicates identical notes across recordings)
    stats = {'max_abs_dev_s': float(dev.max()), 'median_abs_dev_s': float(np.median(dev)),
             'last_dev_s': float(t_src[-1] - t[-1])}
    return t, stats


def _regular_time_from_step(t_src, sig_digits):
    """Regular time vector t0 + k * (t1 - t0) for a time column printed with `sig_digits` significant digits (e.g. MATLAB
    %g: 0.036, ..., 197.6, 197.64). ValueError unless every source value equals the regular time rounded to that
    precision (half a unit of the last printed digit), i.e. the column is a rounded regular clock."""
    t_src = np.asarray(t_src, dtype=float)
    if t_src.size < 2:
        raise ValueError('regular_time_from_step: fewer than 2 samples')
    dt = float(t_src[1] - t_src[0])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f'regular_time_from_step: first step {dt!r} is not positive')
    t = float(t_src[0]) + np.arange(t_src.size) * dt
    a = np.abs(t)
    mag = np.where(a > 0, np.floor(np.log10(np.where(a > 0, a, 1.0))), 0.0)
    tol = 0.5 * 10.0 ** (mag - (int(sig_digits) - 1)) * (1 + 1e-6) + 1e-12
    dev = np.abs(t_src - t)
    bad = int(np.sum(dev > tol))
    if bad:
        raise ValueError(f'regular_time_from_step: {bad} time value(s) differ from t0 + k * {dt:g} by more than the '
                         f'rounding of {sig_digits} significant digits (max {float(dev.max()):.3g} s)')
    stats = {'step_s': dt, 'max_abs_dev_s': float(dev.max()), 'sig_digits': int(sig_digits)}
    return t, stats


def _sniff(text):
    head = text[:20000]
    best, nb = ',', 0
    for s in (',', ';', '\t', ' '):
        n = min((len(l.split(s)) for l in head.splitlines()[1:6] if l.strip()), default=0)
        if n > nb:
            best, nb = s, n
    return best


def _read_csv_filled(path, cfg):
    """Streaming read of a large merged multi-stream csv ('#' header block, sep given): only rows whose selected
    signal columns are all filled are kept (keeps memory to the fNIRS rows, ~1 % of a 2 M-row iMotions export)."""
    pre = cfg.get('header_comment', '#')
    sep = cfg.get('sep') or ','
    with open(path, encoding='utf-8-sig', errors='replace', newline='') as f:
        for line in f:
            if line.strip() and not line.startswith(pre):
                break
        names = [x.strip() for x in next(csv.reader([line], delimiter=sep))]
        colsel = cfg.get('columns')
        sig = [int(i) for i in colsel] if isinstance(colsel, list) else \
            [i for i, n in enumerate(names) if re.search(colsel or '.', n)]
        body = []
        for r in csv.reader(f, delimiter=sep):
            if len(r) > max(sig) and all(r[i].strip() for i in sig):
                body.append(r)
    return names, body


def _streamed(cfg):
    return cfg.get('kind') == 'csv' and bool(cfg.get('keep_filled_rows') and cfg.get('header_comment') and cfg.get('sep'))


def source_row_count(path, cfg):
    """Independent sample count for streamed merged csv tables (keep_filled_rows + header_comment + sep), else None.

    A second pass over the source text that does not use the reader's row filter (every signal cell non-empty): it
    counts the data rows after the column-name row whose time_col cell (first column when no time_col) parses as a
    number. In an iMotions export the NIRS 'Frame' cell is filled only on the NIRS rows, so this count is the number
    of NIRS samples in the source; the gate fails when it differs from n_times of the written SNIRF (review P1-2,
    osf_m47wh: a reader that drops rows would otherwise pass a round trip that compares the reader with itself)."""
    if not _streamed(cfg):
        return None
    pre = cfg.get('header_comment', '#')
    sep = cfg.get('sep') or ','
    with open(path, encoding='utf-8-sig', errors='replace', newline='') as f:
        head = None
        for line in f:
            if line.strip() and not line.startswith(pre):
                head = line
                break
        if head is None:
            return 0
        names = [x.strip() for x in next(csv.reader([head], delimiter=sep))]
        tcol = cfg.get('time_col')
        ci = tcol if isinstance(tcol, int) else (names.index(tcol) if tcol is not None else 0)
        n = 0
        for r in csv.reader(f, delimiter=sep):
            if len(r) > ci:
                try:
                    float(r[ci])
                except ValueError:
                    continue
                n += 1
    return n


def _read_csv(path, cfg):
    if cfg.get('keep_filled_rows') and cfg.get('header_comment') and cfg.get('sep'):
        return _read_csv_filled(path, cfg)
    with open(path, 'rb') as f_:
        raw = f_.read().decode('utf-8-sig', errors='replace')
    lines = raw.splitlines()
    if cfg.get('header_regex'):
        # the header block before the column-name row varies between files of one release (an optional SNR row in
        # NIRSIT exports, mendeley_4p7952v4vc): start at the first line matching the regex (skiprows is ignored)
        rx = re.compile(cfg['header_regex'])
        hit = next((i for i, l in enumerate(lines) if rx.search(l)), None)
        if hit is None:
            raise ValueError(f"no line matches header_regex {cfg['header_regex']!r}")
        lines = lines[hit:]
    elif cfg.get('header_comment'):
        pre = cfg['header_comment']
        hit = next((i for i, l in enumerate(lines) if l.strip() and not l.startswith(pre)), None)
        lines = lines[hit:] if hit is not None else []
    else:
        lines = lines[int(cfg.get('skiprows', 0)):]
    sep = cfg.get('sep') or _sniff('\n'.join(lines))
    if sep == ' ':
        rows = [l.split() for l in lines if l.strip()]
    else:
        rows = [r for r in csv.reader(io.StringIO('\n'.join(lines)), delimiter=sep) if any(x.strip() for x in r)]
    if cfg.get('header', True):
        names, body = [x.strip() for x in rows[0]], rows[1:]
    else:
        body = rows
        names = [f'col{i}' for i in range(len(rows[0]))]
    return names, body


def _read_xlsx(path, cfg):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sh = cfg.get('sheet', 0)
    ws = wb[wb.sheetnames[sh]] if isinstance(sh, int) else wb[sh]
    rows = [list(r) for r in ws.iter_rows(values_only=True)][int(cfg.get('skiprows', 0)):]
    rows = [r for r in rows if any(v is not None and str(v).strip() for v in r)]
    if cfg.get('header', True):
        names, body = [str(x).strip() if x is not None else '' for x in rows[0]], rows[1:]
    else:
        body = rows
        names = [f'col{i}' for i in range(len(rows[0]))]
    return names, [['' if v is None else v for v in r] for r in body]


def _num(body, ncol, cols=None):
    """Numeric matrix of the table body; only the columns in `cols` (all when None) are parsed, the rest stay NaN
    (merged multi-stream exports have ~100 columns x 2 M rows of which a few dozen are used)."""
    a = np.full((len(body), ncol), np.nan)
    for i, r in enumerate(body):
        for j in (range(min(ncol, len(r))) if cols is None else [c for c in cols if c < len(r)]):
            v = r[j]
            if isinstance(v, (int, float)):
                a[i, j] = float(v)
            else:
                s = str(v).strip()
                if s and s.lower() not in ('nan', 'n/a', 'na'):
                    try:
                        a[i, j] = float(s.replace(',', '.') if s.count(',') == 1 and '.' not in s else s)
                    except ValueError:
                        pass
    return a


def _mat_array(path, var, transpose):
    from .readers import _load_mat
    m, _ = _load_mat(path)
    o = m
    for part in var.split('.'):
        o = o[part] if isinstance(o, dict) else getattr(o, part)
    a = np.asarray(o, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim == 3:
        # (time x channel x kind), e.g. a Shimadzu-export y(:,:,1..3) = HbO/HbR/HbT: flattened per channel in C order
        # (col 3k = kind 1 of channel k+1, 3k+1 kind 2, ...), so the kinds of one channel stay adjacent
        a = a.reshape(a.shape[0], -1)
    return a.T if transpose else a


def read_table(path, cfg) -> Recording:
    k = cfg['kind']
    body = None
    if k == 'mat':
        a = _mat_array(path, cfg['mat_var'], cfg.get('transpose', False))
        names = [f'col{i}' for i in range(a.shape[1])]
    else:
        names, body = (_read_csv if k == 'csv' else _read_xlsx)(path, cfg)
        a = None
    trunc_note = None
    if body is not None and cfg.get('drop_truncated_last_row') and len(body) > 1 and len(body[-1]) < len(body[0]):
        trunc_note = (f'the last table row has {len(body[-1])} of {len(body[0])} fields (the source file ends inside '
                      'that row); it is not converted')
        body = body[:-1]
    # signal columns
    colsel = cfg.get('columns')
    if isinstance(colsel, list):
        idx = [int(i) for i in colsel]
    else:
        rx = re.compile(colsel or r'.')
        idx = [i for i, n in enumerate(names) if rx.search(n)]
    tcol = cfg.get('time_col')
    if tcol is not None:
        ti = tcol if isinstance(tcol, int) else names.index(tcol)
        idx = [i for i in idx if i != ti]
    mcol = cfg.get('marker_col')
    mi = None
    if mcol is not None:
        mi = mcol if isinstance(mcol, int) else names.index(mcol)
        idx = [i for i in idx if i != mi]
    xcol = cfg.get('marker_text_col')
    xi = None
    if xcol is not None:
        xi = xcol if isinstance(xcol, int) else names.index(xcol)
        idx = [i for i in idx if i != xi]
    if not idx:
        raise ValueError('no signal columns selected')
    rtf = cfg.get('regular_time_from_frame')
    fi = None
    if rtf:
        if tcol is None:
            raise ValueError('regular_time_from_frame needs time_col (t0 and the kept source stamps)')
        fc = rtf['frame_col']
        fi = fc if isinstance(fc, int) else names.index(fc)
        idx = [i for i in idx if i != fi]
    if a is None:
        a = _num(body, len(names), sorted(set(idx) | {c for c in (ti if tcol is not None else None, mi, fi)
                                                       if c is not None}))
    if tcol is not None and cfg.get('time_format'):
        import datetime as _dt
        fmt = cfg['time_format']
        tv = np.full(len(body), np.nan)
        for r_i, r in enumerate(body):
            s = str(r[ti]).strip() if ti < len(r) else ''
            if s:
                tv[r_i] = _dt.datetime.strptime(s, fmt).timestamp() if isinstance(r[ti], str) or not \
                    isinstance(r[ti], _dt.datetime) else r[ti].timestamp()
        a[:, ti] = tv - np.nanmin(tv) if np.isfinite(tv).any() else tv
    texts = [str(r[xi]).strip() if xi is not None and xi < len(r) else '' for r in body] if body is not None and \
        xi is not None else None
    streamed = _streamed(cfg)
    if cfg.get('keep_filled_rows'):
        # rows of the other streams have the fNIRS columns empty. The streaming csv reader already chose the fNIRS rows
        # by text (every signal cell non-empty), so no numeric filter applies there; otherwise drop only rows where no
        # signal cell is a number. A 'nan' cell of an fNIRS row stays NaN: dropping rows where ANY channel is NaN lost
        # up to 86 % of a recording when one source-detector pair was 'nan' (osf_m47wh sub-235).
        keep = np.ones(a.shape[0], dtype=bool) if streamed else np.any(np.isfinite(a[:, idx]), axis=1)
        a = a[keep]
        if texts is not None:
            texts = [s for s, k_ in zip(texts, keep) if k_]
        if not a.shape[0]:
            raise ValueError('zero-size recording: no row has the fNIRS signal columns filled')
    # rows: drop trailing rows that are entirely empty in the signal columns (not for streamed fNIRS rows, which are
    # all real samples even when every cell reads 'nan')
    keep = ~np.all(np.isnan(a[:, idx]), axis=1)
    last = a.shape[0] if streamed else (int(np.flatnonzero(keep)[-1]) + 1 if keep.any() else 0)
    a = a[:last]
    if texts is not None:
        texts = texts[:last]
    if tcol is not None:
        t = a[:, ti] * float(cfg.get('time_scale', 1.0))
        if np.isnan(t).any():
            raise ValueError('time column has missing values')
        if cfg.get('time_format') or cfg.get('keep_filled_rows'):
            t = t - t[0]
        if rtf:
            t_src = t
            t, rtf_stats = _regular_time_from_frame(t_src, a[:, fi], float(rtf['fs']))
        rts = cfg.get('regular_time_from_step')
        if rts and not rtf:
            t_src = t
            t, rts_stats = _regular_time_from_step(t_src, int(rts.get('sig_digits', 5)))
    else:
        fs = float(cfg['fs'])
        t = np.arange(a.shape[0]) / fs
    x = a[:, idx]
    kmap = cfg.get('kind_map') or {'raw:0': '.'}
    kinds = []
    for i in idx:
        nm = names[i]
        hits = [key for key, rxs in kmap.items() if re.search(rxs, nm)] if len(kmap) > 1 else list(kmap)
        if len(hits) != 1:
            raise ValueError(f'column {i} matches {len(hits)} kinds')
        kinds.append(hits[0])
    crx = re.compile(cfg['channel_regex']) if cfg.get('channel_regex') else None
    prx = re.compile(cfg['pair_regex']) if cfg.get('pair_regex') else None
    counters = {}
    chans = []
    wl = sorted({float(kd.split(':')[1]) for kd in kinds if kd.startswith('raw:') and kd != 'raw:0'})
    plist = cfg.get('pairs')
    if plist is not None and len(plist) != len(idx):
        raise ValueError(f'pairs lists {len(plist)} columns, {len(idx)} signal columns selected')
    for j_, (i, kd) in enumerate(zip(idx, kinds)):
        nm = names[i]
        if plist is not None:
            s, d = int(plist[j_][0]), int(plist[j_][1])
        elif prx:
            m = prx.search(nm)
            if not m:
                raise ValueError(f'pair_regex does not match column {i}')
            s, d = int(m.group(1)), int(m.group(2))
        else:
            if crx:
                m = crx.search(nm)
                if not m:
                    raise ValueError(f'channel_regex does not match column {i}')
                ch = int(m.group(1))
            else:
                counters[kd] = counters.get(kd, 0) + 1
                ch = counters[kd]
            s = d = ch
        if kd.startswith('raw:'):
            w = float(kd.split(':')[1])
            chans.append(Channel(s, d, wl.index(w) + 1 if w else 0, CW_AMPLITUDE, '', cfg.get('unit', '')))
        else:
            chans.append(Channel(s, d, 0, PROCESSED, kd, cfg.get('unit', '')))
    stims = []
    if mi is not None:
        codes = a[:, mi]
        on = np.flatnonzero(np.nan_to_num(codes) != 0)
        for c in sorted(set(codes[on].tolist())):
            sel = on[codes[on] == c]
            stims.append(Stim(str(int(c)) if float(c).is_integer() else str(c),
                              np.column_stack([t[sel], np.zeros(len(sel)), np.ones(len(sel))]), duration_known=False))
    if texts is not None:
        for c in sorted({s for s in texts if s and s.lower() not in ('nan', 'none')}):
            sel = np.array([i for i, s in enumerate(texts) if s == c], dtype=int)
            stims.append(Stim(c, np.column_stack([t[sel], np.zeros(len(sel)), np.ones(len(sel))]), duration_known=False))
    ns = max(c.source for c in chans)
    nd = max(c.detector for c in chans)
    rec = Recording(x, t, chans, wl or [], ns, nd, stims=stims, source_format='table:' + k)
    if trunc_note:
        rec.notes.append(trunc_note)
    rec.notes.append(f"source/detector of each column as stated by the release ({cfg.get('pairs_source', 'dataset config')})"
                     if plist is not None else
                     'signal table without a probe layout: source/detector indices are the table channel numbers'
                     if not prx else 'source/detector indices from the column names')
    if rtf:
        rec.aux.append(('source_time_col_s', t_src, 's'))
        rec.meta['_regular_time_from_frame'] = rtf_stats
        rec.notes.append(f"time = first value of time column {tcol!r} + (frame - first frame) / {rtf['fs']} Hz from the sample counter "
                         f"column {rtf['frame_col']!r} ({rtf.get('fs_source', 'fs source not given')}), applied only "
                         "when the counter rises by exactly 1 at every sample; the source time stamps are kept in SNIRF "
                         "aux1 'source_time_col_s' (s)")
    if tcol is not None and cfg.get('regular_time_from_step') and not rtf:
        rec.aux.append(('source_time_col_s', t_src, 's'))
        rec.meta['_regular_time_from_step'] = rts_stats
        rec.notes.append(f"time = first value of time column {tcol!r} + sample index x its first step: the column is printed "
                         f"with {rts_stats['sig_digits']} significant digits and every value equals that regular time "
                         "rounded (checked per file); the source values are kept in SNIRF aux1 'source_time_col_s' (s)")
    if tcol is None:
        rec.notes.append(f"time = sample index / {cfg['fs']} Hz ({cfg.get('fs_source', 'fs source not given')})")
    elif cfg.get('time_format'):
        rec.notes.append(f"time from the clock-time column {tcol!r} relative to the first sample (clock values not written)")
    if cfg.get('keep_filled_rows'):
        rec.notes.append('merged multi-stream export: only rows with the fNIRS signal columns filled are kept '
                         '(rows of other streams dropped); time relative to the first kept row')
        nn = int(np.isnan(x).any(axis=0).sum())
        if nn:
            rec.notes.append(f'{nn} channel(s) hold NaN samples in the source (cells empty or "nan"); kept as NaN')
        if tcol is not None and len(t) > 2:
            d = np.diff(t)
            gaps = int(np.sum(d > 1.5 * np.median(d)))
            if gaps:
                rec.notes.append(f'time vector from {tcol!r} has {gaps} gap(s) longer than 1.5 sample intervals '
                                 f'({float(np.sum(d[d > 1.5 * np.median(d)])):.3f} s in total): source frames missing')
    return rec
