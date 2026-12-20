"""fNIR Devices COBI Studio (Modern) text recordings into the Recording model (no COBI/fNIRSoft software).

Layout read from the files themselves (5 Nov 2026, goal300 convert lane, zenodo:20942414; release README: ".nir file
contains the raw light intensity data that were recorded by COBI Studio Modern ... tab-separated ... the first column
showing the relative time in seconds ... Every three columns after the first column represent the light intensity
values for one optode in the order of 730nm light, Ambient light, and 850nm light"):

* ``<stem>_Dev<d>_P<p>_Sub<x>.nir``: header lines (``COBI Studio Modern Light Data File``, ``Start Time:``,
  ``SubjectID:\t<code>\tData Source:\tDevice 1, Model 2000S Imager, Port 1, HD, 18 optodes``, ``Start Code:``,
  ``Freq Code:``, ``Current:``, ``Gains:``, ``Other:``), then rows ``time  (730 ambient 850) x n_optodes  counter``;
  status rows ``-2  Baseline Started`` / ``-3  Baseline values`` (followed by ONE row of baseline means that starts
  with 0 and is not a sample) / ``-4  Baseline end`` / ``-1  Device Stopped``.
  The last column is a sample counter that rises by 100 per 0.1 s sample (ms); the time column jitters by a few ms
  around it (and by up to ~0.1 s at the baseline end).
* ``<stem>_Mark<k>.mrk``: header lines, then rows ``time  value  1`` (same time origin: equal ``Start Code``).

Time: the sample index is taken from the counter (round((counter - counter0) / step), step = median counter step);
time = t_first + index * period (period = median time step rounded to 1 ms). Missing samples (a counter jump of
several steps) are filled with NaN rows so the time vector is regular; the release time column is kept in SNIRF aux
``source_time`` (NaN on filled rows).
Channels: optode k -> S<k>_D<k> (the probe geometry is not in the release), one raw CW amplitude channel per
wavelength (730 / 850 nm from the README); the ambient column of each optode goes to SNIRF aux ``ambient_optode<k>``.
Events: every .mrk row -> trial_type ``Mark<k>_<value>`` (onset = file time, duration unknown); the baseline period
(first sample to the first sample after ``-4 Baseline end``) -> ``baseline``.
"""
from __future__ import annotations

import os
import re

import numpy as np

from .model import CW_AMPLITUDE, Channel, Recording, Stim

WAVELENGTHS = (730.0, 850.0)   # README: "730nm light, Ambient light, and 850nm light"
SOURCE_RX = re.compile(r'Model\s+([^,]+?)\s*,.*?(\d+)\s+optodes', re.I)


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


def parse_nir(text):
    """-> dict(header=[lines], rows=np.ndarray (n, ncols), status=[(code, text, index of the next data row)])."""
    header, rows, status = [], [], []
    skip_next = False
    width = None
    for line in text.splitlines():
        if not line.strip():
            continue
        f = line.rstrip('\r').split('\t')
        t = _num(f[0])
        if t is None:
            if not rows:
                header.append(line.rstrip('\r'))
            continue
        if skip_next:          # baseline-means row after '-3 Baseline values' (starts with 0, not a sample)
            skip_next = False
            continue
        if t < 0 and len(f) <= 3 and float(t).is_integer():
            txt = f[1].strip() if len(f) > 1 else ''
            status.append((int(t), txt, len(rows)))
            if txt.lower().startswith('baseline values'):
                skip_next = True
            continue
        vals = [_num(x) for x in f]
        if any(v is None for v in vals):
            raise ValueError(f'COBI .nir: non-numeric value in data row {len(rows)}')
        if width is None:
            width = len(vals)
        if len(vals) != width:
            raise ValueError(f'COBI .nir: data row {len(rows)} has {len(vals)} columns, expected {width}')
        rows.append(vals)
    if not rows:
        raise ValueError('COBI .nir: no data rows')
    return {'header': header, 'rows': np.asarray(rows, dtype=float), 'status': status}


def parse_mrk(text):
    """-> (header lines, [(time, value)])."""
    header, ev = [], []
    for line in text.splitlines():
        f = line.rstrip('\r').split('\t')
        t = _num(f[0]) if f else None
        if t is None or len(f) < 2 or _num(f[1]) is None:
            if not ev:
                header.append(line.rstrip('\r'))
            continue
        v = _num(f[1])
        ev.append((t, int(v) if float(v).is_integer() else v))
    return header, ev


def _hval(header, key):
    for h in header:
        if h.startswith(key):
            return h.split('\t')[1:] if '\t' in h else [h[len(key):].strip()]
    return []


def read_cobi_nir(paths, names=None) -> Recording:
    """paths: the .nir file and its .mrk files of one recording (local copies); names: {local path: release path}."""
    nm = names or {p: p for p in paths}
    nirs = [p for p in paths if nm[p].lower().endswith('.nir')]
    if len(nirs) != 1:
        raise ValueError(f'COBI recording needs exactly one .nir file, got {len(nirs)}')
    mrks = sorted((p for p in paths if re.search(r'_Mark(\d+)\.mrk$', nm[p], re.I)), key=lambda p: nm[p])
    rest = set(paths) - set(nirs) - set(mrks)
    if rest:
        raise ValueError(f'{len(rest)} grouped files are neither .nir nor _Mark<k>.mrk')
    d = parse_nir(open(nirs[0], encoding='latin-1').read())
    hdr, a = d['header'], d['rows']
    if not hdr or not hdr[0].startswith('COBI Studio'):
        raise ValueError('not a COBI Studio .nir file (first header line)')
    src = ' '.join(_hval(hdr, 'SubjectID:'))
    m = SOURCE_RX.search(src)
    if not m:
        raise ValueError('COBI .nir: no "Model ..., N optodes" in the SubjectID/Data Source line')
    model, nopt = m.group(1).strip(), int(m.group(2))
    if a.shape[1] != 1 + 3 * nopt + 1:
        raise ValueError(f'COBI .nir: {a.shape[1]} columns, expected 1 + 3 x {nopt} optodes + counter')
    t_src, cnt = a[:, 0], a[:, -1]
    dc = np.diff(cnt)
    if np.any(dc <= 0):
        raise ValueError('COBI .nir: sample counter not increasing')
    step = float(np.median(dc))
    k = np.rint((cnt - cnt[0]) / step).astype(int)
    if np.any(np.diff(k) <= 0):
        raise ValueError('COBI .nir: counter gives a repeated sample index')
    dt = np.diff(t_src)
    period = round(float(np.median(dt)), 3)
    if not period > 0:
        raise ValueError('COBI .nir: non-positive median sample period')
    n = int(k[-1]) + 1
    n_fill = n - len(k)
    t = np.round(t_src[0] + np.arange(n) * period, 9)
    x = np.full((n, a.shape[1] - 2), np.nan)
    x[k] = a[:, 1:-1]
    ts = np.full(n, np.nan)
    ts[k] = t_src
    dev = np.abs(t[k] - t_src)
    chans, cols = [], []
    for o in range(nopt):
        for w, col in ((1, 3 * o), (2, 3 * o + 2)):
            chans.append(Channel(source=o + 1, detector=o + 1, wavelength=w, data_type=CW_AMPLITUDE))
            cols.append(x[:, col])
    data = np.column_stack(cols)
    aux = [('source_time', ts, 's')] + [(f'ambient_optode{o + 1}', x[:, 3 * o + 1], '') for o in range(nopt)]
    stims = []
    st = d['status']
    s_start = [i for c, txt, i in st if c == -2]
    s_end = [i for c, txt, i in st if c == -4]
    if s_start and s_end and s_end[0] > s_start[0] and s_end[0] < len(k):
        on, off = t[k[s_start[0]]], t[k[s_end[0]]]
        stims.append(Stim('baseline', np.array([[on, off - on, 1.0]])))
    n_mrk = 0
    for p in mrks:
        mk = re.search(r'_Mark(\d+)\.mrk$', nm[p], re.I).group(1)
        mh, ev = parse_mrk(open(p, encoding='latin-1').read())
        if mh and not mh[0].startswith('COBI Studio'):
            raise ValueError(f'not a COBI Studio marker file: {os.path.basename(nm[p])}')
        sc_m, sc_n = _hval(mh, 'Start Code:')[:1], _hval(hdr, 'Start Code:')[:1]
        if sc_m and sc_n and sc_m != sc_n:
            raise ValueError(f'marker file Start Code {sc_m} differs from the .nir Start Code {sc_n} (other time origin)')
        by = {}
        for tt, v in ev:
            by.setdefault(v, []).append(tt)
        for v, on in sorted(by.items(), key=lambda kv: str(kv[0])):
            on = np.asarray(on, dtype=float)
            stims.append(Stim(f'Mark{mk}_{v}', np.column_stack([on, np.zeros(len(on)), np.ones(len(on))]),
                              duration_known=False))
            n_mrk += len(on)
    r = Recording(data, t, chans, [float(w) for w in WAVELENGTHS], n_sources=nopt, n_detectors=nopt, stims=stims,
                  source_format='cobi_nir', aux=aux)
    r.meta['ManufacturerName'] = 'fNIR Devices'
    r.meta['Model'] = model
    ver = hdr[0].split('\t')[1] if '\t' in hdr[0] else ''
    r.meta['_cobi'] = {'software': hdr[0].split('\t')[0], 'software_version': ver, 'n_optodes': nopt,
                       'n_rows': int(len(k)), 'n_filled': int(n_fill), 'counter_step': step, 'period_s': period,
                       'max_abs_dev_s': float(dev.max()), 'median_abs_dev_s': float(np.median(dev)),
                       'status': [(c, txt) for c, txt, _ in st], 'n_marker_rows': n_mrk,
                       'current': _hval(hdr, 'Current:'), 'gains': _hval(hdr, 'Gains:')}
    # subject codes / experimenter text in the header are never written; listed as forbidden tokens
    r.meta['_forbidden'] = [x for x in _hval(hdr, 'SubjectID:')[:1] if x]
    r.notes.append('COBI Studio Modern .nir (fNIR Devices) text recording: raw light intensity per optode at 730 and '
                   '850 nm written as CW amplitude (detector counts, unit not stated); the ambient-light column of each '
                   'optode is kept as SNIRF aux ambient_optode<k>; source/detector = optode number (probe geometry not '
                   'in the release)')
    r.notes.append(f'time vector rebuilt from the sample counter of the .nir file (one sample per {period:g} s); the '
                   'release time column (a few ms of jitter) is kept as SNIRF aux source_time')
    if n_fill:
        r.notes.append('missing samples: where the .nir sample counter skips samples, those rows are NaN (aux '
                       'source_time NaN) so the time vector stays regular')
    r.notes.append('events: every row of the _Mark1.mrk (keyboard) and _Mark2.mrk (network, robot control panel) '
                   'files -> trial_type Mark<k>_<value>, onset = marker time (same time origin as the .nir), duration '
                   'not stated; the device baseline period (-2 Baseline Started .. -4 Baseline end) -> baseline')
    r.validate()
    return r
