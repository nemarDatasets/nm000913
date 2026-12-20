"""NIRS-toolbox (Huppert, Brain AnalyzIR) .mat files, per-object reader `nirstoolbox_mat` (config block `nirstoolbox`): arrays of
nirs.core.Data MCOS objects, one planned recording per object with labels read from each object (see also
readers_nirstoolbox, reader `nirstoolbox` / block `ntb`, which selects elements by a description regex).

scipy.io cannot read MATLAB class objects (MCOS); the file is read with mat-io (`matio.load_from_mat`, PyPI mat-io). The
mat-io install dir is found from the environment variable FNIRS_MATIO_PATH (a `pip install --target` dir) or the goal300
lane dir below; mat-io is imported only when a file is read.

nirs.core.Data properties used: data [time x channel], time [time x 1] (s), probe.link (table source / detector / type;
type = wavelength in nm for raw or optical-density data, 'hbo' / 'hbr' / 'hbt' for hemoglobin), probe.optodes or
probe.optodes_registered (table Name 'Source-0001' / 'Detector-0001', X, Y, Z, Type, Units), stimulus (Dictionary name ->
nirs.design.StimulusEvents with onset / dur / amp, s), demographics (Dictionary). description (the author's local source
path) and MeasurementDate / MeasurementTime are never carried.

Config block `nirstoolbox` (dataset config):
  var            name of the top-level variable holding the nirs.core.Data array (one planned recording per element)
  wavelength_kind  'amplitude' (raw CW intensity, dataType 1) or 'od' (optical density); required when the link types
                 are wavelengths. The data are never converted.
  hb_unit        SNIRF dataUnit of hemoglobin channels ('' = not stated; facts.hb_unit can set it instead)
  positions      'optodes' | 'optodes_registered' | 'none' (default 'none'); flat layouts (all Z equal) are written as 2-D
  labels         {name: {"from": "demographics.<key>" | "file" | "description_basename" | "description" (the whole
                 description text; needs a regex, only the match is used), "regex": optional (group 1 or
                 the whole match), "normalize": "alnum_upper" (optional), "map": {text: label} (optional),
                 "prefix": text (optional)}}: per-object labels for the entity templates (planning)
  entities       {"sub": "{sub}", "ses": ..., "task": ..., "run": ...} templates over the labels ({obj} = 1-based index)
  participant    {column: label name}: participants.tsv values from the labels (e.g. group)
  run_on_duplicate  true: objects with the same sub/ses/task/acq get run 1..k (object order)
  skip_objects   [1-based object numbers] not converted (evidence in the dataset config, e.g. an exact duplicate)
  durations      'as_stored' (default) | 'unknown': the stored stimulus durations are placeholders (e.g. the toolbox
                 default 0.1 s for trigger onsets) -> events.tsv duration n/a
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

from .model import CW_AMPLITUDE, PROCESSED, Channel, Recording, Stim

MATIO_DIRS = [os.environ.get('FNIRS_MATIO_PATH', ''),
              '<workspace>']
_CACHE: dict = {}
HB = {'hbo': 'HbO', 'hbr': 'HbR', 'hbt': 'HbT'}


def _matio():
    for d in MATIO_DIRS:
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    import matio   # noqa: PLC0415  (mat-io, PyPI)
    return matio


def load(path):
    """Top-level variables of one file (cached: one release file is parsed once for all its objects)."""
    if path not in _CACHE:
        _CACHE.clear()
        _CACHE[path] = _matio().load_from_mat(path)
    return _CACHE[path]


def objects(path, var):
    m = load(path)
    if var not in m:
        raise ValueError(f'nirstoolbox: variable {var!r} not in the file (has {sorted(k for k in m if not k.startswith("__"))})')
    v = m[var]
    objs = list(np.asarray(v, dtype=object).ravel()) if isinstance(v, np.ndarray) else [v]
    for o in objs:
        if getattr(o, 'classname', '') != 'nirs.core.Data':
            raise ValueError(f'nirstoolbox: {var} holds {getattr(o, "classname", type(o).__name__)}, not nirs.core.Data')
    return objs


def _txt(x):
    """MATLAB char / cell text -> str."""
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return ''
        if x.dtype == object:
            return ' '.join(_txt(v) for v in x.ravel())
        return ' '.join(str(v) for v in x.ravel())
    return str(x)


def dictionary(o):
    """nirs Dictionary (MCOS) -> list of (key text, value) in stored order."""
    p = o.properties
    ks = p['keys'].ravel() if np.size(p['keys']) else []
    vs = p['values'].ravel() if np.size(p['values']) else []
    return [(_txt(k), v) for k, v in zip(ks, vs)]


def _label(o, path, spec):
    src = spec['from']
    if src == 'file':
        txt = os.path.basename(path)
    elif src == 'description':
        if not spec.get('regex'):
            raise ValueError('nirstoolbox: label source description needs a regex (only the match is used)')
        txt = _txt(o.properties.get('description', ''))
    elif src == 'description_basename':
        txt = re.split(r'[\\/]', _txt(o.properties.get('description', '')).rstrip('\\/'))[-1]
    elif src.startswith('demographics.'):
        d = dict(dictionary(o.properties['demographics']))
        key = src.split('.', 1)[1]
        if key not in d:
            raise ValueError(f'nirstoolbox: demographics has no {key!r} ({sorted(d)})')
        txt = _txt(d[key])
    else:
        raise ValueError(f'nirstoolbox: unknown label source {src!r}')
    if spec.get('regex'):
        m = re.search(spec['regex'], txt)
        if not m:
            raise ValueError(f'nirstoolbox: label regex {spec["regex"]!r} does not match a {src} value')
        txt = m.group(1) if m.groups() else m.group(0)
    if spec.get('normalize') == 'alnum_upper':
        txt = re.sub(r'[^A-Za-z0-9]', '', txt).upper()
    if spec.get('map') is not None:
        if txt not in spec['map']:
            raise ValueError(f'nirstoolbox: label value not in the config map ({src})')
        txt = spec['map'][txt]
    return str(spec.get('prefix', '')) + str(txt)


def expand_parts(paths, ncfg):
    """One part dict per nirs.core.Data object of each file: {'obj': 0-based index, <label>: text}. With run_on_duplicate,
    objects sharing every entity label get 'run' 1..k in object order. skip_objects (optional, 1-based object numbers,
    config evidence required, e.g. an exact duplicate of another object) are not planned."""
    skip = {int(k) for k in (ncfg.get('skip_objects') or [])}
    out = []
    for p in paths:
        objs = objects(p, ncfg['var'])
        parts = []
        for i, o in enumerate(objs):
            if i + 1 in skip:
                continue
            d = {'obj': i}
            for name, spec in (ncfg.get('labels') or {}).items():
                d[name] = _label(o, p, spec)
            parts.append(d)
        out.append(parts)
    if ncfg.get('run_on_duplicate'):
        ents = ncfg.get('entities') or {}
        seen = {}
        for parts in out:
            for d in parts:
                pv = {k: (v + 1 if isinstance(v, int) else v) for k, v in d.items()}
                key = tuple(str(t).format(**pv) for k, t in sorted(ents.items()) if k != 'run')
                seen.setdefault(key, []).append(d)
        for key, ds in seen.items():
            for k, d in enumerate(ds, 1):
                d['run'] = str(k) if len(ds) > 1 else ''
    return out


def _positions(pr, which, n_src, n_det):
    """(source_pos, detector_pos, dim, unit) from a probe optode table, or Nones."""
    if which in (None, '', 'none'):
        return None, None, 0, ''
    if which not in pr.properties:
        raise ValueError(f'nirstoolbox: probe has no {which}')
    t = pr.properties[which]
    names = [_txt(x) for x in t['Name']]
    types = [_txt(x) for x in t['Type']]
    units = sorted({_txt(x) for x, ty in zip(t['Units'], types) if ty in ('Source', 'Detector')})
    if len(units) != 1:
        raise ValueError(f'nirstoolbox: optode units {units}')
    xyz = np.column_stack([np.asarray(t[c], dtype=float) for c in ('X', 'Y', 'Z')])
    sp, dp = np.full((n_src, 3), np.nan), np.full((n_det, 3), np.nan)
    for nm, ty, row in zip(names, types, xyz):
        m = re.fullmatch(r'(Source|Detector)-0*(\d+)', nm)
        if ty not in ('Source', 'Detector') or not m:
            continue
        k = int(m.group(2)) - 1
        tgt = sp if m.group(1) == 'Source' else dp
        if k < len(tgt):
            tgt[k] = row
    if np.isnan(sp).any() or np.isnan(dp).any():
        raise ValueError('nirstoolbox: an optode used by the link table has no position')
    allz = np.concatenate([sp[:, 2], dp[:, 2]])
    if np.allclose(allz, allz[0]):
        return sp[:, :2], dp[:, :2], 2, units[0]
    return sp, dp, 3, units[0]


def to_recording(o, ncfg, path=''):
    """One nirs.core.Data object -> Recording (values unchanged)."""
    p = o.properties
    x = np.asarray(p['data'])
    if np.iscomplexobj(x):
        raise ValueError('nirstoolbox: complex data')
    x = np.asarray(x, dtype=float)
    t = np.asarray(p['time'], dtype=float).ravel()
    pr = p['probe']
    lk = pr.properties['link']
    srcs = [int(v) for v in np.asarray(lk['source'], dtype=float)]
    dets = [int(v) for v in np.asarray(lk['detector'], dtype=float)]
    types = [_txt(v).strip() for v in lk['type']]
    if x.ndim != 2 or x.shape[1] != len(types):
        raise ValueError(f'nirstoolbox: data {x.shape} vs {len(types)} link rows')
    notes = []
    hb = [ty.lower() in HB for ty in types]
    if all(hb):
        unit = ncfg.get('hb_unit', '')
        chans = [Channel(s, d, 0, PROCESSED, HB[ty.lower()], unit) for s, d, ty in zip(srcs, dets, types)]
        wls = []
        notes.append('hemoglobin channels as released by the NIRS toolbox (link types hbo / hbr)')
    elif not any(hb):
        try:
            nm = [float(ty) for ty in types]
        except ValueError:
            raise ValueError(f'nirstoolbox: link types {sorted(set(types))} are neither wavelengths nor hbo/hbr')
        wls = sorted(set(nm))
        kind = ncfg.get('wavelength_kind')
        if kind == 'amplitude':
            chans = [Channel(s, d, wls.index(w) + 1) for s, d, w in zip(srcs, dets, nm)]
        elif kind == 'od':
            chans = [Channel(s, d, wls.index(w) + 1, PROCESSED, 'dOD') for s, d, w in zip(srcs, dets, nm)]
        else:
            raise ValueError('nirstoolbox: wavelength link types need config wavelength_kind (amplitude | od)')
        notes.append(f'wavelength channels (link types {wls} nm) as released by the NIRS toolbox')
    else:
        raise ValueError('nirstoolbox: mixed hemoglobin and wavelength link types')
    n_src = max(max(srcs), 1)
    n_det = max(max(dets), 1)
    sp, dp, dim, lu = _positions(pr, ncfg.get('positions'), n_src, n_det)
    dur_mode = ncfg.get('durations', 'as_stored')
    if dur_mode not in ('as_stored', 'unknown'):
        raise ValueError(f'nirstoolbox: durations {dur_mode!r} (as_stored | unknown)')
    stims = []
    for name, ev in dictionary(p['stimulus']):
        ep = ev.properties
        on = np.asarray(ep.get('onset', []), dtype=float).ravel()
        if not on.size:
            continue
        du = np.asarray(ep.get('dur', []), dtype=float).ravel()
        am = np.asarray(ep.get('amp', []), dtype=float).ravel()
        du = du if du.size == on.size else np.zeros_like(on)
        am = am if am.size == on.size else np.ones_like(on)
        stims.append(Stim(_txt(ep.get('name', name)) or name, np.column_stack([on, du, am]),
                          duration_known=dur_mode == 'as_stored'))
    rec = Recording(x, t, chans, wls, n_src, n_det, source_pos=sp, detector_pos=dp, pos_dim=dim, length_unit=lu,
                    stims=stims, source_format='nirstoolbox_mat')
    if dim == 2:
        notes.append(f'optode positions from the NIRS toolbox probe ({ncfg.get("positions")}) are a flat 2-D layout '
                     '(all Z equal): written as SNIRF sourcePos2D / detectorPos2D')
    elif dim == 3:
        notes.append(f'optode positions from the NIRS toolbox probe ({ncfg.get("positions")}), unit as stated ({lu})')
    rec.notes += notes
    rec.meta['_forbidden'] = []
    return rec


def read_nirstoolbox(path, ncfg, part):
    o = objects(path, ncfg['var'])[int(part['obj'])]
    rec = to_recording(o, ncfg, path)
    pc = ncfg.get('participant') or {}
    if pc:
        rec.meta['_participant'] = {col: str(part[lab]) for col, lab in pc.items()}
    return rec
