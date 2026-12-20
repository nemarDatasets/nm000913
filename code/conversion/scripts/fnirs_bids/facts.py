"""Dataset config `facts`: acquisition facts that the recording files do not state (wavelengths, Hb unit, sampling
rate, device, channel kinds, layout), each with its provenance.

Config shape::

    "facts": {
      "wavelengths": {"value": [760, 850], "confidence": "device-spec", "source": "<URL or path>",
                      "quote": "<verbatim>", "note": "<optional>"},
      "hb_unit": {"value": "uM", "confidence": "software-convention", ...},
      "sampling_frequency": {"value": 10.0, ...}, "device": {"value": "NIRx NIRSport2", ...}, ...
    }

Confidence classes (lane facts): stated (the release itself), paper (associated paper/supplement),
device-spec (manufacturer specification of the model named by the release or paper), software-convention (documented
export convention of the software that wrote the files), derived-from-data (an unambiguous test on the data).
Facts never change data values: wavelengths fill the probe of hemoglobin-only files, an MNE-readable Hb unit becomes the
SNIRF measurementList dataUnit (mne.io.read_raw_snirf scales it to mol/L), a path-length unit (mM*mm, mM*cm), which
SNIRF/MNE cannot express, is stated in channels.tsv units, the sidecar and the README with the values as released.
"""
from __future__ import annotations

import json
import os
import re

from .model import PROCESSED

CONFIDENCE = ('stated', 'paper', 'device-spec', 'software-convention', 'derived-from-data')
FLAGGED = ('device-spec', 'software-convention', 'derived-from-data')
CONFIDENCE_TEXT = {
    'stated': 'stated by the data release',
    'paper': 'stated by the associated paper',
    'device-spec': 'from the device specification, not the dataset',
    'software-convention': 'from the documented export convention of the software, not the dataset',
    'derived-from-data': 'derived from the data, not stated by the release',
}
# Hb units MNE's SNIRF reader scales to mol/L (mne.io.snirf._snirf._get_dataunit_scaling)
MNE_HB_UNITS = {'M': 'M', 'mM': 'mM', 'uM': 'uM', 'nM': 'nM', 'mol/L': 'mol/L', 'mmol/L': 'mmol/L',
                'umol/L': 'umol/L', 'µM': 'uM', 'µmol/L': 'umol/L'}
# concentration x path length: not expressible as SNIRF dataUnit / MNE scale
PATHLENGTH_HB_UNITS = {'mM*mm': 'mM.mm', 'mM.mm': 'mM.mm', 'mM*cm': 'mM.cm', 'mM.cm': 'mM.cm',
                       'mmol/L*mm': 'mM.mm', 'mmol/L*cm': 'mM.cm', 'uM*cm': 'uM.cm', 'uM.cm': 'uM.cm',
                       'M*cm': 'M.cm', 'M.cm': 'M.cm', 'M*mm': 'M.mm'}
HB_LABELS = ('hbo', 'hbr', 'hbt')
FACT_NAMES = {'wavelengths': 'Wavelengths (nm)', 'hb_unit': 'Hemoglobin unit', 'sampling_frequency': 'Sampling frequency (Hz)',
              'device': 'Device', 'channel_kinds': 'Channel kinds', 'layout': 'Channel layout', 'path_length': 'Path length',
              'montage': 'Montage'}


FACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'facts_configs')


DEFAULT_DROP = {
    'hb_unit': [r'does not state the unit of the (HbO|Hb)', r'\bHb unit (is )?not stated', r'signal unit is not stated'],
    'wavelengths': [r'(probe )?wavelengths (are )?not stated', r'carry no wavelengths'],
}
GAP_UNIT_CLAUSE = (r'(the )?(Hb |concentration |signal )?unit( of the released values)? not stated( in the files( or README)?)?'
                   r'( \(raw NIRStar output\))?( -> n/a)?')


def merge_file(cfg, pid, facts_dir=None):
    """Merge facts_configs/<id>.json (lane facts; kept apart from configs/ so the two lanes do not edit one file):
    {"facts": {...}, "config": {extra converter keys, e.g. hbt_separate_block}}. A key already in the dataset config
    with another value is an error; an equal value is fine."""
    fp = os.path.join(facts_dir or FACTS_DIR, f'{pid}.json')
    if not os.path.exists(fp):
        return cfg
    with open(fp, encoding='utf-8') as f:
        fc = json.load(f)
    for k, v in (fc.get('config') or {}).items():
        if k in cfg and cfg[k] != v:
            raise ValueError(f'facts_configs/{pid}.json config.{k}={v!r} conflicts with the dataset config {cfg[k]!r}')
        cfg[k] = v
    for k, v in (fc.get('override') or {}).items():
        # a dataset-config value the found facts show to be wrong (evidence in override_evidence), e.g. a device maker
        if not fc.get('override_evidence'):
            raise ValueError(f'facts_configs/{pid}.json override without override_evidence')
        cfg[k] = v
    if fc.get('facts'):
        f0 = cfg.setdefault('facts', {})
        for k, v in fc['facts'].items():
            if k in f0 and f0[k] != v:
                raise ValueError(f'facts_configs/{pid}.json facts.{k} conflicts with the dataset config facts')
            f0[k] = v
    drop = list(fc.get('known_issues_drop') or [])   # regexes: sentences the found facts make untrue
    if (fc.get('facts') or {}).get('hb_unit'):
        drop += DEFAULT_DROP['hb_unit']
    if (fc.get('facts') or {}).get('wavelengths'):
        drop += DEFAULT_DROP['wavelengths']
    if (fc.get('facts') or {}).get('hb_unit') and cfg.get('known_gaps'):
        # clause-level edit of the known_gaps sentences ('...; Hb unit not stated; ...'): the rest of the sentence stays
        cfg['known_gaps'] = [g for g in (re.sub(GAP_UNIT_CLAUSE, '', str(x), flags=re.I).strip(' ;,') for x in cfg['known_gaps']) if g]
    if drop:
        cur = cfg.get('known_issues') or []
        cur = [cur] if isinstance(cur, str) else list(cur)
        cfg['known_issues'] = [x for x in cur if not any(re.search(rx, str(x), re.I) for rx in drop)]
    ki = fc.get('known_issues')
    if ki:
        cur = cfg.get('known_issues') or []
        cfg['known_issues'] = ([cur] if isinstance(cur, str) else list(cur)) + ([ki] if isinstance(ki, str) else list(ki))
    return cfg


_LOCAL_PATH = re.compile(r'/voyager/\S+|/Users/\S+')


def clean(text):
    """Text that goes into the BIDS tree: local paths (file names can hold participant codes) -> 'a release file
    (.ext)'; full calendar dates -> year-month (privacy gate)."""
    from .dataset_text import scrub
    def _p(m):
        ext = os.path.splitext(m.group(0).rstrip('),;'))[1]
        return f'a release file ({ext})' if ext else 'the release'
    return scrub(_LOCAL_PATH.sub(_p, str(text)))


def _clean_fact(v):
    return {k: (clean(x) if k in ('source', 'quote', 'note') else x) for k, x in v.items()}


def get(cfg):
    f = cfg.get('facts') or {}
    if not isinstance(f, dict):
        raise ValueError('config facts must be an object')
    for k, v in f.items():
        if not isinstance(v, dict) or 'value' not in v:
            raise ValueError(f'facts.{k}: needs an object with value/confidence/source/quote')
        if v.get('confidence') not in CONFIDENCE:
            raise ValueError(f'facts.{k}: confidence {v.get("confidence")!r} not one of {CONFIDENCE}')
        if not str(v.get('source') or '').strip():
            raise ValueError(f'facts.{k}: source missing (no fact without a source or test)')
    return f


def evidence_text(fact):
    return f"{CONFIDENCE_TEXT[fact['confidence']]} ({clean(fact.get('source'))[:160]})"


def apply_config(cfg):
    """Map facts onto the converter's existing keys before reading (wavelengths). A config wavelengths key that
    disagrees with facts.wavelengths is an error."""
    f = get(cfg)
    if 'wavelengths' in f:
        wl = [float(x) for x in f['wavelengths']['value']]
        if len(wl) < 2 or not all(600 <= x <= 1000 for x in wl):
            raise ValueError(f'facts.wavelengths {wl}: need >= 2 values in 600-1000 nm')
        if cfg.get('wavelengths') and [float(x) for x in cfg['wavelengths']] != wl:
            raise ValueError(f"config wavelengths {cfg['wavelengths']} disagree with facts.wavelengths {wl}")
        cfg['wavelengths'] = wl
        cfg['wavelengths_evidence'] = evidence_text(f['wavelengths'])
    if 'hb_unit' in f:
        hb_unit(cfg)   # validates
    return cfg


def hb_unit(cfg):
    """(snirf_dataUnit, channels_tsv_unit) for facts.hb_unit, or (None, None)."""
    f = (cfg.get('facts') or {}).get('hb_unit')
    if not f:
        return None, None
    u = str(f['value']).strip()
    if u in MNE_HB_UNITS:
        return MNE_HB_UNITS[u], MNE_HB_UNITS[u]
    if u in PATHLENGTH_HB_UNITS:
        return '', PATHLENGTH_HB_UNITS[u]
    raise ValueError(f'facts.hb_unit {u!r}: not a known Hb unit ({sorted(MNE_HB_UNITS) + sorted(PATHLENGTH_HB_UNITS)})')


def is_hb(c):
    return c.data_type == PROCESSED and c.data_type_label.strip().lower() in HB_LABELS


def apply_recording(src, cfg):
    """Hb unit onto a read recording: SNIRF dataUnit for MNE-readable units (values unchanged). A unit stated by the
    source file that differs from the fact is an error (the file wins; fix the config)."""
    du, tsv = hb_unit(cfg)
    if du is None:
        return src
    hb = [c for c in src.channels if is_hb(c)]
    if not hb:
        raise ValueError('facts.hb_unit set but the recording has no HbO/HbR/HbT channels')
    stated = {c.data_unit for c in hb if c.data_unit}
    if stated and stated != {du or tsv}:
        raise ValueError(f'facts.hb_unit {du or tsv!r} but the source file states {sorted(stated)}')
    if not stated:
        for c in hb:
            c.data_unit = du
        f = cfg['facts']['hb_unit']
        if du:
            src.notes.append(f"hemoglobin unit {du} written as SNIRF dataUnit ({evidence_text(f)}); values unchanged")
        else:
            src.notes.append(f"hemoglobin values are in {tsv} (concentration x path length) as released "
                             f"({evidence_text(f)}); SNIRF dataUnit left out because SNIRF/MNE have no such unit; "
                             'channels.tsv units states it')
    return src


def channels_units(header, rows, cfg):
    """channels.tsv: path-length Hb unit in the units column of HbO/HbR (and MISC HbT) rows that read n/a."""
    du, tsv = hb_unit(cfg)
    if not tsv or du:
        return rows
    ti, ui, ni = header.index('type'), header.index('units'), header.index('name')
    for r in rows:
        if r[ui] in ('n/a', '') and (r[ti] in ('NIRSCWHBO', 'NIRSCWHBR') or
                                     (r[ti] == 'MISC' and str(r[ni]).lower().endswith('hbt'))):
            r[ui] = tsv
    return rows


def sidecar(cfg):
    """FactsProvenance block for *_nirs.json (only facts used for this dataset)."""
    f = get(cfg)
    if not f:
        return {}
    f = {k: _clean_fact(v) for k, v in f.items()}
    return {'FactsProvenance': {k: {'Value': v['value'], 'Confidence': v['confidence'], 'Source': v['source'],
                                    **({'Quote': v['quote']} if v.get('quote') else {}),
                                    **({'Note': v['note']} if v.get('note') else {})} for k, v in f.items()}}


def _cell(s, n=220):
    s = ' '.join(str(s).split()).replace('|', '/')
    return s if len(s) <= n else s[:n - 3] + '...'


def readme_lines(cfg):
    """README '## Data provenance' table: fact | value | source | quote | confidence; flagged classes named."""
    f = get(cfg)
    if not f:
        return []
    f = {k: _clean_fact(v) for k, v in f.items()}
    L = ['## Data provenance\n',
         'Acquisition facts that the recording files do not state, with where each value comes from. '
         'Confidence: stated (the release), paper (associated paper), device-spec (manufacturer specification of the '
         'named model), software-convention (documented export convention of the software that wrote the files), '
         'derived-from-data (a test on the data).\n',
         '| Fact | Value | Source | Quote | Confidence |', '|---|---|---|---|---|']
    for k, v in f.items():
        val = v['value']
        val = ', '.join(str(x) for x in val) if isinstance(val, list) else (
            '; '.join(f'{a}={b}' for a, b in val.items()) if isinstance(val, dict) else val)
        L.append(f"| {FACT_NAMES.get(k, k)} | {_cell(val, 80)} | {_cell(v['source'], 160)} | "
                 f"{_cell(v.get('quote') or '-', 400)} | {v['confidence']} |")
    L.append('')
    flagged = [FACT_NAMES.get(k, k) for k, v in f.items() if v['confidence'] in FLAGGED]
    if flagged:
        L.append(f"- Flag: {', '.join(flagged)} not stated by the release or its paper; the value comes from the "
                 'device specification, a software convention or a test on the data (see Confidence), not from '
                 'the dataset.')
    du, tsv = hb_unit(cfg)
    if tsv and not du:
        L.append(f"- Hemoglobin values are in {tsv} (concentration change x optical path length), as released. SNIRF "
                 'has no dataUnit for this, so the SNIRF files carry none and mne.io.read_raw_snirf reads the values '
                 f'unscaled; channels.tsv states {tsv}. To get a concentration change, divide by the path length '
                 '(source-detector distance x DPF)' + (f": {f['hb_unit']['note']}" if f['hb_unit'].get('note') else '')
                 + '.')
    for k, v in f.items():
        if v.get('note') and k != 'hb_unit':
            L.append(f"- {FACT_NAMES.get(k, k)}: {_cell(v['note'], 400)}")
    L.append('')
    return L


def code_json(cfg):
    f = get(cfg)
    return {'facts': {k: _clean_fact(v) for k, v in f.items()}, 'confidence_classes': CONFIDENCE_TEXT,
            'rule': 'Find missing facts in the release, paper, device specification, software '
                    'convention or data; record source, quote and confidence; never invent a value'} if f else None
