"""Convert one census fNIRS dataset to BIDS-NIRS (BIDS 1.10).

Usage: run this converter from the configured processing environment.
  python -m fnirs_bids.convert --id <plan id> --out <bids dir> --work <work dir> [--config configs/<id>.json]
         [--commit <sha>] [--limit N]

Inputs: a configured plan row, census row and census measure record listing every
recording (virtual path, format, fingerprint). The download tree is read-only; archive members are staged in --work.
Outputs: the BIDS tree; <work>/conversion_report.json (per-recording round-trip, events and channel checks);
<work>/forbidden_tokens.txt (pseudonymised source codes for the privacy screen, mode 600, never deposited).
Prints CONVERT_DONE on success (every recording converted with an exact round trip) or CONVERT_FAIL <reason>.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import traceback
from collections import Counter, defaultdict

import numpy as np

from . import bids_writer as bw
from .model import PROCESSED
from . import dataset_text
from . import facts as facts_mod
from .readers import read_homer_nirs, read_nirx
from .readers_table import read_table, source_row_count
from .readers_extra import read_arrays, read_group, read_mne_fif
from .readers_epochs import epoch_keys, read_epoch
from .readers_vendor import HITACHI_RX, read_hitachi_csv, read_homer_mat, read_nirskit_mat, read_shimadzu_txt
from .readers_artinis import read_artinis_oxy
from .readers_shimadzu_omm import read_shimadzu_omm
from .readers_ntb_objects import expand_parts as ntb_expand_parts, read_nirstoolbox as read_ntb_objects
from .readers_cobi import read_cobi_nir
from .readers_nirstoolbox import read_nirstoolbox
from .readers_lumo import read_lumo

VENDOR = {'shimadzu_txt': read_shimadzu_txt, 'nirskit_mat': read_nirskit_mat, 'homer_mat': read_homer_mat,
          'artinis_oxy': read_artinis_oxy, 'shimadzu_omm': read_shimadzu_omm}
from .snirf_io import (apply_type_override, read_snirf, read_snirf_all_blocks, sanitized_copy, source_event_rows,
                       write_snirf)
from .stage import Stager

R5 = '<workspace>'
R6 = '<workspace>'
CENSUS = f'{R5}/census/fnirs_datasets_papers.csv'
RECDIR = f'{R5}/census/measure3/rec'
FORMAT_PRIORITY = ['snirf', 'nirs', 'nirx']
CENSUS_WHY = {'shimadzu_txt': r'Time\(sec\)', 'hitachi_csv': r'Sampling Period', 'nirskit_mat': r'(?i)nirs_?data\.',
              'homer_mat': r'Homer', 'shimadzu_omm': r'(?i)omm recording file'}
BIDS_ENT = re.compile(r'(?<![A-Za-z0-9])(sub|ses|task|run|acq)-([A-Za-z0-9]+)')
SAFE_LABEL = re.compile(r'^(?:\d{1,5}|[A-Za-z]{1,3}\d{1,4}[A-Za-z]?|[A-Za-z]\d{1,4}[A-Za-z]\d{1,3})$')


def _cid_key(cid):
    # alias spellings of one identifier (dataverse:10.x/y, :doi:10.x/y, doi:10.x/y) -> 10.x/y
    m = re.search(r'(10\.\d{4,9}/\S+)$', cid.lower())
    return m.group(1) if m else cid.lower()


def load_row(cid):
    rows = list(csv.DictReader(open(CENSUS, encoding='utf-8')))
    for r in rows:
        if r['cid'] == cid:
            return r
    for r in rows:   # the census rebuild (5 Nov) kept one spelling of alias pairs
        if _cid_key(r['cid']) == _cid_key(cid):
            return r
    raise KeyError(cid)


ROW_OVERRIDE_KEYS = ('url', 'doi')


def apply_row_override(row, cfg):
    """Config census_row_override {url|doi: value} with census_row_override_evidence: a census field that is wrong for
    this release (zenodo_18358837: the census url is the manuscript PDF inside the record, the doi is 'unknown').
    Only these fields; returns a new row, the census file is not changed."""
    ov = cfg.get('census_row_override') or {}
    if not ov:
        return row
    if not cfg.get('census_row_override_evidence'):
        raise ValueError('census_row_override without census_row_override_evidence')
    bad = [k for k in ov if k not in ROW_OVERRIDE_KEYS]
    if bad:
        raise ValueError(f'census_row_override: only {ROW_OVERRIDE_KEYS} may be overridden, not {bad}')
    return dict(row, **{k: str(v) for k, v in ov.items()})


def load_plan(pid):
    for r in csv.DictReader(open(f'{R6}/plan/plan.tsv', encoding='utf-8'), delimiter='\t'):
        if r['id'] == pid:
            return r
    raise KeyError(pid)


def load_measure(cid):
    cand = os.path.join(RECDIR, re.sub(r'[:/]', '_', cid) + '.json')
    if os.path.exists(cand):
        return json.load(open(cand))
    for fn in os.listdir(RECDIR):
        d = json.load(open(os.path.join(RECDIR, fn)))
        if d.get('cid') == cid:
            return d
    raise FileNotFoundError(f'no census measure record for {cid}')


def select_recordings(meas, cfg):
    if cfg.get('table') or cfg.get('reader'):
        # signal tables / vendor exports: the census lists them as generic:<ext>; the config's include_regex picks the signal files
        if cfg.get('reader') == 'artinis_oxy':   # the census parsed the oxy headers (format 'artinis')
            recs = [dict(r, format='table') for r in meas['recordings'] if r.get('format') == 'artinis']
        else:
            recs = [dict(r, format='table') for r in meas['recordings'] if str(r.get('format', '')).startswith('generic')]
        why = cfg.get('census_why_regex') or CENSUS_WHY.get(cfg.get('reader'))
        if why:   # keep only files the census measured as this vendor's signal table
            recs = [r for r in recs if re.search(why, f"{r.get('why') or ''} {r.get('fs_src') or ''}")]
    else:
        recs = [r for r in meas['recordings'] if r.get('format') in FORMAT_PRIORITY]
    inc = re.compile(cfg['include_regex']) if cfg.get('include_regex') else None
    exc = re.compile(cfg['exclude_regex']) if cfg.get('exclude_regex') else None
    recs = [r for r in recs if (not inc or inc.search(r['path'])) and not (exc and exc.search(r['path']))]
    by = Counter(r['format'] for r in recs)
    if cfg.get('table') or cfg.get('reader'):
        fmt = 'table'
    elif cfg.get('formats'):
        fmt = cfg['formats'][0]
    elif by:
        fmt = max(FORMAT_PRIORITY, key=lambda f: (by.get(f, 0), -FORMAT_PRIORITY.index(f)))
    else:
        return None, [], by
    sel = sorted([r for r in recs if r['format'] == fmt], key=lambda r: r['path'])
    if fmt == 'table' and cfg.get('extra_files'):
        sel += [{'format': 'table', 'path': p, 'fp': None} for p in cfg['extra_files']]
        sel.sort(key=lambda r: r['path'])
    seen, out, dup, cross = {}, [], 0, 0
    for r in sel:                                  # identical data in two places (fingerprint) -> converted once
        # same signal AND same stimulus content: a copy. Same signal with different events (one recording released
        # once per task / event coding) is converted for each.
        fp = ((r.get('fp'),) if cfg.get('stim_copy_prefix') else
              (r.get('fp'), r.get('n_events'), tuple(r.get('conditions') or ()))) if r.get('fp') else None
        if fp and fp in seen:
            dup += 1
            if cfg.get('stim_copy_prefix') and _copy_prefix(r['path'], cfg) is not None:
                # same signal released twice with another event coding (two annotation sets of one recording, review
                # osf_n5jx3): the copy's stim groups are merged into the kept recording under their own prefix
                seen[fp].setdefault('_stim_copies', []).append(r['path'])
            a_ = {k: v for k, v in BIDS_ENT.findall(inner_path(seen[fp]['path'])) if k in ('sub', 'ses', 'task', 'run')}
            b_ = {k: v for k, v in BIDS_ENT.findall(inner_path(r['path'])) if k in ('sub', 'ses', 'task', 'run')}
            if a_ and b_ and a_ != b_:
                cross += 1
                cfg.setdefault('_cross_dups', []).append((a_, b_))
            continue
        seen[fp] = r
        out.append(r)
    by['duplicates_by_fingerprint'] = dup
    if cross:
        by['duplicates_across_entities'] = cross
    return fmt, out, by


def inner_path(vpath):
    return vpath.split('!')[-1].replace('\\', '/')


def _copy_prefix(vpath, cfg):
    for rx, pre in (cfg.get('stim_copy_prefix') or {}).items():
        if re.search(rx, vpath):
            return pre
    return None


_SMAP = {}


def _subject_map(cfg):
    """cfg subject_map_file: TSV (source virtual path or inner path <TAB> subject code), kept by the depositor outside
    the repository (mode 600). Empty dict when not configured."""
    fn = cfg.get('subject_map_file')
    if not fn:
        return {}
    if fn not in _SMAP:
        m = {}
        with open(fn, encoding='utf-8') as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    k, v = line.rstrip('\n').split('\t')[:2]
                    m[k] = v
        _SMAP[fn] = m
    return _SMAP[fn]


def task_from_conditions(rec, cfg):
    """cfg task_from_conditions {task: [[code, ...], ...]}: the task whose listed marker set equals the census marker
    set of the recording (exact set match), else None."""
    tfc = cfg.get('task_from_conditions')
    if not tfc:
        return None
    have = {str(c) for c in (rec.get('conditions') or [])}
    for task, sets in tfc.items():
        for s_ in sets:
            if {str(c) for c in s_} == have:
                return task
    return None


def entities(vpath, cfg, census_subject):
    p = inner_path(vpath) if not cfg.get('entities_from_full_path') else vpath.replace('!', '/')
    ent = {}
    for k, v in BIDS_ENT.findall(p):
        ent[k] = v
    for k in ('subject', 'session', 'task', 'run', 'acq'):
        rx = cfg.get(f'{k}_regex')
        if rx:
            m = re.search(rx, p)
            if m:   # several groups are joined (e.g. dyad folder + member number -> one participant label)
                ent[{'subject': 'sub', 'session': 'ses'}.get(k, k)] = ''.join(g for g in m.groups() if g) or m.group(0)
                if k == 'subject':
                    # a config regex capture is a source code, not a depositor's BIDS label: it goes through the
                    # Labeler's safe-code rule (a review found name-like folder codes kept verbatim, osf_g4rym)
                    ent['_sub_rule'] = 'regex'
    for k in cfg.get('lowercase_entities') or ():
        # the release writes one code in two cases (A83/a83, task g/G): one entity, and BIDS forbids labels that
        # differ only by case (validator CASE_COLLISION)
        k = {'subject': 'sub', 'session': 'ses'}.get(k, k)
        if ent.get(k):
            ent[k] = ent[k].lower()
    for key_, ek in (('task_map', 'task'), ('acq_map', 'acq')):
        for rx, lab_ in (cfg.get(key_) or {}).items():
            # label from a path pattern when the path does not spell it (e.g. block3 = post-task rest)
            if re.search(rx, p):
                ent[ek] = lab_
                break
    smap = _subject_map(cfg)
    if smap:
        # depositor-kept private map (source path -> subject code; file outside the repository, never deposited):
        # one person recorded under several folder names, or study numbers matched by content in a review
        hit = smap.get(vpath) or smap.get(inner_path(vpath))
        if hit is not None:
            ent['sub'] = hit
            ent['_sub_rule'] = 'map'
            parts_ = [x for x in p.split('/')[:-1] if x]
            ent['_map_tokens'] = parts_[-2:] + [os.path.splitext(os.path.basename(p))[0]]
    if cfg.get('subject_label'):
        # one participant for the whole release (stated in the config with evidence)
        ent['sub'] = str(cfg['subject_label'])
        ent['_sub_rule'] = 'config'
    if 'sub' not in ent:
        # census subject and path-derived groupings are all candidates; the planner keeps the one whose number of
        # distinct subjects is closest to the census participant count (a constant census value such as a release
        # folder name gave 1 subject for 62 recordings, osf_sh2bf)
        parts = [x for x in p.split('/')[:-1] if x]
        stem = os.path.splitext(os.path.basename(p))[0]
        ent['_cand'] = {'folder': parts[-1] if parts else stem,
                        'folder_up': parts[-2] if len(parts) > 1 else (parts[-1] if parts else stem),
                        'stem_token': re.split(r'[_\-. ]+', stem)[0] or stem, 'stem': stem}
        if census_subject:
            ent['_cand']['census'] = census_subject
        ent['sub'] = census_subject or ent['_cand']['folder']
        ent['_sub_rule'] = 'folder'
    else:
        ent.setdefault('_sub_rule', 'bids')
    for rx, mp in (cfg.get('subject_remap') or {}).items():
        # per-path relabel of local subject numbers to the release's study IDs (table stated in the release)
        if re.search(rx, vpath) and str(ent.get('sub')) in mp:
            ent['sub'] = mp[str(ent['sub'])]
            break
    for rx, pre in (cfg.get('subject_prefix_map') or {}).items():
        if re.search(rx, vpath):     # cohort folder -> label prefix (same code in two cohorts = two people)
            ent['sub'] = pre + str(ent['sub'])
            break
    return ent


# words that occur in folder/file names but are not personal identifiers (kept out of the forbidden-token list)
TOKEN_STOP = {'nirs', 'fnirs', 'snirf', 'data', 'raw', 'subject', 'subj', 'sub', 'participant', 'part', 'session', 'ses',
              'run', 'task', 'block', 'trial', 'rest', 'resting', 'test', 'pre', 'post', 'day', 'visit', 'sample',
              'samples', 'pilot', 'control', 'controls', 'patient', 'patients', 'group', 'left', 'right', 'tap', 'tapping',
              'finger', 'motor', 'baseline', 'probe', 'probes', 'exp', 'experiment', 'study', 'record', 'recording',
              'converted', 'export', 'output', 'files', 'file', 'folder', 'new', 'old', 'final', 'all', 'and', 'the',
              'healthy', 'child', 'adult', 'infant', 'dyad', 'dyads', 'pair', 'pairs', 'couple', 'group', 'mother', 'father', 'parent', 'condition', 'cond'}


class Labeler:
    """Source subject codes -> BIDS labels. Safe codes (digits, short letter+digit codes) are kept (alnum only);
    anything else (names, initials, dates) becomes p001, p002 ... and its raw text is added to the forbidden tokens."""

    def __init__(self, context_words=()):
        self.map, self.tokens = {}, set()
        self.context = {w.lower() for w in context_words}

    def add_tokens(self, raw):
        """Forbidden tokens of a raw source code: ASCII words (>= 3 letters, not stop/context words) and every run of
        >= 2 non-ASCII letters (CJK names; a review found the ASCII-only split blind to them, figshare_28560008)."""
        raw = str(raw)
        for t in re.split(r'[^A-Za-z0-9]+', raw):
            tl = t.lower()
            if len(t) >= 3 and not t.isdigit() and tl not in TOKEN_STOP and tl not in self.context \
                    and not re.fullmatch(r'[a-z]*\d+[a-z0-9]*', tl):
                self.tokens.add(t)
        for t in re.findall(r'[^\x00-\x7f\W\d_]{2,}', raw):
            self.tokens.add(t)
        # full dates in a replaced code (e.g. a birth date after a name; the digit-only parts are skipped above, and the
        # generic date scan ignores day 01): the date text as written is a forbidden token (review mendeley_7tcrj59w2p
        # NEEDS_CODE-3)
        for m in re.finditer(r'(?<!\d)(?:19|20)\d\d([-_./]?)(?:0[1-9]|1[0-2])\1(?:0[1-9]|[12]\d|3[01])(?!\d)', raw):
            self.tokens.add(m.group(0))

    def __call__(self, raw, bids=False):
        """bids=True: the code is a source BIDS sub- label (public label chosen by the depositor), kept when alnum."""
        raw = str(raw)
        if raw in self.map:
            return self.map[raw]
        s = bw.slug(raw, 'x')
        if s.isdigit():
            s = s.lstrip('0') or '0'
            s = s.zfill(2)
        # a code with non-ASCII letters (e.g. a CJK name before a number) is never kept: slug() would drop the name
        # and keep the number, hiding the name from the forbidden-token list
        if (SAFE_LABEL.match(s) or (bids and re.fullmatch(r'[A-Za-z0-9]{1,24}', s))) and not re.search(r'(19|20)\d\d[01]\d', s) \
                and not re.search(r'[^\x00-\x7f]', raw):
            lab = s
        else:
            lab = f'p{len([v for v in self.map.values() if v.startswith("p") and v[1:].isdigit()]) + 1:03d}'
            self.add_tokens(raw)
        while lab in self.map.values():
            lab = lab + 'b'
        self.map[raw] = lab
        return lab


def census_subject_fn():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fnirs500'))
    try:
        from census import subject_from_path
        return lambda p: subject_from_path(p)[0]
    except Exception:  # noqa: BLE001
        return lambda p: None


def compare(src, out):
    """Round-trip report between the source Recording and the re-read output."""
    r = {'n_times_src': src.n_times, 'n_times_out': out.n_times, 'n_ch_src': len(src.channels),
         'n_ch_out': len(out.channels)}
    r['n_times_ok'] = src.n_times == out.n_times
    r['n_ch_ok'] = len(src.channels) == len(out.channels)
    r['time_equal'] = bool(len(src.time) == len(out.time) and np.array_equal(src.time, out.time))
    if r['n_times_ok'] and r['n_ch_ok']:
        a, b = src.data, out.data
        both_nan = np.isnan(a) & np.isnan(b)
        r['data_exact'] = bool(np.array_equal(a[~both_nan], b[~both_nan]) and np.array_equal(np.isnan(a), np.isnan(b)))
        with np.errstate(invalid='ignore'):
            r['data_max_abs_diff'] = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
        r['data_close'] = bool(np.allclose(a, b, rtol=1e-12, atol=0, equal_nan=True))
    else:
        r['data_exact'] = r['data_close'] = False
    r['fs_src'], r['fs_out'] = src.sampling_frequency(), out.sampling_frequency()
    r['fs_ok'] = r['time_equal']
    # dataTypeLabel too: HbO/HbR/HbT share wavelength 0 and dataType 99999 (a label swap or wrong selection must fail)
    r['channels_equal'] = [(c.source, c.detector, c.wavelength, c.data_type, (c.data_type_label or '').strip().lower())
                           for c in src.channels] == \
                          [(c.source, c.detector, c.wavelength, c.data_type, (c.data_type_label or '').strip().lower())
                           for c in out.channels]
    r['events_src'] = int(sum(np.asarray(s.data).shape[0] for s in src.stims if np.asarray(s.data).size))
    r['events_out'] = int(sum(np.asarray(s.data).shape[0] for s in out.stims if np.asarray(s.data).size))
    r['ok'] = bool(r['n_times_ok'] and r['n_ch_ok'] and r['time_equal'] and r['data_close'] and r['channels_equal']
                   and r['events_src'] == r['events_out'])
    return r


def check_source_rows(cmp_, path, tcfg, n_out):
    """Independent source-row count (streamed csv tables only, see readers_table.source_row_count): stored as
    n_times_src_independent; a difference from n_times of the written SNIRF fails the recording. No-op otherwise."""
    n = source_row_count(path, tcfg)
    if n is None:
        return cmp_
    cmp_['n_times_src_independent'] = n
    cmp_['n_times_src_independent_ok'] = n == n_out
    if n != n_out:
        cmp_['ok'] = False
    return cmp_


def bids_root_file(vpath, name):
    """Virtual path of `name` in the BIDS root that holds the sub-* folder of vpath, or None."""
    v = vpath.replace('\\', '/')
    m = re.search(r'(^|/|!)sub-[A-Za-z0-9]+/', v)
    if not m:
        return None
    sep = m.group(1)
    base = v[: m.start()] + (sep if sep == '!' else '')
    return base + ('/' if sep == '/' else '') + name


def source_bids_description(st, vpaths):
    """dataset_description.json of a BIDS source tree (the folder holding the sub-* folders), or None."""
    for v in vpaths[:5]:
        cand = bids_root_file(v, 'dataset_description.json')
        if not cand:
            continue
        parts = cand.split('!')
        try:
            if len(parts) == 1:
                if not os.path.exists(os.path.join(st.root, cand)):
                    continue
            elif parts[-1] not in set(st.members(parts[:-1])):
                continue
            lp = st.resolve_many([cand])[cand]
            return json.load(open(lp, encoding='utf-8-sig'))
        except Exception:  # noqa: BLE001
            continue
    return None


def source_bids_sidecar(st, vpath, ourname, p, suffix='_coordsystem.json', raw=False):
    """A source BIDS *_coordsystem.json (or another suffix) in the folder of the source SNIRF (any name ending so),
    parsed (raw=True: text), or None."""
    parts = vpath.split('!')
    d = os.path.dirname(parts[-1])
    try:
        if len(parts) == 1:
            full = os.path.join(st.root, d)
            cands = [os.path.join(d, f) for f in os.listdir(full) if f.endswith(suffix)] if os.path.isdir(full) else []
        else:
            cands = [m for m in st.members(parts[:-1]) if os.path.dirname(m) == d and m.endswith(suffix)]
            cands = ['!'.join(parts[:-1] + [m]) for m in cands]
        if not cands:
            return None
        lp = st.resolve_many([cands[0]])[cands[0]]
        if raw:
            return open(lp, encoding='utf-8-sig').read()
        return json.load(open(lp, encoding='utf-8-sig'))
    except Exception:  # noqa: BLE001
        return None


EV_RENAME = {'onset': 'onset', 'duration': 'duration', 'trial': 'trial_type', 'trial_type': 'trial_type',
             'trialtype': 'trial_type', 'value': 'value', 'sample': 'sample'}


def _source_sibling(st, vpath, suffix):
    base = vpath[: -len('_nirs.snirf')]
    # per-run sibling first, then the BIDS-inherited file of the same folder without run (and acq) entities
    cands = [base + suffix, base.replace('_task-', '_tasks-') + suffix]
    for b2 in (re.sub(r'_run-[A-Za-z0-9]+', '', base), re.sub(r'_(run|acq)-[A-Za-z0-9]+', '', base)):
        if b2 + suffix not in cands:
            cands.append(b2 + suffix)
    for c in cands:
        parts = c.split('!')
        try:
            if len(parts) == 1:
                if os.path.exists(os.path.join(st.root, c)):
                    return st.resolve_many([c])[c]
            elif parts[-1] in set(st.members(parts[:-1])):
                return st.resolve_many([c])[c]
        except Exception:  # noqa: BLE001
            continue
    return None


def source_bids_tsv(st, vpath, suffix):
    lp = _source_sibling(st, vpath, suffix)
    if not lp:
        return None
    with open(lp, encoding='utf-8-sig', errors='replace') as f:
        rd = [r for r in csv.reader(f, delimiter='\t') if any(x.strip() for x in r)]
    return (rd[0], rd[1:]) if rd else None


def source_bids_json(st, vpath, suffix):
    lp = _source_sibling(st, vpath, suffix)
    try:
        return json.load(open(lp, encoding='utf-8-sig')) if lp else None
    except Exception:  # noqa: BLE001
        return None


def source_events_tsv(st, vpath):
    """(header, rows) of the BIDS events.tsv next to a source *_nirs.snirf, or None. Accepts a sibling whose name has
    the 'tasks-' typo, header names in any case (Onset, Duration, trial -> trial_type), and drops rows whose
    trial_type is empty (no event label)."""
    if not vpath.endswith('_nirs.snirf'):
        return None
    base = vpath[: -len('_nirs.snirf')]
    cands = [base + '_events.tsv', base.replace('_task-', '_tasks-') + '_events.tsv']
    # a source events.tsv whose name lost part of the subject label (sub-sub_task-Motor_run-1_events.tsv next to
    # sub-sub_3_task-Motor_run-1_nirs.snirf, review figshare_30953618): the single file of the same folder with the
    # same task/run suffix
    m_ = re.search(r'(_task-[^_/]+(?:_acq-[^_/]+)?(?:_run-[^_/]+)?)$', base)
    if m_:
        parts = base.split('!')
        d_ = os.path.dirname(parts[-1])
        try:
            if len(parts) == 1:
                full = os.path.join(st.root, d_)
                lst = [os.path.join(d_, f) for f in os.listdir(full)] if os.path.isdir(full) else []
            else:
                lst = ['!'.join(parts[:-1] + [x]) for x in st.members(parts[:-1]) if os.path.dirname(x) == d_]
            same = [x for x in lst if x.endswith(m_.group(1) + '_events.tsv')]
            if len(same) == 1 and same[0] not in cands:
                cands.append(same[0])
        except Exception:  # noqa: BLE001
            pass
    rd = None
    for ev in cands:
        parts = ev.split('!')
        try:
            if len(parts) == 1:
                if not os.path.exists(os.path.join(st.root, ev)):
                    continue
            elif parts[-1] not in set(st.members(parts[:-1])):
                continue
            lp = st.resolve_many([ev])[ev]
            with open(lp, encoding='utf-8-sig', errors='replace') as f:
                rd = list(csv.reader(f, delimiter='\t'))
            break
        except Exception:  # noqa: BLE001
            continue
    if not rd:
        return None
    head = [EV_RENAME.get(h.strip().lower(), h.strip()) for h in rd[0]]
    if 'onset' not in head or 'duration' not in head:
        return None
    rows = [[x if x.strip() else 'n/a' for x in r] for r in rd[1:] if any(x.strip() for x in r)]
    if 'trial_type' in head:
        ti = head.index('trial_type')
        rows = [r for r in rows if ti < len(r) and r[ti].strip() != 'n/a']
    # placeholder rows of BIDS templates (every cell 0: onset 0, duration 0, trial_type 0, value 0) are not events
    def _zero(x):
        try:
            return float(x) == 0.0
        except ValueError:
            return x.strip() in ('n/a', '')
    rows = [r for r in rows if not all(_zero(x) for x in r)]
    return head, rows


def add_census_gaps(recs, fmt, root, work, cfg, known=()):
    """The census skipped files with the same base name and size as another file (a review found a real subject lost
    that way). List the archives/folders the selected recordings come from, add every <fmt> file that is not selected,
    and drop an added file only when its bytes equal a selected file's (md5)."""
    import hashlib
    st = Stager(root, work)
    have = {r['path'] for r in recs} | set(known)   # census paths dropped as copies by select_recordings stay dropped
    ext = '.wl1' if fmt == 'nirx' else '.' + fmt
    groups = {}
    for r in recs:
        parts = r['path'].split('!')
        groups.setdefault(tuple(parts[:-1]), set()).add(r['path'])
    extra = []
    for arch in groups:
        try:
            if arch:
                mem = ['!'.join(list(arch) + [m]) for m in st.members(list(arch))]
            else:
                mem = []
                for dp, dns, fns in os.walk(root):
                    dns[:] = [d for d in dns if d not in ('.git', '__MACOSX')]
                    mem += [os.path.relpath(os.path.join(dp, f), root) for f in fns]
        except Exception:  # noqa: BLE001
            continue
        for v in mem:
            if v.lower().endswith(ext) and v not in have and '__MACOSX' not in v and '/._' not in v:
                inc = re.compile(cfg['include_regex']) if cfg.get('include_regex') else None
                exc = re.compile(cfg['exclude_regex']) if cfg.get('exclude_regex') else None
                if (inc and not inc.search(v)) or (exc and exc.search(v)):
                    continue
                extra.append(v)
    if not extra:
        return recs, 0, 0

    def md5(v):
        lp = st.resolve_many([v])[v]
        h = hashlib.md5()
        with open(lp, 'rb') as f:
            for b in iter(lambda: f.read(8 << 20), b''):
                h.update(b)
        return h.hexdigest(), os.path.getsize(lp)
    def data_hash(v):
        # signal content (not file bytes): copies with another name/metadata but the same samples are copies
        if fmt != 'snirf':
            return None
        import h5py
        lp = st.resolve_many([v])[v]
        with h5py.File(lp, 'r') as h:
            d = np.asarray(h['nirs/data1/dataTimeSeries'][()])
        return hashlib.md5(np.ascontiguousarray(d).tobytes()).hexdigest() + str(d.shape)
    sel_md5, sel_data = set(), set()
    for r in recs:
        try:
            sel_md5.add(md5(r['path']))
            dh = data_hash(r['path'])
            if dh:
                sel_data.add(dh)
        except Exception:  # noqa: BLE001
            continue
    added, copies = [], 0
    for v in extra[:500]:
        try:
            same = md5(v) in sel_md5 or (data_hash(v) or '-') in sel_data
        except Exception:  # noqa: BLE001
            continue
        if same:
            copies += 1
            continue
        added.append({'format': fmt, 'path': v, 'fp': None, 'added_from_listing': True})
    out = sorted(recs + added, key=lambda r: r['path'])
    return out, len(added), copies


def add_archive_members(recs, root, work, cfg):
    """Dataset config `list_archive_members` [archive, ...] (table readers): the census measure record lists at most
    3000 entries per release (figshare_32022984: 136 of 1228 MES exports), so signal files are also taken from the
    archive's own member list (include_regex / exclude_regex). Returns (recordings, number added)."""
    st = Stager(root, work)
    have = {r['path'] for r in recs}
    inc = re.compile(cfg['include_regex']) if cfg.get('include_regex') else None
    exc = re.compile(cfg['exclude_regex']) if cfg.get('exclude_regex') else None
    added = []
    for arch in cfg['list_archive_members']:
        for m in st.members([arch]):
            v = f'{arch}!{m}'
            if v in have or '__MACOSX' in v or '/._' in v:
                continue
            if (inc and not inc.search(v)) or (exc and exc.search(v)):
                continue
            added.append({'format': 'table', 'path': v, 'fp': None, 'from_archive_listing': True})
    return sorted(recs + added, key=lambda r: r['path']), len(added)


def external_events(st, vpath, cfg, out, task, stem=None):
    """Events stated outside the recording file (dataset config):
    * events_file {from, to, format: nirx_evt|table, ...}: a release file found by re.sub(from, to, <virtual path>);
      nirx_evt = NIRx .evt rows (sample index + 8 trigger bits); table = whitespace/comma rows with sample_col or
      onset_col, code_col [, duration_col], skip_header; code_map {code: label}; onsets of sample indices = sample / fs
      of the recording, relative to its first sample.
    * events_fixed {<task regex>: [[onset s, duration s or null, trial_type], ...]}: a schedule the release states per
      task (e.g. hardware-synchronised tones at fixed times).
    Returns (header, rows, n_source_rows, how) or None."""
    rows, n_src, how = [], 0, []
    ef = cfg.get('events_file')
    if ef:
        cand = re.sub(ef['from'], ef['to'], vpath)
        lp = None
        if cand != vpath:
            parts = cand.split('!')
            try:
                if len(parts) == 1:
                    if os.path.exists(os.path.join(st.root, cand)):
                        lp = st.resolve_many([cand])[cand]
                elif parts[-1] in set(st.members(parts[:-1])):
                    lp = st.resolve_many([cand])[cand]
            except Exception:  # noqa: BLE001
                lp = None
        if lp:
            fs = out.sampling_frequency()
            cmap = {str(k): str(v) for k, v in (ef.get('code_map') or {}).items()}
            lines = [l for l in open(lp, encoding='latin-1').read().splitlines() if l.strip()]
            if ef.get('skip_header'):
                lines = lines[int(ef['skip_header']):]
            mkey = None
            if ef.get('match_regex'):
                # one release table for all recordings: keep the rows whose match_col equals the code that
                # match_regex captures from this recording's path (e.g. participant_id C001 <- .../C001.npz)
                mm_ = re.search(ef['match_regex'], vpath)
                mkey = mm_.group(1) if mm_ else None
            for l in lines:
                c = [x.strip('"') for x in re.split(r'[\s,;]+', l.strip()) if x]   # quoted csv cells
                if mkey is not None and (len(c) <= int(ef['match_col']) or c[int(ef['match_col'])] != mkey):
                    continue
                if ef.get('format') == 'nirx_evt':
                    smp = float(c[0])
                    code = str(int(sum(int(float(b)) << k for k, b in enumerate(c[1:9]))))
                    on, du = smp / fs, None
                else:
                    code = c[int(ef['code_col'])]
                    try:                      # 2, 2.0 and 2.000e+00 are the same code
                        code = str(int(float(code))) if float(code).is_integer() else code
                    except ValueError:
                        pass
                    on = float(c[int(ef['sample_col'])]) / fs if 'sample_col' in ef else float(c[int(ef['onset_col'])])
                    du = float(c[int(ef['duration_col'])]) if 'duration_col' in ef else None
                n_src += 1
                rows.append([float(f'{on:.10g}'), bw._fmt(du) if du is not None else 'n/a', cmap.get(code, code),
                             int(code) if re.fullmatch(r'-?\d+', code) else 'n/a'])
            how.append('events_file')
    for rx, sched in (cfg.get('events_fixed') or {}).items():
        # key: regex on the task label, or (starting with 'sub-') on the BIDS stem of the run
        if re.search(rx, stem or '') if rx.startswith('^sub-') or rx.startswith('sub-') else re.search(rx, task):
            for on, du, tt in sched:
                n_src += 1
                rows.append([float(on), bw._fmt(du) if du is not None else 'n/a', str(tt), 'n/a'])
            how.append('events_fixed')
    if not how:
        return None
    rows.sort(key=lambda x: x[0])
    return ['onset', 'duration', 'trial_type', 'value'], rows, n_src, '+'.join(how)


def wants_event_columns(cfg):
    """True when the config asks to match extra events.tsv columns from a release table (candidates_regex set).
    A config with only `descriptions` (events.json text for columns the source events.tsv already has, e.g. the
    OpenNeuro copies) must not trigger the table match (ds004973 rerun 09:28Z: KeyError candidates_regex on 197/197)."""
    return bool((cfg.get('events_columns_from') or {}).get('candidates_regex'))


_ECF = {}


def events_columns_from(root, cfg, head, rows):
    """cfg events_columns_from {candidates_regex, time_col, columns {source col: our col}, tolerance s}: extra events.tsv
    columns (e.g. hand/finger) from a release event table whose rows are the same events as ours: same row count and a
    constant time offset (every row within tolerance of the median offset). The table is chosen by content among all
    release files matching candidates_regex (release versions label sessions inconsistently, review osf_6xhwt).
    Returns (head, rows, matched path) or (head, rows, None)."""
    ec = cfg['events_columns_from']
    key = (root, ec['candidates_regex'])
    if key not in _ECF:
        rx, found = re.compile(ec['candidates_regex']), []
        for dp, dns, fns in os.walk(root):
            for f in fns:
                rel = os.path.relpath(os.path.join(dp, f), root)
                if rx.search(rel):
                    found.append(rel)
        tabs = {}
        for rel in sorted(found):
            with open(os.path.join(root, rel), encoding='utf-8-sig', errors='replace') as f:
                rd = [r for r in csv.reader(f, delimiter='\t') if any(x.strip() for x in r)]
            if rd and ec['time_col'] in rd[0]:
                ti = rd[0].index(ec['time_col'])
                body = sorted(rd[1:], key=lambda r: float(r[ti]))
                tabs[rel] = (rd[0], body, np.array([float(r[ti]) for r in body]))
        _ECF[key] = tabs
    ours = np.array([float(r[0]) for r in rows])
    tol = float(ec.get('tolerance', 0.001))
    hits = []
    for rel, (h_, body, tt) in _ECF[key].items():
        if len(tt) != len(ours) or not len(ours):
            continue
        d = tt - ours
        if np.max(np.abs(d - np.median(d))) <= tol:
            hits.append(rel)
    if len(hits) != 1:
        return head, rows, None
    h_, body, _ = _ECF[key][hits[0]]
    cols = ec['columns']
    head = head + [cols[c] for c in cols]
    out = [list(r) + [(lambda v: 'n/a' if v.strip().lower() in ('', 'nan', 'n/a') else v.strip())(b[h_.index(c)])
                      for c in cols] for r, b in zip(rows, body)]
    return head, out, hits[0]


def fix_length_unit(src, cfg):
    """Positions without a stated unit: use the dataset config unit (evidence in its note) or drop the positions;
    the unit is never defaulted. Also applies the config trial_type_map (one spelling per trigger code)."""
    tmap = cfg.get('trial_type_map') or {}
    if tmap:
        n_ = 0
        for s_ in src.stims:
            if s_.name in tmap:
                s_.name = str(tmap[s_.name])
                n_ += 1
        if n_:
            src.notes.append('stimulus names mapped to one spelling per trigger code (dataset config trial_type_map)')
    if len(src.wavelengths) == 0 and cfg.get('wavelengths') and all(not c.wavelength for c in src.channels):
        src.wavelengths = [float(w) for w in cfg['wavelengths']]
        src.notes.append(f"probe wavelengths {src.wavelengths} nm (hemoglobin-only source file) from "
                         f"{cfg.get('wavelengths_evidence', 'the dataset config')}")
    elif len(src.wavelengths) == 0 and cfg.get('wavelengths') and src.channels and \
            max(c.wavelength for c in src.channels) == len(cfg['wavelengths']):
        # raw channels with wavelength indices but no nm in the file (NIRx header 'Wavelengths=<count>'): the nm
        # come from the dataset config evidence; the count must equal the number of configured wavelengths
        src.wavelengths = [float(w) for w in cfg['wavelengths']]
        src.notes.append(f"probe wavelengths {src.wavelengths} nm (the source file gives only wavelength indices) from "
                         f"{cfg.get('wavelengths_evidence', 'the dataset config')}")
    if src.pos_dim and not (src.length_unit or '').strip():
        if cfg.get('length_unit'):
            src.length_unit = cfg['length_unit']
            src.notes.append(f"optode position unit not stated in some source files; set to {cfg['length_unit']} from "
                             f"the dataset config ({cfg.get('length_unit_evidence', 'see config')})")
        else:
            src.source_pos = src.detector_pos = None
            src.pos_dim = 0
            src.notes.append('optode positions without a stated unit in the source file are not converted')
    return src


def drop_pairs(src, pairs, evidence=''):
    """Remove every channel of the named source-detector pairs ('S7_D4') from a read recording (dataset config
    `drop_pairs` with evidence: e.g. a measurement list that labels both columns of a pair with the same wavelength,
    so one column's wavelength is unknown). The round-trip check then compares against the reduced source."""
    want = set()
    for p in pairs:
        m = re.fullmatch(r'S(\d+)_D(\d+)', p.strip())
        if not m:
            raise ValueError(f'drop_pairs: bad pair name {p!r} (expected S<s>_D<d>)')
        want.add((int(m.group(1)), int(m.group(2))))
    keep = [i for i, c in enumerate(src.channels) if (c.source, c.detector) not in want]
    n = len(src.channels) - len(keep)
    if not n:
        return src
    src.data = src.data[:, keep]
    src.channels = [src.channels[i] for i in keep]
    src.notes.append(f"{n} channel(s) of pair(s) {', '.join(sorted(pairs))} not converted (dataset config"
                     + (f': {evidence[:200]}' if evidence else '') + ')')
    return src


def exclude_hbt(src, evidence=''):
    """Dataset config `exclude_hbt`: leave out the HbT channel of every source-detector pair that also has HbO and HbR,
    when that HbT equals HbO+HbR of the pair (relative difference <= 1e-4 over the finite samples), because MNE-Python
    reads processed SNIRF only as optical density or HbO/HbR (read_raw_snirf refuses 'fhbt'). Nothing is invented or
    recomputed. Kept: HbT of incomplete pairs (it may be the only route back to a missing HbR), HbT that differs from
    HbO+HbR (independent information), HbT without finite samples to compare, and every channel of HbT-only/HbO-only
    files. The round-trip check then compares against the source without the left-out channels."""
    lab = [c.data_type_label.strip().lower() if c.data_type == PROCESSED else '' for c in src.channels]
    if 'hbt' not in lab:
        return src
    pos = {}
    for i, (c, l_) in enumerate(zip(src.channels, lab)):
        if l_ in ('hbo', 'hbr', 'hbt'):
            pos.setdefault((c.source, c.detector), {}).setdefault(l_, []).append(i)
    drop, n_incomplete, n_differs, n_nofinite = [], 0, 0, 0
    for d_ in pos.values():
        if 'hbt' not in d_:
            continue
        if not {'hbo', 'hbr'} <= set(d_) or any(len(v) != 1 for v in d_.values()):
            n_incomplete += 1
            continue
        t_ = src.data[:, d_['hbt'][0]]
        s_ = src.data[:, d_['hbo'][0]] + src.data[:, d_['hbr'][0]]
        ok_ = np.isfinite(t_) & np.isfinite(s_)
        if not ok_.any():
            n_nofinite += 1
            continue
        sc = max(float(np.max(np.abs(t_[ok_]))), 1e-30)
        if float(np.max(np.abs(t_[ok_] - s_[ok_]))) / sc <= 1e-4:
            drop.append(d_['hbt'][0])
        else:
            n_differs += 1
    if not drop and not (n_incomplete or n_differs or n_nofinite):
        return src
    keep = [i for i in range(len(src.channels)) if i not in set(drop)]
    src.data = src.data[:, keep]
    src.channels = [src.channels[i] for i in keep]
    parts = []
    if drop:
        parts.append('HbT channels that equal HbO+HbR of the same source-detector pair (relative difference <= 1e-4) '
                     'are not converted, because mne.io.read_raw_snirf reads processed SNIRF only as optical density '
                     'or HbO/HbR (dataset config exclude_hbt)' + (f' ({evidence[:200]})' if evidence else ''))
    kept = []
    if n_incomplete:
        kept.append('pairs without both HbO and HbR')
    if n_differs:
        kept.append('pairs whose HbT differs from HbO+HbR')
    if n_nofinite:
        kept.append('pairs without finite samples to compare')
    if kept:
        parts.append('HbT is kept for ' + ', '.join(kept) + ' (such files do not load in MNE-Python)')
    src.notes.extend(parts)   # separate notes: the README de-duplicates identical notes across recordings
    return src


def hbt_separate_block(src, evidence=''):
    """Dataset config `hbt_separate_block`: HbT channels (SNIRF 99999/HbT) go to /nirs/data2 with the same time vector,
    every other channel stays in /nirs/data1 in source order. mne.io.read_raw_snirf reads data1 only and refuses HbT
    ('fhbt'); HbT that is not HbO+HbR would be lost by exclude_hbt. Values unchanged; the round trip re-reads both
    blocks and compares every channel."""
    isht = [c.data_type == PROCESSED and c.data_type_label.strip().lower() == 'hbt' for c in src.channels]
    if not any(isht) or all(isht):
        return src
    order = [i for i, h in enumerate(isht) if not h] + [i for i, h in enumerate(isht) if h]
    src.data = src.data[:, order]
    src.channels = [src.channels[i] for i in order]
    src.n_block1 = sum(not h for h in isht)
    src.notes.append('HbT channels are stored in a second SNIRF data block (/nirs/data2, same time vector); /nirs/data1 '
                     'holds the other channels, because mne.io.read_raw_snirf reads only data1 and refuses HbT '
                     '(dataset config hbt_separate_block' + (f': {evidence[:200]}' if evidence else '') + ')')
    return src


def prepare(src, cfg, vpath):
    """Dataset-config edits of a read recording before it is written: drop_pairs, exclude_hbt, then wavelengths/length
    unit."""
    for rx, pairs in (cfg.get('drop_pairs') or {}).items():
        if re.search(rx, vpath):
            src = drop_pairs(src, pairs, cfg.get('drop_pairs_evidence', ''))
    if cfg.get('exclude_hbt'):
        src = exclude_hbt(src, cfg.get('exclude_hbt_evidence', ''))
    if cfg.get('hbt_separate_block'):
        src = hbt_separate_block(src, cfg.get('hbt_separate_block_evidence', ''))
    src = facts_mod.apply_recording(src, cfg)   # facts.hb_unit (lane facts): SNIRF dataUnit or path-length note
    return fix_length_unit(src, cfg)


def pair_by_time(items, rx, max_gap_s):
    """Subject grouping for releases whose file names carry no subject ID, only an acquisition date and start time
    (one file per task folder per person): items = [(task, path)]; rx captures (yyyymmdd, hhmmss). Within each date the
    files of every task are matched in start-time order. Refuses (ValueError) unless every date has the same number
    of files per task, every matched file lies within max_gap_s of its partner and is nearer to it than to any other
    session of that date. Returns one group number (1..N, in time order) per item."""
    import datetime as _dt
    when = []
    for task, path in items:
        m = re.search(rx, path)
        if not m:
            raise ValueError(f'subject_pair_by_time: regex does not match {os.path.basename(path)}')
        when.append(_dt.datetime.strptime(m.group(1) + m.group(2), '%Y%m%d%H%M%S'))
    tasks = sorted({t for t, _ in items})
    by = defaultdict(lambda: defaultdict(list))
    for i, (t, _) in enumerate(items):
        by[when[i].date()][t].append(i)
    groups = []
    for day in sorted(by):
        lists = [sorted(by[day][t], key=lambda i: when[i]) for t in tasks]
        if len({len(x) for x in lists}) != 1:
            raise ValueError(f'subject_pair_by_time: unequal file counts per task on one date ({[len(x) for x in lists]})')
        anchor = lists[0]
        for k in range(len(anchor)):
            g = [x[k] for x in lists]
            for j in g[1:]:
                gap = abs((when[j] - when[anchor[k]]).total_seconds())
                if gap > max_gap_s:
                    raise ValueError(f'subject_pair_by_time: matched files {gap / 60:.0f} min apart (max {max_gap_s / 60:.0f})')
                near = min(anchor, key=lambda a: abs((when[j] - when[a]).total_seconds()))
                if near != anchor[k]:
                    raise ValueError('subject_pair_by_time: a file is nearer to another session of the same date')
            groups.append(g)
    groups.sort(key=lambda g: min(when[i] for i in g))
    out = [0] * len(items)
    for n, g in enumerate(groups, 1):
        for i in g:
            out[i] = n
    return out


def expand_epochs(recs, cfg, resolve):
    """One planned recording per epoch of each release file (cfg `epochs`, see readers_epochs): part = {'epoch': 0-based
    index, 'epoch_label': label}; the run entity comes from cfg epochs.entities (e.g. {"run": "{epoch_label}"})."""
    out = []
    for r in recs:
        keys = epoch_keys(resolve(r['path']), cfg['epochs'])
        # a key may carry extra part fields (potato_blocks: cell, block, condition) for the entity templates
        out += [dict(r, part={'epoch': k[0], 'epoch_label': k[1], **(k[2] if len(k) > 2 else {})}, fp=None)
                for k in keys]
    return out


def mne_check(path, n_times=None):
    try:
        import mne
        mne.set_log_level('ERROR')
        raw = mne.io.read_raw_snirf(path, preload=False, verbose='ERROR')
        if n_times is not None and int(raw.n_times) != int(n_times):
            # MNE reads a transposed array without error (review figshare_28904942): the sample count must match
            return {'mne_ok': False, 'mne_n_times': int(raw.n_times), 'mne_n_ch': len(raw.ch_names),
                    'mne_error': f'MNE n_times {raw.n_times} != {n_times} samples in the time vector'}
        return {'mne_ok': True, 'mne_n_times': int(raw.n_times), 'mne_n_ch': len(raw.ch_names)}
    except Exception as ex:  # noqa: BLE001
        return {'mne_ok': False, 'mne_error': type(ex).__name__ + ': ' + str(ex)[:160]}



# participants_csv columns that may never be carried, whatever the config says (acquisition date/time, device serials)
PARTICIPANTS_DENY = re.compile(r'(?i)date|serial|birth|\bdob\b|^\s*(time|clock|time ?stamp)\s*$|device|address|phone|e-?mail|'
                               r'^\s*(first|last|full|sur)?[ _]?name\s*$')


def participants_table_rows(path, pc):
    """Rows (dicts header -> cell text) of a release participant table for config participants_csv: csv/tsv, or xlsx
    (pc['sheet'] name or index, default the first sheet; first non-empty row = header). Only the id column and the
    columns listed in pc['cols'] are returned (allow-list). A listed column whose name looks like a date, time, serial
    or identity field, or that holds a date/time cell, raises ValueError: those are never carried."""
    import datetime as _dt
    keep = [pc['id_col']] + list(pc['cols'])
    for c in pc['cols']:
        if PARTICIPANTS_DENY.search(str(c)) or PARTICIPANTS_DENY.search(str(pc['cols'][c])):
            raise ValueError(f'participants_csv column {c!r} is a date/time/serial/identity field: never carried')
    if str(path).lower().endswith(('.xlsx', '.xlsm')):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sh = pc.get('sheet', 0)
        ws = wb.worksheets[sh] if isinstance(sh, int) else wb[sh]
        rows = [r for r in ws.iter_rows(values_only=True) if any(v not in (None, '') for v in r)]
        wb.close()
        if not rows:
            return []
        head = [str(h).strip() if h is not None else '' for h in rows[0]]
        missing = [c for c in keep if c and c not in head]
        if missing:
            raise ValueError(f'participants_csv columns not in the sheet header: {missing}')
        out = []
        for r in rows[1:]:
            d = {}
            for c in keep:
                if not c:
                    continue
                v = r[head.index(c)] if head.index(c) < len(r) else None
                if isinstance(v, (_dt.datetime, _dt.date, _dt.time, _dt.timedelta)):
                    raise ValueError(f'participants_csv column {c!r} holds a date/time cell: never carried')
                if isinstance(v, float) and v.is_integer():
                    v = int(v)
                d[c] = '' if v is None else str(v).strip()
            out.append(d)
        return out
    import io as _io
    txt = open(path, encoding='utf-8-sig', errors='replace').read()
    # pc['sep']: delimiter stated by the dataset config (e.g. ';' for European csv exports); else tab vs comma
    dl = pc.get('sep') or ('\t' if txt.count('\t') > txt.count(',') else ',')
    na_ = {str(x) for x in (pc.get('na_values') or [])}   # missing-value codes of the release table (e.g. 'NA')
    return [{c: ('' if str(r_.get(c, '')).strip() in na_ else r_.get(c, '')) for c in keep}
            for r_ in csv.DictReader(_io.StringIO(txt), delimiter=dl)]

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--id', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--config')
    ap.add_argument('--commit', default='unknown')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()
    plan = load_plan(a.id)
    row = load_row(plan['cid'])
    cfg = json.load(open(a.config)) if a.config and os.path.exists(a.config) else {}
    facts_mod.merge_file(cfg, a.id)
    facts_mod.apply_config(cfg)   # facts block (lane facts): wavelengths with provenance; validates every fact
    row = apply_row_override(row, cfg)
    if not cfg.get('wavelengths'):
        # device wavelengths stated by the source metadata or the paper (census fields): hemoglobin-only exports
        # carry none, and MNE's SNIRF reader refuses files without probe wavelengths
        for k, src_k in (('wavelengths', 'wavelengths_src'), ('wavelengths_paper', 'wavelengths_paper_src')):
            v = str(row.get(k) or '')
            nums = [float(x) for x in re.findall(r'\d{3,4}(?:\.\d+)?', v) if 600 <= float(x) <= 1000]
            if k == 'wavelengths_paper' and row.get('paper_link_confidence') != 'confirmed':
                continue     # a candidate (unconfirmed) paper may describe another study (review mendeley_vmg9jp4hgc)
            if len(nums) >= 2 and v.strip().lower() != 'unknown':
                cfg['wavelengths'] = nums
                cfg['wavelengths_evidence'] = f"{'source metadata' if k == 'wavelengths' else 'paper'}: {(row.get(src_k) or '')[:80]}"
                break
    meas = load_measure(plan['cid'])
    fmt, recs, by = select_recordings(meas, cfg)
    if (fmt in ('snirf', 'nirs') or (fmt == 'nirx' and cfg.get('enumerate_nirx'))) and not cfg.get('no_enumerate'):
        recs, by['added_from_listing'], by['listing_copies'] = add_census_gaps(recs, fmt, (plan.get('local_path') if plan.get('local_path') and os.path.isdir(plan['local_path']) else row['local_path']), a.work, cfg,
                                                                              known=[x.get('path') for x in meas.get('recordings', []) if x.get('path')])
    if fmt == 'table' and cfg.get('list_archive_members'):
        recs, by['added_from_archive_listing'] = add_archive_members(
            recs, (plan.get('local_path') if plan.get('local_path') and os.path.isdir(plan['local_path'])
                   else row['local_path']), a.work, cfg)
    os.makedirs(a.work, exist_ok=True)
    if os.path.exists(a.out) and os.listdir(a.out):
        print(f'CONVERT_FAIL output exists and is not empty: {a.out}')
        return 2
    os.makedirs(a.out, exist_ok=True)
    if not recs:
        print(f'CONVERT_FAIL no snirf/nirs/nirx recordings in the census record (formats {dict(by)})')
        return 3
    if cfg.get('reader') == 'hitachi_csv':
        grp = {}
        for r in recs:
            inner = inner_path(r['path'])
            m = HITACHI_RX.match(os.path.basename(inner))
            # files named <key>_Probe<n>_<Oxy|Deoxy|Total>.csv are merged per run; any other Hitachi export is one run
            key = r['path'][: len(r['path']) - len(os.path.basename(inner))] + m.group('key') if m else \
                re.sub(r'(?i)\.csv$', '', r['path'])
            grp.setdefault(key, []).append(r['path'])
        recs = [{'format': 'table', 'path': k + '.csv', 'files': sorted(v), 'fp': None} for k, v in sorted(grp.items())]
    elif cfg.get('group'):
        # one recording released as several files (oxy + deoxy [+ events]): grouped by the key of group.key_regex
        krx = re.compile(cfg['group']['key_regex'])
        grp = {}
        for r in recs:
            m = krx.search(r['path'])
            if m:
                key_ = m.group('key') if 'key' in krx.groupindex else ''.join(g for g in m.groups() if g)
                if r['path'] not in grp.setdefault(key_, []):
                    grp[key_].append(r['path'])
        for k, v in grp.items():
            # release files of the recording the census did not list as tables (e.g. the event file): re.sub on the
            # first grouped path
            for frm, to in cfg['group'].get('add_files') or []:
                extra = re.sub(frm, to, sorted(v)[0])
                if extra not in v:
                    v.append(extra)
        recs = [{'format': 'table', 'path': sorted(v)[0], 'files': sorted(v), 'fp': None} for k, v in sorted(grp.items())]
    if cfg.get('expand'):
        # one release file holds several recordings (cell array subject x task, HDF5 group per participant): one
        # planned recording per index combination; the reader formats its variable paths with the 0-based indices
        import itertools
        axes0 = cfg['expand']['axes']

        def _axes(path):
            # expand.axes_by_regex {regex on the release path: {axis: n}}: files of one release hold different numbers
            # of recordings (e.g. a 52-element and a 42-element struct array); the first matching regex wins
            for rx_, ov in (cfg['expand'].get('axes_by_regex') or {}).items():
                if re.search(rx_, path):
                    return dict(axes0, **ov)
            return axes0
        recs = [dict(r, part=dict(zip(ax_, combo)), fp=None) for r in recs for ax_ in [_axes(r['path'])]
                for combo in itertools.product(*[(list(v) if isinstance(v, list) else range(int(v))) for v in ax_.values()])]
    root = (plan.get('local_path') if plan.get('local_path') and os.path.isdir(plan['local_path']) else row['local_path'])
    st = Stager(root, a.work)
    if cfg.get('epochs'):
        # epoch-only release (lane 9 E): every epoch (trial segment) of a file is its own planned recording -> its own
        # run; segments are never concatenated
        recs = expand_epochs(recs, cfg, lambda v: st.resolve_many([v])[v])
    if cfg.get('nirstoolbox'):
        # NIRS-toolbox .mat: one planned recording per nirs.core.Data object (labels read from each object)
        parts_ = ntb_expand_parts([st.resolve_many([r['path']])[r['path']] for r in recs], cfg['nirstoolbox'])
        recs = [dict(r, part=pt, fp=None) for r, ps in zip(recs, parts_) for pt in ps]
    if a.limit:
        recs = recs[: a.limit]
    csub = census_subject_fn()
    ctx = re.findall(r'[A-Za-z]{3,}', ' '.join(row.get(k) or '' for k in (
        'dataset_title', 'description_short', 'tasks', 'paradigm', 'device', 'repository', 'creators', 'paper_title',
        'paper_link_title', 'url', 'conditions', 'population', 'institution', 'clinical_condition', 'position_label',
        'units', 'participants_paper_src', 'age_mean_paper_src', 'age_range_paper_src', 'sex_split_paper_src')))
    here = os.path.dirname(os.path.abspath(__file__))
    tmpl = re.findall(r'[A-Za-z]{3,}', ''.join(open(os.path.join(here, f), encoding='utf-8').read()
                                              for f in ('dataset_text.py', 'bids_writer.py', 'readers.py',
                                                        'readers_vendor.py', 'readers_table.py', 'readers_artinis.py',
                                                        'readers_shimadzu_omm.py', 'readers_cobi.py', 'readers_lumo.py')))
    ctx += tmpl + [str(k) for k in (meas.get('exts') or {})]     # our own template words and file extensions
    ctx += [str(cfg.get('task') or '')] + re.findall(r'[A-Za-z]{3,}', str(cfg.get('task_regex') or ''))
    lab = Labeler(ctx)
    # census task labels from title/description keywords are guesses (a review found a wrong 'motorimagery'):
    # only labels the census read from file names / BIDS entities are used; otherwise 'unknown' unless configured
    default_task = cfg.get('task') or (bw.slug((row.get('tasks') or '').split(';')[0], 'unknown')
                                       if str(row.get('tasks_src', '')).startswith('BIDS task entity') else 'unknown')
    # ---- plan names
    planned = []
    for r in recs:
        e = entities(r['path'], cfg, csub(r['path'].replace('!', '/')))
        if r.get('part') is not None:
            pv = {k: (v + 1 if isinstance(v, int) else v) for k, v in r['part'].items()}   # 1-based in labels
            ents_ = (cfg.get('expand') or cfg.get('epochs') or cfg.get('nirstoolbox') or {}).get('entities') or {}
            for k_, tmpl in ents_.items():
                e[k_] = str(tmpl).format(**pv)
            if 'sub' in ents_:
                e['_sub_rule'] = 'regex'
                e.pop('_cand', None)
            for rx_, sl in ((cfg.get('expand') or {}).get('sub_labels_by_regex') or {}).items():
                # the release's own participant code of element k (e.g. DATA(k).name), listed in the config in element
                # order with its evidence: {regex on the path: {'axis': <axis>, 'labels': [code of element 0, 1, ...]}}
                if re.search(rx_, r['path']):
                    e['sub'] = str(sl['labels'][int(r['part'][sl['axis']])])
                    e['_sub_rule'] = 'regex'
                    e.pop('_cand', None)
                    break
        sub = lab(e['sub'], bids=e.get('_sub_rule') == 'bids')
        ses = bw.slug(e['ses']) if e.get('ses') else None
        task = bw.slug(task_from_conditions(r, cfg) or e.get('task') or default_task)
        acq = bw.slug(e['acq']) if e.get('acq') else None
        run = int(e['run']) if e.get('run', '').isdigit() else None
        planned.append({'rec': r, 'sub': sub, 'ses': ses, 'task': task, 'acq': acq, 'run': run,
                        'sub_rule': e.get('_sub_rule'), '_cand': e.get('_cand'), '_raw_sub': e['sub'],
                        '_map_tokens': e.get('_map_tokens')})
    # recordings without a BIDS/census subject: pick the grouping (folder, first stem token, stem) whose number of
    # distinct subjects is closest to the census measured participant count (ties -> folder), or cfg subject_from
    cands = [p for p in planned if p['sub_rule'] == 'folder']
    if cands:
        try:
            target = int(float(row.get('subjects_measured') or row.get('participants') or 0))
        except ValueError:
            target = 0
        choice = cfg.get('subject_from')
        order = ['census', 'folder', 'folder_up', 'stem_token', 'stem']
        if not choice:
            opts = []
            for k in order:
                if not all(k in p['_cand'] for p in cands):
                    continue
                n = len({p['_cand'][k] for p in cands})
                default = 0 if k == ('census' if all('census' in p['_cand'] for p in cands) else 'folder') else 1
                opts.append((abs(n - target) if target else default, order.index(k), k))
            choice = min(opts)[2]
        lab.map.clear()
        lab.tokens.clear()
        for p in planned:
            raw = p['_cand'].get(choice, p['_cand']['folder']) if p['sub_rule'] == 'folder' else p['_raw_sub']
            p['sub'] = lab(raw, bids=p['sub_rule'] == 'bids')
            if p['sub_rule'] == 'folder':
                p['sub_rule'] = 'auto:' + choice
    for p in planned:
        for tk in p.get('_map_tokens') or []:
            if not SAFE_LABEL.match(bw.slug(tk, 'x')):
                lab.add_tokens(tk)     # folder/file names of mapped recordings stay out of the tree (privacy gate)
    if cfg.get('task_from_conditions'):
        nomatch = sum(1 for p in planned if task_from_conditions(p['rec'], cfg) is None)
        if nomatch:
            cfg.setdefault('_notes', []).append(f'{nomatch} recordings matched no task_from_conditions marker set')
    pbt = cfg.get('subject_pair_by_time')
    if pbt:
        # file names without subject IDs: one file per task folder per person, matched by date + start time (strict)
        grp = pair_by_time([(p['task'], inner_path(p['rec']['path'])) for p in planned], pbt['regex'],
                           float(pbt.get('max_gap_min', 45)) * 60)
        lab.map.clear()
        for p, g in zip(planned, grp):
            p['sub'] = lab(f'p{g:03d}')
            p['sub_rule'] = 'pair_by_time'
    groups = defaultdict(list)
    for p in planned:
        groups[(p['sub'], p['ses'], p['task'], p['acq'])].append(p)
    for k, items in groups.items():
        if len(items) > 1 and any(p['run'] is None for p in items) or \
                len({p['run'] for p in items}) < len(items):
            for i, p in enumerate(sorted(items, key=lambda x: x['rec']['path']), 1):
                p['run'] = i
    report = {'id': a.id, 'cid': plan['cid'], 'format': fmt, 'formats_seen': dict(by), 'n_selected': len(recs),
              'recordings': [], 'errors': [], 'subject_rules': dict(Counter(p['sub_rule'] for p in planned))}
    optodes_done = {}
    part_extra = {}
    n_ok = 0
    # stage in batches per archive to bound scratch use
    nirx_ext = ['.hdr', '.wl1', '.wl2', '.wl3', '.evt']
    for i, p in enumerate(planned):
        r = p['rec']
        stem = f"sub-{p['sub']}" + (f"_ses-{p['ses']}" if p['ses'] else '') + f"_task-{p['task']}" + \
               (f"_acq-{p['acq']}" if p['acq'] else '') + (f"_run-{p['run']}" if p['run'] is not None else '')
        ddir = os.path.join(a.out, f"sub-{p['sub']}", *( [f"ses-{p['ses']}"] if p['ses'] else []), 'nirs')
        os.makedirs(ddir, exist_ok=True)
        out_snirf = os.path.join(ddir, stem + '_nirs.snirf')
        rr = {'bids': os.path.relpath(out_snirf, a.out), 'format': fmt}
        lp = None
        # file extensions of the converted source files (README inventory: converted table/mat/fif sources are not
        # "other files"); no source path is kept
        rr['src_exts'] = [os.path.splitext(inner_path(f_))[1].lower().lstrip('.') for f_ in (r.get('files') or [r['path']])]
        try:
            if fmt == 'nirx':
                vps = st.siblings(r['path'], nirx_ext)
                loc = st.resolve_many(vps)
                d = os.path.join(a.work, 'nirx', f'{i:05d}')
                os.makedirs(d, exist_ok=True)
                for v, lp in loc.items():
                    ext = os.path.splitext(v)[1].lower()
                    link = os.path.join(d, 'rec' + ext)
                    if not os.path.exists(link):
                        os.symlink(lp, link)
                src = read_nirx(os.path.join(d, 'rec.hdr'), marker_pairs=bool(cfg.get('nirx_marker_pairs')))
                write_snirf(prepare(src, cfg, r['path']), out_snirf, p['sub'])
            elif r.get('files'):
                loc = st.resolve_many(r['files'])
                if cfg.get('reader') == 'cobi_nir':
                    # fNIR Devices COBI Studio: the .nir light file + its _Mark<k>.mrk marker files (group.add_files)
                    src = read_cobi_nir([loc[f] for f in r['files']], names={loc[f]: f for f in r['files']})
                elif cfg.get('reader') == 'lumo':
                    # Gowerlabs .LUMO folder (grouped by group.key_regex): the reader gets {file name: staged copy}
                    src = read_lumo({os.path.basename(inner_path(f)): loc[f] for f in r['files']})
                elif cfg.get('reader') == 'arrays':
                    # one recording released as several .mat files (group.key_regex): variables merged by read_arrays
                    src = read_arrays([loc[f] for f in sorted(r['files'])], cfg['arrays'])
                elif cfg.get('group'):
                    # roles are matched on the release paths; the reader gets the staged local copies
                    lp_by = {loc[f]: f for f in r['files']}
                    g_ = dict(cfg['group'])
                    src = read_group([loc[f] for f in r['files']], {'group': g_}, names=lp_by)
                else:
                    src = read_hitachi_csv([loc[f] for f in r['files']])
                for tok in src.meta.pop('_forbidden', []) or []:
                    for w in re.split(r'[^A-Za-z0-9]+', str(tok)):
                        if len(w) >= 4 and not w.isdigit() and w.lower() not in TOKEN_STOP and not SAFE_LABEL.match(w) \
                                and w.lower() not in lab.context:
                            lab.tokens.add(w)
                if src.meta.get('_participant'):
                    part_extra.setdefault(p['sub'], src.meta['_participant'])
                src.meta.pop('_participant', None)
                if cfg.get('sidecar_meta'):   # device fields stated by the release (was dropped here, dans_zym_vewk)
                    src.meta.update(cfg['sidecar_meta'])
                write_snirf(prepare(src, cfg, r['path']), out_snirf, p['sub'])
                rr['source_files'] = len(r['files'])
            else:
                lp = st.resolve_many([r['path']])[r['path']]
                if fmt == 'snirf':
                    src = read_snirf(lp)
                    if cfg.get('data_type_override'):
                        # dataset config with evidence (the source sidecar or README states the real data type)
                        nov = apply_type_override(src.channels, cfg['data_type_override'])
                        src.notes.append(f"measurementList dataType of {nov} channels set to "
                                         f"{cfg['data_type_override'].get('dataType')}"
                                         f"{('/' + cfg['data_type_override']['dataTypeLabel']) if cfg['data_type_override'].get('dataTypeLabel') else ''} "
                                         f"({cfg['data_type_override'].get('evidence', 'dataset config')}); values unchanged")
                    if cfg.get('exclude_hbt') or cfg.get('hbt_separate_block'):
                        raise ValueError('exclude_hbt / hbt_separate_block are not implemented for SNIRF sources '
                                         '(sanitized copy)')
                    if (cfg.get('facts') or {}).get('hb_unit'):
                        raise ValueError('facts.hb_unit is not implemented for SNIRF sources (sanitized copy)')
                    rr['edits'] = sanitized_copy(lp, out_snirf, p['sub'], cfg.get('length_unit'),
                                                 force_unit=cfg.get('length_unit_override'),
                                                 data_type_override=cfg.get('data_type_override'))
                    if rr['edits'].get('transposed_data'):
                        src.notes.append('dataTimeSeries stored channel x time in the source is written time x channel '
                                         '(SNIRF layout); values unchanged')
                    rr['events_src_raw'], rr['events_src_unique'] = source_event_rows(lp)
                elif fmt == 'table':
                    rd = cfg.get('reader', 'table')
                    if rd == 'homer_mat':
                        src = read_homer_mat(lp, stim_from_aux=bool(cfg.get('stim_from_aux')),
                                             aux_columns=cfg.get('aux_columns'), aux_threshold=cfg.get('aux_threshold'))
                    elif rd == 'arrays':
                        src = read_arrays(lp, cfg['arrays'], part=r.get('part'))
                    elif rd == 'nirstoolbox':
                        src = read_nirstoolbox(lp, cfg['ntb'], part=r.get('part'))
                    elif rd == 'mne_fif':
                        src = read_mne_fif(lp, kind_map=cfg.get('fif_kind_map'))
                    elif rd == 'nirstoolbox_mat':
                        src = read_ntb_objects(lp, cfg['nirstoolbox'], r['part'])
                    elif rd == 'epochs':
                        comp_ = None
                        if cfg['epochs'].get('companion'):
                            # header file next to the data file (potato_blocks: data_X.mat -> hdata_X.mat)
                            cv_ = re.sub(cfg['epochs']['companion'][0], cfg['epochs']['companion'][1], r['path'])
                            if cv_ == r['path']:
                                raise ValueError('epochs.companion regex does not match the data file path')
                            comp_ = st.resolve_many([cv_])[cv_]
                        src = read_epoch(lp, cfg['epochs'], r['part'], companion=comp_)
                    else:
                        src = VENDOR[rd](lp, **(cfg.get('reader_kw') or {})) if rd != 'table' else read_table(lp, cfg['table'])
                    if src.meta.get('_participant'):
                        part_extra.setdefault(p['sub'], src.meta['_participant'])
                    src.meta.pop('_participant', None)
                    for tok in src.meta.pop('_forbidden', []) or []:
                        for w in re.split(r'[^A-Za-z0-9]+', str(tok)):
                            if len(w) >= 4 and not w.isdigit() and w.lower() not in TOKEN_STOP \
                                    and not SAFE_LABEL.match(w) and w.lower() not in lab.context:
                                lab.tokens.add(w)
                    if cfg.get('sidecar_meta'):
                        src.meta.update(cfg['sidecar_meta'])
                    write_snirf(prepare(src, cfg, r['path']), out_snirf, p['sub'])
                else:
                    src = read_homer_nirs(lp, stim_from_aux=bool(cfg.get('stim_from_aux')),
                                          aux_columns=cfg.get('aux_columns'), aux_threshold=cfg.get('aux_threshold'))
                    if cfg.get('stim_copy_prefix'):
                        pre0 = _copy_prefix(r['path'], cfg) or ''
                        for s_ in src.stims:
                            s_.name = pre0 + s_.name
                        for cp in r.get('_stim_copies') or []:
                            cl = st.resolve_many([cp])[cp]
                            cr = read_homer_nirs(cl)
                            if not (np.array_equal(cr.data, src.data) and np.array_equal(cr.time, src.time)):
                                raise ValueError('stim copy differs in signal from the kept recording')
                            for s_ in cr.stims:
                                s_.name = (_copy_prefix(cp, cfg) or '') + s_.name
                                src.stims.append(s_)
                        rr['stim_copies_merged'] = len(r.get('_stim_copies') or [])
                        if rr['stim_copies_merged']:
                            src.notes.append('the release holds this recording twice with the same signal and two event '
                                             'codings; both stim sets are kept, trial_type prefixed by the release copy '
                                             f"({', '.join(sorted(set((cfg.get('stim_copy_prefix') or {}).values())))})")
                    write_snirf(prepare(src, cfg, r['path']), out_snirf, p['sub'])
            if src.n_times < 2:
                raise ValueError('zero-size recording: fewer than 2 samples in the source file')
            # hbt_separate_block: every data block is re-read so the round trip compares every channel
            out = read_snirf_all_blocks(out_snirf) if cfg.get('hbt_separate_block') else read_snirf(out_snirf)
            out.meta.update({k: v for k, v in src.meta.items() if not k.startswith('_')})
            for s_out, s_src in zip(out.stims, src.stims):
                s_out.duration_known = s_src.duration_known
            cmp_ = compare(src, out)
            # single-file table sources only (file groups / NIRx have no single source path: lp is unset there)
            if fmt == 'table' and cfg.get('reader', 'table') == 'table' and not r.get('files'):
                check_source_rows(cmp_, lp, cfg['table'], out.n_times)
            rr.update(cmp_)
            rr.update(mne_check(out_snirf))
            rr['notes'] = src.notes
            if src.meta.get('_regular_time_from_frame'):
                rr['regular_time_from_frame'] = src.meta['_regular_time_from_frame']
            # sidecars
            side = bw.nirs_sidecar(out, p['task'], cfg.get('sidecar_extra'))
            side.update(facts_mod.sidecar(cfg))
            if cfg.get('epochs'):
                # one released epoch per file (BIDS RecordingType epoched + EpochLength)
                side['RecordingType'] = 'epoched'
                side['EpochLength'] = side['RecordingDuration']
            bw.write_json(os.path.join(ddir, stem + '_nirs.json'), side)
            h, rows = bw.channels_rows(out)
            if fmt == 'snirf' and r['path'].endswith('_nirs.snirf'):
                sc_ = source_bids_tsv(st, r['path'], '_channels.tsv')
                if sc_:
                    h, rows, nm_ = bw.merge_source_channels(h, rows, sc_)
                    rr['channels_from_source'] = nm_
                sj_ = source_bids_json(st, r['path'], '_nirs.json')
                if sj_:
                    keep = {k: v for k, v in sj_.items() if k not in side and k not in (
                        'TaskName', 'SamplingFrequency', 'NIRSChannelCount', 'NIRSSourceOptodeCount',
                        'NIRSDetectorOptodeCount', 'RecordingDuration')}
                    if keep:
                        side.update(keep)
                        bw.write_json(os.path.join(ddir, stem + '_nirs.json'), side)
                        rr['nirs_json_from_source'] = sorted(keep)
                if rr.get('channels_from_source'):
                    # counts follow the merged channels.tsv (types/short flags stated by the source)
                    ty_ = [x[h.index('type')] for x in rows]
                    side['NIRSChannelCount'] = sum(t_ != 'MISC' for t_ in ty_)
                    if any(t_ == 'MISC' for t_ in ty_):
                        side['MiscChannelCount'] = sum(t_ == 'MISC' for t_ in ty_)
                    else:
                        side.pop('MiscChannelCount', None)
                    if 'short_channel' in h:
                        side['ShortChannelCount'] = sum(str(x[h.index('short_channel')]).strip().lower() == 'true'
                                                        for x in rows)
                    bw.write_json(os.path.join(ddir, stem + '_nirs.json'), side)
            if side.get('ShortChannelCount') and 'short_channel' not in h:
                # BIDS needs a short_channel column with ShortChannelCount; the source states a count but not which
                # channels are short: keep the count as a note instead of guessing the channels
                side['ShortChannelCountNote'] = (f"the source sidecar states ShortChannelCount {side.pop('ShortChannelCount')}"
                                                 '; which channels are short is not stated in the source')
                bw.write_json(os.path.join(ddir, stem + '_nirs.json'), side)
                rr.setdefault('notes', []).append('ShortChannelCount moved to ShortChannelCountNote (no short_channel column)')
            rows = facts_mod.channels_units(h, rows, cfg)
            bw.write_tsv(os.path.join(ddir, stem + '_channels.tsv'), h, rows)
            est = {}
            h, rows = bw.events_rows(out, est)
            rr['events_stats'] = est
            # config source_events_tsv: false -> build events.tsv from the SNIRF stim groups even when the source is BIDS
            # (ds008798: the source events.tsv gives onsets in samples)
            src_ev = source_events_tsv(st, r['path']) if fmt == 'snirf' and cfg.get('source_events_tsv', True) else None
            if src_ev is not None:
                # BIDS source: its events.tsv is the curated event list (copied as is; the SNIRF stim stays in the file)
                h, rows = src_ev
                try:
                    oi = h.index('onset')
                    son = np.array(sorted({float(x[0]) - float(out.time[0]) for st_ in out.stims
                                           for x in np.atleast_2d(np.asarray(st_.data, dtype=float)) if np.asarray(st_.data).size and len(x) >= 3}))
                    tol = 1.0 / max(out.sampling_frequency(), 1e-9)
                    rr['events_tsv_onsets_in_stim'] = int(sum(1 for x in rows if son.size and
                                                          np.min(np.abs(son - float(x[oi]))) <= tol))
                except Exception:  # noqa: BLE001
                    rr['events_tsv_onsets_in_stim'] = None
                rr['events_from'] = 'source_events_tsv'
                rr['events_src_tsv'] = len(rows)
                rr['events_expected'] = len(rows)
            else:
                rr['events_from'] = 'snirf_stim' if fmt == 'snirf' else 'reader_stim'
                # expected = independent HDF5 count for SNIRF sources; reader count minus repeats for converted formats
                rr['events_expected'] = rr['events_src_unique'] if fmt == 'snirf' else \
                    est['raw_rows'] - est['duplicate_rows']
            ext = external_events(st, r['path'], cfg, out, p['task'], stem) \
                if (cfg.get('events_file') or cfg.get('events_fixed')) else None
            if ext is not None and (not rows or (cfg.get('events_file') or {}).get('replace_stim')
                                    or cfg.get('events_fixed_replace_stim')):
                # events stated by another release file / the release schedule (dataset config with evidence);
                # the SNIRF stim groups stay as in the source
                h, rows, rr['events_expected'], rr['events_from'] = ext
                rr['events_replaced_stim_rows'] = est.get('raw_rows', 0)
                rr['notes'] = list(rr.get('notes') or []) + [cfg.get('events_source_note') or
                                                             f"events.tsv from {rr['events_from']} (dataset config)"]
            if rows and wants_event_columns(cfg):
                h, rows, hit_ = events_columns_from(root, cfg, h, rows)
                rr['events_columns_from'] = hit_
                if not hit_:
                    raise ValueError('events_columns_from: no unique release event table matches this recording')
            tmap_ = cfg.get('trial_type_map') or {}
            if rows and tmap_ and 'trial_type' in h and rr.get('events_from') != 'source_events_tsv':
                # SNIRF sources keep their stim names in the file; events.tsv gets the configured spelling (ds008798)
                ti_ = h.index('trial_type')
                rows = [list(x[:ti_]) + [tmap_.get(str(x[ti_]), x[ti_])] + list(x[ti_ + 1:]) for x in rows]
            rr['events_tsv'] = len(rows)
            # largest onset / onset+duration in s and unparsable onsets (gate: values far beyond the recording mean a
            # wrong unit, e.g. samples; ds008798 source onsets and durations were in samples)
            oi_ = h.index('onset') if 'onset' in h else 0
            di_ = h.index('duration') if 'duration' in h else None
            ons_, ends_, bad_ = [], [], 0
            for x in rows:
                try:
                    o_ = float(x[oi_])
                except (TypeError, ValueError, IndexError):
                    bad_ += 1
                    continue
                ons_.append(o_)
                try:
                    ends_.append(o_ + float(x[di_])) if di_ is not None else None
                except (TypeError, ValueError, IndexError):
                    pass
            rr['events_max_onset_s'] = max(ons_ + ends_) if (ons_ or ends_) else None
            rr['events_min_onset_s'] = min(ons_) if ons_ else None
            rr['events_onset_unparsable'] = bad_
            if rows:
                bw.write_tsv(os.path.join(ddir, stem + '_events.tsv'), h, rows)
            okey = (p['sub'], p['ses'])
            pos_sig = (out.pos_dim, None if out.source_pos is None else np.round(out.source_pos, 6).tobytes())
            if okey not in optodes_done:
                h, rows = bw.optodes_rows(out)
                ost = f"sub-{p['sub']}" + (f"_ses-{p['ses']}" if p['ses'] else '')
                bw.write_tsv(os.path.join(ddir, ost + '_optodes.tsv'), h, rows)
                csj = dataset_text.coordsystem(out, row, cfg)
                scs = source_bids_sidecar(st, r['path'], ost + '_coordsystem.json', p) if fmt == 'snirf' else None
                if scs and out.pos_dim == 3:
                    # the source BIDS states the frame: keep its statement (system, units, description)
                    lu = (out.length_unit or '').strip()
                    for k_ in ('NIRSCoordinateSystem', 'NIRSCoordinateUnits', 'NIRSCoordinateSystemDescription',
                               'NIRSCoordinateProcessingDescription'):
                        if not scs.get(k_):
                            continue
                        if k_ == 'NIRSCoordinateUnits' and lu and scs[k_] != lu:
                            # optodes.tsv holds the SNIRF positions in the SNIRF LengthUnit: a source sidecar unit
                            # that disagrees with it is not taken (a review found m in the sidecar, mm in the data)
                            rr.setdefault('notes', []).append(f'source coordsystem unit {scs[k_]} differs from SNIRF LengthUnit {lu}; LengthUnit kept')
                            continue
                        if k_.startswith('NIRSCoordinateSystem') and (cfg.get('coord_system') or cfg.get('coord_description')):
                            continue         # reviewed dataset config wins
                        csj[k_] = scs[k_]
                    rr['coordsystem_from_source'] = True
                if cfg.get('optodes_from_source') and fmt == 'snirf':
                    # the source BIDS optodes.tsv + coordsystem.json describe the positions in the stated frame; the
                    # SNIRF probe positions are another frame (review dryad_crjdfn3g9): both files are taken from the
                    # source when the optode names agree
                    so_ = source_bids_sidecar(st, r['path'], None, p, suffix='_optodes.tsv', raw=True)
                    sc2 = source_bids_sidecar(st, r['path'], None, p)
                    if so_ and sc2:
                        rd_ = [x for x in csv.reader(so_.splitlines(), delimiter='\t') if x]
                        if rd_ and 'name' in rd_[0] and {x[rd_[0].index('name')] for x in rd_[1:]} == {x[0] for x in rows}:
                            hh_ = rd_[0]
                            bb_ = [[('n/a' if str(v).strip().lower() in ('nan', '') else v) for v in x] for x in rd_[1:]]
                            ix_ = [hh_.index(k) for k in ('x', 'y', 'z') if k in hh_]
                            if any(x[i] == 'n/a' for x in bb_ for i in ix_) and 'template_x' not in hh_:
                                # BIDS: n/a coordinates need template_x/y/z columns (none stated by the source: n/a)
                                hh_ = hh_ + ['template_x', 'template_y', 'template_z']
                                bb_ = [x + ['n/a', 'n/a', 'n/a'] for x in bb_]
                            bw.write_tsv(os.path.join(ddir, ost + '_optodes.tsv'), hh_, bb_)
                            csj = {k: v for k, v in sc2.items()}
                            rr['optodes_from_source'] = True
                bw.write_json(os.path.join(ddir, ost + '_coordsystem.json'), csj)
                optodes_done[okey] = pos_sig
            elif optodes_done[okey] != pos_sig:
                rr['optodes_differ_from_first_run'] = True
            rr['fs'] = side['SamplingFrequency']
            rr['duration_s'] = side['RecordingDuration']
            rr['pos_dim'] = out.pos_dim
            rr['n_channels'] = len(out.channels)
            rr['types'] = dict(Counter(c.bids_type() for c in out.channels))
            rr['ok'] = bool(cmp_['ok'] and rr['events_tsv'] == rr['events_expected'])
            if rr['ok'] and fmt in ('nirs', 'nirx') and not rr.get('mne_ok'):
                rr['ok'] = False
                rr['error'] = 'MNE cannot read the output SNIRF: ' + str(rr.get('mne_error'))[:200]
            n_ok += rr['ok']
        except Exception as ex:  # noqa: BLE001
            rr['ok'] = False
            rr['error'] = type(ex).__name__ + ': ' + str(ex)[:300]
            # the source file itself holds no signal (empty SNIRF data group, Homer file without d): a release gap,
            # not a converter error; listed in README known gaps
            rr['source_unusable'] = bool(re.search(r"dataTimeSeries' doesn't exist|^KeyError: 'd'$|zero-size|CRC error|"
                                                   r"(?i:number of columns changed|truncated|Bad magic)|file signature not found|bad symbol table node signature|^NoSignal: ", rr['error'])
                                         or bool(r.get('added_from_listing')))   # unreadable file the census skipped
            report['errors'].append({'i': i, 'error': rr['error'], 'tb': traceback.format_exc()[-1500:]})
            for fn in os.listdir(ddir):
                if fn.startswith(stem + '_'):
                    os.remove(os.path.join(ddir, fn))
            d_ = ddir
            while d_ != a.out and os.path.isdir(d_) and not os.listdir(d_):
                os.rmdir(d_)            # our own empty folder of a failed recording (else a subject without data)
                d_ = os.path.dirname(d_)
        report['recordings'].append(rr)
        if i % 25 == 0:
            print(f'[{time.strftime("%H:%M:%S")}] {i + 1}/{len(planned)} ok={n_ok}', flush=True)
        # free staged archive members of finished recordings (stage dir is per member hash)
    # ---- dataset-level files
    subs = sorted({p['sub'] for p, rr in zip(planned, report['recordings']) if rr['ok']})
    report['subjects'] = len(subs)
    report['subjects_census'] = row.get('subjects_measured')
    report['subjects_expected'] = cfg.get('subjects_expected')
    # runs whose source stim marks run past the signal (stated in known_issues with evidence): gate warns instead of failing
    report['events_beyond_recording_ok'] = list(cfg.get('events_beyond_recording_ok') or [])
    if cfg.get('acq_same_recording'):
        # dataset config: files that differ only in acq are one acquisition stored twice (e.g. raw moments and
        # processed moments): the duration is counted once per sub/ses/task/run
        dur_ = {}
        for p, rr in zip(planned, report['recordings']):
            if rr['ok']:
                k_ = (p['sub'], p['ses'], p['task'], p['run'])
                dur_[k_] = max(dur_.get(k_, 0.0), float(rr.get('duration_s') or 0))
        report['hours'] = round(sum(dur_.values()) / 3600, 3)
        report['hours_acq_counted_once'] = True
    else:
        report['hours'] = round(sum(float(rr.get('duration_s') or 0) for rr in report['recordings'] if rr['ok']) / 3600, 3)
    report['n_ok'] = n_ok
    report['n_fail'] = len(planned) - n_ok
    report['n_source_unusable'] = sum(bool(rr.get('source_unusable')) for rr in report['recordings'])
    if cfg.get('group_regex'):        # group from the source folder layout (e.g. Boxers/ vs Controls/)
        for p in planned:
            m = re.search(cfg['group_regex'], p['rec']['path'].replace('!', '/')) or \
                re.search(cfg['group_regex'], inner_path(p['rec']['path']))
            if m:
                part_extra.setdefault(p['sub'], {})['group'] = m.group(1).strip()
    pc = cfg.get('participants_csv')
    if pc:                           # a per-subject table of the release that is not a BIDS participants.tsv
        try:
            lp = st.resolve_many([pc['path']])[pc['path']]
            for r_ in participants_table_rows(lp, pc):
                raw = str(r_.get(pc['id_col'], '')).strip()
                m = re.search(pc.get('id_regex', '(.*)'), raw)
                if not m:
                    continue
                key = m.group(1)
                labk = next((lab.map[k_] for k_ in (key, key.lstrip('0') or '0', (key.lstrip('0') or '0').zfill(2),
                                                    (key.lstrip('0') or '0').zfill(3)) if k_ in lab.map), None)
                if not labk:
                    continue
                for src_c, dst_c in pc['cols'].items():
                    v = str(r_.get(src_c, '')).strip()
                    if v:
                        part_extra.setdefault(labk, {})[dst_c] = v
            report['participants_csv_rows'] = True
        except Exception as ex:  # noqa: BLE001
            report['errors'].append({'i': -1, 'error': 'participants_csv: ' + type(ex).__name__, 'tb': ''})
    part = dataset_text.participants(subs, lab, meas, st, cfg, part_extra)
    src_dd = source_bids_description(st, [p['rec']['path'] for p in planned])
    if src_dd:
        report['source_bids_description'] = {k: src_dd.get(k) for k in ('Name', 'Authors', 'License', 'BIDSVersion')}
    bw.write_tsv(os.path.join(a.out, 'participants.tsv'), part['header'], part['rows'])
    bw.write_json(os.path.join(a.out, 'participants.json'), part['json'])
    bw.write_json(os.path.join(a.out, 'dataset_description.json'),
                  dataset_text.description(row, plan, a.commit, cfg, src_dd))
    tasks = sorted({p['task'] for p, rr in zip(planned, report['recordings']) if rr['ok']})
    with open(os.path.join(a.out, 'README'), 'w', encoding='utf-8') as f:
        f.write(dataset_text.readme(row, plan, report, fmt, tasks, cfg, part, meas, src_dd))
    ev_tasks = {p['task'] for p, rr in zip(planned, report['recordings']) if rr.get('ok') and rr.get('events_tsv')}
    ejs = dict(bw.EVENTS_JSON)
    for c_, d_ in ((cfg.get('events_columns_from') or {}).get('descriptions') or {}).items():
        ejs[c_] = d_ if isinstance(d_, dict) else {'Description': str(d_)}
    for tk in sorted(ev_tasks):
        bw.write_json(os.path.join(a.out, f'task-{tk}_events.json'), ejs)
    os.makedirs(os.path.join(a.out, 'code'), exist_ok=True)
    report['allow_failures'] = bool(cfg.get('allow_failures'))
    conv_fail = report['n_fail'] - report['n_source_unusable']
    report['rt_all'] = bool(n_ok > 0 and (conv_fail == 0 or cfg.get('allow_failures'))
                            and report['n_source_unusable'] <= max(1, 0.1 * len(planned)))
    report['seconds'] = round(time.time() - t0, 1)
    summ = {k: report[k] for k in ('id', 'cid', 'format', 'n_selected', 'n_ok', 'n_fail', 'subjects', 'hours',
                                   'rt_all')}
    summ['converter_commit'] = a.commit
    bw.write_json(os.path.join(a.out, 'code', 'summary.json'), summ)
    if facts_mod.code_json(cfg):
        bw.write_json(os.path.join(a.out, 'code', 'facts.json'), facts_mod.code_json(cfg))
        report['facts'] = {k: {'value': v['value'], 'confidence': v['confidence']} for k, v in cfg['facts'].items()}
    bw.write_json(os.path.join(a.work, 'conversion_report.json'), report)
    tf = os.path.join(a.work, 'forbidden_tokens.txt')
    with open(tf, 'w', encoding='utf-8') as f:
        f.write('\n'.join(sorted(lab.tokens)) + ('\n' if lab.tokens else ''))
    os.chmod(tf, 0o600)
    with open(os.path.join(a.work, 'subject_map.tsv'), 'w', encoding='utf-8') as f:
        f.write('source_code\tbids_label\n' + ''.join(f'{k}\t{v}\n' for k, v in sorted(lab.map.items())))
    os.chmod(os.path.join(a.work, 'subject_map.tsv'), 0o600)
    print(f"converted ok={n_ok}/{len(planned)} subjects={len(subs)} hours={report['hours']} "
          f"errors={len(report['errors'])} seconds={report['seconds']}")
    if report['rt_all']:
        print('CONVERT_DONE')
        return 0
    print(f"CONVERT_FAIL {len(planned) - n_ok} recordings failed (see conversion_report.json)")
    return 1


if __name__ == '__main__':
    sys.exit(main())
