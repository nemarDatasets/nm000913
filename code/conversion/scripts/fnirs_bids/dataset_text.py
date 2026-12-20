"""Dataset-level BIDS files: dataset_description.json, README, participants.tsv/json, coordsystem.json.

Every value comes from the census row (repository metadata, measured values, linked paper) or from the converted
files; nothing is guessed. Census values taken from the paper are labelled as paper values. Dates are written as
'Mon YYYY' at most (privacy gate).
"""
from __future__ import annotations

import csv
import io
import os
import re
from collections import Counter

from . import bids_writer as bw

CONVERTER_URL = 'https://github.com/bruAristimunha/ieeg-discovery-agent/tree/fnirs-bids/scripts/fnirs_bids'
SPDX_OK = re.compile(r'^(CC0-1\.0|CC-BY(-NC)?(-SA|-ND)?-\d\.\d|MIT|GPL-\d\.\d(-only|-or-later)?|Apache-2\.0|ODbL-1\.0|'
                     r'etalab-2\.0|BSD-[23]-Clause|PDDL-1\.0|ODC-By-1\.0)$')
SPDX_FIX = {'GPL-3.0': 'GPL-3.0-only', 'GPL-2.0': 'GPL-2.0-only'}


_DATE_SCRUB = [re.compile(r'(?<!\d)((?:19|20)\d\d)[-/.](0[1-9]|1[0-2])[-/.]\d\d(?!\d)'),
               re.compile(r'(?<!\d)\d{1,2}[./-](0?[1-9]|1[0-2])[./-]((?:19|20)\d\d)(?!\d)'),
               re.compile(r'(?<!\d)((?:19|20)\d\d)(0[1-9]|1[0-2])(0[2-9]|[12]\d|3[01])(?!\d)')]


def scrub(text):
    """Full calendar dates in repository text (titles, descriptions) -> year-month only (privacy gate rule)."""
    t = text or ''
    t = _DATE_SCRUB[0].sub(lambda m: f'{m.group(1)}-{m.group(2)}', t)
    t = _DATE_SCRUB[1].sub(lambda m: f'{int(m.group(1)):02d}/{m.group(2)}', t)
    t = _DATE_SCRUB[2].sub(lambda m: f'{m.group(1)}{m.group(2)}', t)
    # 'March 31, 2017' -> 'March 2017' (privacy gate mond_date; mendeley_dy89c6hg5b description)
    t = re.sub(r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*) +\d{1,2}(?:st|nd|rd|th)?,? +((?:19|20)\d\d)\b',
               r'\1 \2', t)
    return t


def known(v):
    return v not in (None, '', 'unknown', 'none', 'n/a')


def licence(row):
    lic = (row.get('licence') or '').strip()
    lic = SPDX_FIX.get(lic, lic)
    if SPDX_OK.match(lic):
        return lic
    if not known(lic):
        return 'unknown'
    return 'LicenseRef-source-terms'


def doi_url(d):
    d = (d or '').strip()
    if not known(d):
        return None
    d = re.sub(r'^(https?://(dx\.)?doi\.org/|doi:)', '', d, flags=re.I)
    return f'https://doi.org/{d}'


# software / standard papers that releases cite as the tool that wrote the files, not the study paper
TOOL_DOIS = {'10.21105/joss.01896', '10.1038/sdata.2016.44', '10.1038/s41597-019-0104-8', '10.1038/s41597-019-0105-7',
             '10.1038/sdata.2018.110', '10.3389/fnins.2013.00267', '10.1016/j.neuroimage.2013.10.027',
             '10.21105/joss.03084', '10.1364/ao.48.00d280', '10.5281/zenodo.592483',
             '10.1016/j.neuroimage.2018.09.025'}   # TDDR motion correction (method code bundled in releases)


def paper_doi(row, cfg=None):
    cfg = cfg or {}
    if cfg.get('paper_doi'):
        if str(cfg['paper_doi']).strip().lower() in ('none', 'n/a', 'null', ''):
            return None, None     # reviewed: no associated paper
        return cfg['paper_doi'], 'dataset config (reviewed)'
    if row.get('paper_link_confidence') == 'confirmed' and known(row.get('paper_link_doi')) \
            and row['paper_link_doi'].lower() not in TOOL_DOIS:
        return row['paper_link_doi'], f"paper link (confirmed, {row.get('paper_link_route') or 'search'})"
    if known(row.get('paper_doi')) and row['paper_doi'].lower() not in TOOL_DOIS \
            and not row['paper_doi'].lower().startswith('10.13039/'):   # funder registry DOIs are not papers
        return row['paper_doi'], f"repository metadata ({row.get('paper_doi_src') or 'source'})"
    return None, None


def title(row):
    t = scrub((row.get('dataset_title') or row.get('dataset') or 'fNIRS dataset').strip())
    t = re.sub(r'\s+', ' ', t)
    if 'nirs' not in t.lower() and 'near-infrared' not in t.lower() and 'near infrared' not in t.lower():
        t = f'{t} (fNIRS)'
    return t[:250]


GENERIC_TITLE = re.compile(r'(?i)^(downloads?|data(set)?|files?|raw( data)?|fnirs( data)?|nirs( data)?|untitled)$')


def dataset_name(row, cfg, src_dd=None):
    if cfg.get('name'):
        return cfg['name']
    t = (row.get('dataset_title') or '').strip()
    if (not t or GENERIC_TITLE.match(t)) and src_dd and src_dd.get('Name'):
        row = dict(row, dataset_title=str(src_dd['Name']))
    return title(row)


def description(row, plan, commit, cfg, src_dd=None):
    authors = [a.strip() for a in (row.get('creators') or '').split(';') if known(a.strip())]
    if src_dd and isinstance(src_dd.get('Authors'), list) and any(str(a).strip() for a in src_dd['Authors']):
        authors = [str(a) for a in src_dd['Authors'] if str(a).strip()]      # depositor's own list beats account lists
    if cfg.get('authors'):
        authors = list(cfg['authors'])
    refs = []
    # config source_doi: the release's own dataset DOI when the census row has none (reviewed, with evidence)
    sdoi = row.get('doi') if known(row.get('doi')) else cfg.get('source_doi')
    src = doi_url(sdoi)
    if src:
        refs.append(src)
    if known(row.get('url')) and row['url'] not in refs:
        refs.append(row['url'])
    pd, _ = paper_doi(row, cfg)
    if pd and doi_url(pd) and doi_url(pd) not in refs:
        refs.append(doi_url(pd))
    if cfg.get('paper_url') and str(cfg['paper_url']) not in refs:
        refs.append(str(cfg['paper_url']))
    # config references: further reviewed DOIs/URLs (e.g. a data descriptor paper besides the study paper)
    for x in cfg.get('references') or []:
        x = str(x).strip()
        refs.append(x if x.startswith('http') and 'doi.org/' not in x.lower() else doi_url(x))
    refs = [r_ for r_ in refs if r_]
    low, uniq = set(), []
    for r_ in refs:
        if r_.lower() not in low:
            low.add(r_.lower())
            uniq.append(r_)
    refs = uniq
    d = {
        'Name': dataset_name(row, cfg, src_dd),
        'BIDSVersion': bw.BIDS_VERSION,
        'DatasetType': 'raw',
        'License': cfg.get('license') or licence(row),
        'Authors': authors or ['n/a'],
        'ReferencesAndLinks': refs,
        'GeneratedBy': [{'Name': 'fnirs_bids converter (ieeg-discovery-agent, scripts/fnirs_bids)',
                         'Version': commit, 'CodeURL': CONVERTER_URL,
                         'Description': 'Conversion of the public release to BIDS-NIRS for a NEMAR BIDS deposit'}],
        'SourceDatasets': [{k: v for k, v in (('DOI', (doi_url(sdoi) or '').replace('https://doi.org/', 'doi:') or None),
                                              ('URL', row.get('url') if known(row.get('url')) else None)) if v}],
    }
    if is_derivative(cfg):
        # BIDS: a derivative dataset states how it was generated; the release itself is preprocessed / epoched by the
        # depositor, this conversion only rewrites it
        d['DatasetType'] = 'derivative'
        d['GeneratedBy'].insert(0, {'Name': 'Depositor processing (as released)',
                                    'Description': derivative_text(cfg)})
    if pd:
        d['HowToAcknowledge'] = f'Please cite the original data release and the associated paper (doi:{pd}).'
    else:
        d['HowToAcknowledge'] = 'Please cite the original data release (see SourceDatasets).'
    return d


def is_derivative(cfg):
    dt = str(cfg.get('dataset_type') or 'raw').strip().lower()
    if dt not in ('raw', 'derivative'):
        raise ValueError(f'dataset_type must be raw or derivative, got {dt!r}')
    return dt == 'derivative'


def derivative_text(cfg):
    """Config dataset_type 'derivative' (lane 9 E): dataset_type_note says what the depositor did (with evidence)."""
    base = 'Preprocessed/epoched as released by the depositor: this copy converts the released derivative files, not a raw recording.'
    note = str(cfg.get('dataset_type_note') or '').strip()
    return base + (' ' + note if note else '')


def coordsystem(rec, row, cfg):
    unit = (rec.length_unit or '').strip().lower()
    unit = {'millimeter': 'mm', 'millimeters': 'mm', 'centimeter': 'cm', 'meter': 'm'}.get(unit, unit)
    if unit not in ('m', 'mm', 'cm'):
        unit = 'n/a'
    if rec.pos_dim == 3:
        desc = cfg.get('coord_description') or (
            'Optode positions as stored in the source file probe (3-D). The source file does not state the coordinate '
            'frame, so it is reported as Other; positions were not transformed or replaced by a template.')
        system = cfg.get('coord_system', 'Other')
    elif rec.pos_dim == 2:
        desc = ('Only a flat 2-D probe layout (x, y; z absent or 0) is stored in the source file; z is n/a. These are '
                'layout coordinates, not anatomical positions, so no unit is given.')
        system, unit = 'Other', 'n/a'
    else:
        desc = 'The source file stores no optode positions; optodes.tsv coordinates are n/a.'
        system, unit = 'Other', 'n/a'
    return {'NIRSCoordinateSystem': system, 'NIRSCoordinateUnits': unit, 'NIRSCoordinateSystemDescription': desc}


def _read_source_participants(meas, stager, cfg=None, sidecars=None):
    """Rows of the source participants.tsv files. With cfg subject_prefix_map (one release folder per cohort, the same
    code in two cohorts = two people) every cohort file is read and its codes get the cohort prefix, as the recordings
    do; otherwise the first readable file. `sidecars` (list) receives the parsed sibling participants.json files."""
    import json as _json
    cfg = cfg or {}
    pm = cfg.get('subject_prefix_map') or {}
    out = []
    for p in meas.get('participants') or []:
        try:
            lp = stager.resolve_many([p['path']])[p['path']]
            txt = open(lp, encoding='utf-8-sig', errors='replace').read()
            rows = list(csv.DictReader(io.StringIO(txt), delimiter='\t'))
            if not (rows and 'participant_id' in rows[0]):
                continue
        except Exception:  # noqa: BLE001
            continue
        if sidecars is not None:
            js = p['path'][: -len('.tsv')] + '.json'
            try:
                parts = js.split('!')
                ok_ = (len(parts) > 1 and parts[-1] in set(stager.members(parts[:-1]))) or \
                    (len(parts) == 1 and os.path.exists(os.path.join(stager.root, js)))
                if ok_:
                    sidecars.append(_json.load(open(stager.resolve_many([js])[js], encoding='utf-8-sig')))
            except Exception:  # noqa: BLE001
                pass
        pre = next((v for rx, v in pm.items() if re.search(rx, p['path'])), None)
        if pre is not None:
            for r in rows:
                r['participant_id'] = pre + re.sub(r'^sub-', '', r.get('participant_id', ''))
        out += rows
        if not pm:
            break
    return out


DROP_COL = re.compile(r'(?i)name|birth|dob|date|email|phone|address|comment|note|remark|initial')
KEEP_COLS = {'age': 'age', 'sex': 'sex', 'gender': 'sex', 'handedness': 'handedness', 'group': 'group'}


def split_participant_column(rows, spec):
    """Dataset config participants_split {column, into}: a source participants.tsv column that merges several
    variables with spaces (ds004973: 'sex   driving_experience subjective_evaluations') is split on runs of
    whitespace into the named columns. Every row must split into exactly len(into) tokens; otherwise ValueError (no
    guessing). Other columns are unchanged."""
    if not spec:
        return rows
    col, into = spec['column'], list(spec['into'])
    out = []
    for r in rows:
        r = dict(r)
        k = next((k for k in r if k and ' '.join(k.split()) == ' '.join(col.split())), None)
        if k is not None:
            v = (r.pop(k) or '').strip()
            toks = v.split()
            if len(toks) != len(into):
                raise ValueError(f'participants_split: {len(toks)} tokens for {len(into)} columns')
            r.update(zip(into, toks))
        out.append(r)
    return out


def participants(subs, labeler, meas, stager, cfg, extra=None):
    src_side = []
    src = split_participant_column(_read_source_participants(meas, stager, cfg, src_side), cfg.get('participants_split'))
    by = {}
    for lab_, v in (extra or {}).items():
        by[lab_] = dict(v)
    for r in src:
        raw = re.sub(r'^sub-', '', r.get('participant_id', ''))
        lab = labeler.map.get(raw)
        if lab:
            # every source BIDS column except ones that can hold identifiers (names, dates, free text)
            src_cols = {KEEP_COLS.get(k.lower(), k): v for k, v in r.items()
                        if k and k != 'participant_id' and not DROP_COL.search(k)}
            # configured release table (extra) wins over the source participants.tsv (a review found a placeholder
            # age 25 for every subject in the source tsv while the release table held the real ages)
            by[lab] = {**src_cols, **{k: v for k, v in by.get(lab, {}).items() if v not in (None, '', 'n/a')}}
    ages = [str(v.get('age')).strip() for v in by.values() if v.get('age') not in (None, '', 'n/a')]
    if ages and all(re.fullmatch(r'0+(\.0+)?', a_) for a_ in ages):
        for v in by.values():        # every age 0: a placeholder in the source, not data
            v.pop('age', None)
    for v in by.values():
        a = v.get('age')
        if a not in (None, '', 'n/a') and not re.fullmatch(r'\d+(\.\d+)?', str(a).strip()):
            break
    else:
        a = None
    if a is not None:              # some ages are ranges/groups ('30-39'): keep them as age_group, not age
        for v in by.values():
            if 'age' in v:
                v['age_group'] = v.pop('age')
    drop = set(cfg.get('drop_participant_columns') or [])
    cols = []
    for v in by.values():
        for k in v:
            if k not in cols and k not in drop:
                cols.append(k)
    rows = [[f'sub-{s}'] + [by.get(s, {}).get(c) or 'n/a' for c in cols] for s in subs]
    js = {'participant_id': {'Description': 'BIDS subject label (source code kept when it is a plain code; otherwise '
                                           'replaced by p### to avoid identifying names)'}}
    desc = {'age': ('Age as given in the source (participants.tsv, or the recording file header)', 'year'), 'sex': ('Sex as given in the source', None),
            'handedness': ('Handedness as given in the source', None), 'group': ('Group as given in the source', None),
            'age_group': ('Age or age range as given in the source (not numeric for every subject)', None)}
    for c in cols:
        if c not in desc:
            desc[c] = (f'{c} as given in the source per-subject table or folder layout', None)
    for c in cols:
        d, u = desc[c]
        js[c] = {'Description': d}
        if u:
            js[c]['Units'] = u
    # the source participants.json states Levels/Units/Descriptions (e.g. sex 1 = female): carried for the kept columns
    # (gender -> sex as in KEEP_COLS); review zenodo_21033498
    for sj in src_side:
        for k, v in (sj or {}).items():
            c = KEEP_COLS.get(k.lower(), k)
            if c != k and c in (sj or {}):
                continue          # the source describes the column itself (sex): its entry wins over gender's
            if c in js and c != 'participant_id' and isinstance(v, dict):
                for kk in ('Description', 'Levels', 'Units', 'TermURL'):
                    if v.get(kk):
                        js[c][kk] = v[kk]
    for c, v in (cfg.get('participants_json') or {}).items():
        if c in js:              # reviewed dataset config (with evidence) wins
            js[c] = dict(v)
    return {'header': ['participant_id'] + cols, 'rows': rows, 'json': js, 'source_rows': len(src),
            'matched': len(by)}


def _v(row, k):
    return row.get(k) if known(row.get(k)) else None


EXT_FMT = {'snirf': ('.snirf',), 'nirs': ('.nirs',), 'nirx': ('.wl1', '.wl2', '.hdr', '.evt', '.inf', '.set', '.tpl',
           '.dat', '.avg'), 'table': ()}


def release_other_files(meas, fmt, cfg, report=None):
    """Counts of file types in the release (census inventory) outside the converted format. For table-family
    formats (no fixed extension) the converted source files of the report (`src_exts`) are subtracted.
    Dataset config release_other_files {type: count} (with release_other_files_evidence, e.g. the repository file list)
    replaces the census counts when the raw folder holds files that are not part of the release (download leftovers)."""
    if cfg.get('release_other_files') is not None:
        if not cfg.get('release_other_files_evidence'):
            raise ValueError('release_other_files without release_other_files_evidence')
        return {str(k): int(v) for k, v in cfg['release_other_files'].items() if int(v)}
    ex = dict(meas.get('exts') or {})
    if report is not None and not EXT_FMT.get(fmt):
        from collections import Counter as _C
        done = _C(e for r in report.get('recordings') or [] if r.get('ok') for e in (r.get('src_exts') or []))
        for e, n in done.items():
            for k in [k for k in ex if k.lower() == e]:
                ex[k] = max(0, int(ex[k]) - n)
        ex = {k: v for k, v in ex.items() if v}
    conv = tuple(EXT_FMT.get(fmt, ())) + (('.fif',) if cfg.get('reader') == 'mne_fif' else ())
    skip = {'json', 'tsv', 'txt', 'md', 'readme', 'verified'}
    out = {k: v for k, v in sorted(ex.items(), key=lambda kv: -kv[1])
           if ('.' + k.lower()) not in conv and k.lower() not in skip}
    return out


def snirf_edit_lines(report):
    """README lines for the SNIRF sanitized-copy edits outside metaDataTags (and unit tags written or respelled),
    with the number of files each touched (SNIRF v1.1 wording in snirf_io)."""
    def n(k):
        return sum(1 for r in report['recordings'] if (r.get('edits') or {}).get(k))
    out = []
    if n('landmarkLabels_1d'):
        out.append(f"- In {n('landmarkLabels_1d')} files /nirs/probe/landmarkLabels was stored as a 2-D (1 x N) string "
                   'array; it is written as the 1-D string array SNIRF v1.1 specifies (same labels, same order), so '
                   'readers such as MNE-Python can read the landmarks.')
    if n('dropped_stale_pos3D'):
        out.append(f"- In {n('dropped_stale_pos3D')} files /nirs/probe/sourcePos3D and detectorPos3D had fewer rows than "
                   'the sources and detectors the measurement lists use (they belong to another montage; the source '
                   'labels and 2-D positions match the channels); the two 3-D arrays are left out of the SNIRF copy, '
                   'the 2-D positions are kept unchanged. Signal values unchanged.')
    if n('dropped_dataUnit_dimensionless'):
        out.append(f"- In {n('dropped_dataUnit_dimensionless')} files the optional measurementList dataUnit held "
                   "'dimensionless', which is not an SI unit in CMIXF-12 encoding (SNIRF v1.1); the field is left out "
                   'of the SNIRF copy, signal values unchanged.')
    for t, eg in (('LengthUnit', 'mm'), ('TimeUnit', 's')):
        if n(t + '_symbol'):
            out.append(f"- In {n(t + '_symbol')} files metaDataTags {t} spelled the unit name out; it is written as "
                       f'its SI symbol (SNIRF v1.1: case-sensitive SI unit such as "{eg}"), same unit.')
    if n('added_TimeUnit'):
        out.append(f"- In {n('added_TimeUnit')} files the required metaDataTags TimeUnit was absent; it is written as "
                   '"s" (see the description for the evidence when stated).')
    return out


_MNE_REASONS = [
    ('0 wavelengths', 'the SNIRF files carry no probe wavelengths and mne.io.read_raw_snirf needs at least two'),
    ('optical density or HbO/HbR', 'HbT (or another processed type) is in the main SNIRF data block and mne.io.read_raw_snirf '
                                    'reads only optical density or HbO/HbR there'),
    ('multiple of', 'mne.io.read_raw_snirf expects every source-detector pair at the same set of wavelengths'),
]


def _mne_reason(err):
    for k, txt in _MNE_REASONS:
        if k in (err or ''):
            return txt
    return 'MNE error: ' + (err or 'unknown').split('\n')[0][:160].rstrip('.')


def facts_readme_lines(cfg):
    """README '## Data provenance' table from the config facts block (lane facts)."""
    from . import facts as _f
    return _f.readme_lines(cfg)


def known_issues_lines(cfg, report=None):
    """README section '## Known issues': config key known_issues (list of sentences, or one string) states what is
    missing in the release (e.g. Hb unit not stated) or what limits its use; each sentence must be backed by the
    review / load-check evidence. A line on the converted files that do not open in MNE-Python (with the reason, from
    the conversion report) is added first, so it stays true after a rerun."""
    ki = cfg.get('known_issues') or []
    if isinstance(ki, str):
        ki = [ki]
    ki = [str(s).strip() for s in ki if s and str(s).strip()]
    if report:
        ok = [r for r in report.get('recordings') or [] if r.get('ok')]
        bad = [r for r in ok if r.get('mne_ok') is False]
        if bad:
            why = Counter(_mne_reason(r.get('mne_error')) for r in bad)
            ki.insert(0, f"{len(bad)} of {len(ok)} converted files do not open with mne.io.read_raw_snirf (MNE-Python): "
                      + '; '.join(f'{w} ({n} files)' if len(why) > 1 else w for w, n in why.most_common())
                      + ' (the BIDS validator accepts them)')
    if not ki:
        return []
    return ['## Known issues\n'] + [f"- {s if s.endswith('.') else s + '.'}" for s in ki] + ['']


def readme(row, plan, report, fmt, tasks, cfg, part, meas=None, src_dd=None):
    L = []
    t = dataset_name(row, cfg, src_dd)
    L.append(f'# {t}\n')
    L.append('Private NEMAR copy of a public fNIRS data release, converted to BIDS-NIRS (BIDS 1.10, SNIRF). '
             'It is not for publication by this deposit; please obtain and cite the original release.\n')
    if is_derivative(cfg):
        L.append('## Dataset type: derivative\n')
        L.append('- ' + derivative_text(cfg))
        L.append('- dataset_description.json therefore says DatasetType "derivative", with this statement in GeneratedBy.')
        if cfg.get('epochs'):
            L.append('- Each released epoch (trial segment) is its own run (sidecar RecordingType "epoched"); epochs are '
                     'separate segments, they were not joined, and the time between them is not in the release.')
        L.append('')
    if cfg.get('description') or cfg.get('no_source_description'):
        # reviewed replacement: the repository text was not about this dataset (e.g. a bundled tool's README)
        if cfg.get('description'):
            L.append('## Description (from the source, reviewed)\n')
            L.append(scrub(str(cfg['description'])) + '\n')
    elif _v(row, 'description_short'):
        L.append('## Original description (repository metadata, shortened)\n')
        dsc = scrub(row['description_short'].strip())
        if dsc.endswith('...'):
            dsc = dsc[:-3].rstrip() + ' [...]'
        L.append(dsc + '\n')
    L.append('## Source\n')
    L.append(f"- Repository: {row.get('repository')} ({row.get('cid')})")
    sdoi = row.get('doi') if known(row.get('doi')) else cfg.get('source_doi')
    if doi_url(sdoi):
        L.append(f"- Dataset DOI: {doi_url(sdoi)}" + ('' if known(row.get('doi')) else ' (from the release, dataset config)'))
    for x in cfg.get('references') or []:
        L.append(f"- Also cited: {doi_url(x) if not str(x).startswith('http') or 'doi.org/' in str(x).lower() else x}")
    if _v(row, 'url'):
        L.append(f"- URL: {row['url']}")
    if _v(row, 'creators'):
        L.append(f"- Creators (repository metadata): {row['creators']}" if not cfg.get('authors') else
                 f"- Authors (from the source dataset description; the repository account list differs): {'; '.join(cfg['authors'])}")
    if _v(row, 'publication_year'):
        L.append(f"- Publication year: {row['publication_year']}")
    lic = cfg.get('license') or row.get('licence') or 'unknown'
    L.append(f"- Licence stated by the source: {lic}" + (f" ({row['licence_url']})" if _v(row, 'licence_url') else '')
             + ('' if known(lic) else ' (no licence stated; private copy, not for redistribution)'))
    if not cfg.get('license') and (lic == 'custom' or (known(lic) and licence(row) == 'LicenseRef-source-terms')):
        L.append('- The source uses its own terms (not an SPDX licence); dataset_description.json therefore says '
                 'LicenseRef-source-terms. Read the terms at the source before any reuse.')
    pd, how = paper_doi(row, cfg)
    if pd:
        if cfg.get('paper_title'):
            pt = scrub(str(cfg['paper_title']))
        elif cfg.get('paper_doi') and str(cfg['paper_doi']).lower() not in {str(row.get('paper_link_doi') or '').lower(),
                                                                           str(row.get('paper_doi') or '').lower()}:
            pt = None      # the census title belongs to another DOI than the reviewed one (review osf_tnfdg)
        else:
            pt = scrub(_v(row, 'paper_link_title') or _v(row, 'paper_title') or '') or None
        L.append(f"- Associated paper: doi:{pd}" + (f" ({pt})" if pt else '') + f" [{how}]")
    elif row.get('paper_link_confidence') in ('probable', 'possible') and known(row.get('paper_link_doi')) \
            and not cfg.get('no_candidate_paper') and row['paper_link_doi'].lower() not in TOOL_DOIS:
        L.append(f"- Candidate paper (census link {row['paper_link_confidence']}, not confirmed): "
                 f"doi:{row['paper_link_doi']}" + (f" ({row['paper_link_title']})" if known(row.get('paper_link_title')) else ''))
    L.append('')
    L.append('## Contents of this copy\n')
    L.append(f"- Recordings converted: {report['n_ok']} of {report['n_selected']} selected ({fmt} files in the "
             f"release); subjects: {report['subjects']}; total duration: {report['hours']} h" +
             (' (files that differ only in the acq entity are one acquisition and are counted once).'
              if report.get('hours_acq_counted_once') else '.'))
    if report['formats_seen']:
        fs = {k: v for k, v in report['formats_seen'].items() if v and k not in ('duplicates_by_fingerprint', 'added_from_archive_listing')}
        L.append(f"- fNIRS recording files found by the census, by format: {fs}. Only the "
                 f"{'MNE-Python FIF' if cfg.get('reader') == 'mne_fif' else fmt} files were converted.")
        nmerged = sum(1 for r in report['recordings'] if r.get('stim_copies_merged'))
        if report['formats_seen'].get('duplicates_by_fingerprint') and nmerged:
            L.append(f"- {report['formats_seen']['duplicates_by_fingerprint']} files hold the same signal as another file "
                     'but a different event coding: each recording is converted once, with the stim groups of both copies '
                     'kept (see Events).')
        elif report['formats_seen'].get('duplicates_by_fingerprint'):
            L.append(f"- {report['formats_seen']['duplicates_by_fingerprint']} files hold the same data as another file "
                     '(same signal fingerprint) and were converted once.')
    if report['formats_seen'].get('added_from_listing'):
        L.append(f"- {report['formats_seen']['added_from_listing']} {fmt} files missing from the census inventory (same "
                 'name and size as another file but different content) were found in the archive listing and converted.')
    if report['formats_seen'].get('added_from_archive_listing'):
        L.append(f"- {report['formats_seen']['added_from_archive_listing']} files were selected from the archive's own "
                 'member list, because the census inventory lists at most 3000 entries of this release.')
    other = release_other_files(meas or {}, fmt, cfg, report)
    if other:
        L.append(f"- Other files in the release, not converted (file type: count, from the census inventory): {other}. "
                 'They stay available from the source repository.')
    if cfg.get('not_converted_note'):
        L.append('- ' + cfg['not_converted_note'])
    if report['formats_seen'].get('duplicates_across_entities'):
        L.append(f"- {report['formats_seen']['duplicates_across_entities']} recording(s) appear byte-identical under two "
                 'different subject/session folders of the release; each is kept once (first by path order), so its '
                 'true subject/session cannot be told from the release.')
    L.append(f"- Tasks (BIDS task labels): {', '.join(tasks)}.")
    if _v(row, 'device'):
        L.append(f"- Device (census): {row['device']}.")
    if _v(row, 'wavelengths'):
        L.append(f"- Wavelengths (census, nm): {row['wavelengths']}.")
    nsc = sum(1 for r in report['recordings'] if r.get('channels_from_source'))
    if cfg.get('signal_type'):
        L.append(f"- Signal type: {cfg['signal_type']}")
    elif nsc:
        L.append(f"- Signal type: channels.tsv type/units/status of {nsc} runs are those stated by the source BIDS "
                 'channels.tsv (the SNIRF dataType is kept as exported by the authors).')
    elif _v(row, 'units'):
        L.append(f"- Signal type (census): {row['units']}.")
    types = {}
    for r in report['recordings']:
        for k, v in (r.get('types') or {}).items():
            types[k] = types.get(k, 0) + v
    if types:
        if not nsc:
            L.append(f"- BIDS channel types in the converted files (channel count over all runs): {types}. "
                     'channels.tsv units are n/a unless the SNIRF file states a dataUnit' + (' or the Data provenance section below gives the unit.' if (cfg.get('facts') or {}).get('hb_unit') else '.'))
    L.append('')
    L.append('## Participants\n')
    cols = [c for c in part['header'] if c != 'participant_id']
    if cols:
        tail = (f" Columns {', '.join(cols)} come from the source participants.tsv or the recording file headers "
                f"({part['matched']} subjects).")
    elif cfg.get('participants_note') or cfg.get('participants_csv'):
        tail = ' Only participant_id is given as a column; see the notes below for what the release states about the participants.'
    elif part.get('source_rows'):
        tail = ' The source participants.tsv has no demographic columns, so only participant_id is given.'
    else:
        tail = ' No per-subject demographic table was found in the release, so only participant_id is given.'
    L.append(f"- participants.tsv lists the {report['subjects']} converted subjects." + tail)
    if cfg.get('participants_note'):
        L += ['- ' + x for x in cfg['participants_note']]
    else:
        for k, lab in (('participants_paper', 'participants'), ('age_range_paper', 'age range'),
                       ('age_mean_paper', 'mean age'), ('sex_split_paper', 'sex split'),
                       ('clinical_condition_paper', 'clinical condition')):
            if _v(row, k):
                q = str(row.get(k + '_src') or '').split(' | ')[-1].strip()
                if q.startswith('"'):    # only the quoted paper sentence (its scope as stated), never a bare number
                    L.append(f"- Paper text on {lab} (scope as stated in the paper, which may cover a subgroup or "
                             f"a larger sample than this release): {scrub(q[:260])}")
    for k, lab in (('age_range', 'age range'), ('sex_split', 'sex split'), ('population', 'population')):
        if k == 'age_range' and re.fullmatch(r'\s*0+(\.0+)?\s*-\s*0+(\.0+)?\s*', str(row.get(k) or '')):
            continue             # an all-zero age range is a placeholder of the source, not a value
        if cfg.get('participants_note') and k in ('age_range', 'sex_split'):
            continue             # the configured participant statement (with evidence) replaces census estimates
        if k == 'population' and cfg.get('census_population') is False:
            continue             # reviewed: the census population value contradicts the release (figshare_7251785)
        if _v(row, k) and not _v(row, k + '_paper') and 'assumed' not in str(row.get(k)).lower():
            L.append(f"- Census value, {lab}: {row[k]} (source: {row.get(k.split('_')[0] + '_src') or 'census'}).")
    L.append('')
    L.append('## Conversion\n')
    if fmt == 'snirf':
        ed_lines = snirf_edit_lines(report)
        L.append('- SNIRF files were copied object by object (signals, time, probe, stimuli and auxiliary groups '
                 'unchanged' + ('' if not ed_lines else ', except the SNIRF-layout fixes listed below') + '). '
                 + ('Only /nirs/metaDataTags was rewritten' if not ed_lines else '/nirs/metaDataTags was rewritten')
                 + ': SubjectID set to the BIDS label, MeasurementDate '
                 'reduced to year-month-01 (or set to unknown when the tag held no date), and tags outside a technical '
                 'allow-list (units, manufacturer, model, software version, measurement time of day) dropped.')
        nren = sum(1 for r in report['recordings'] if (r.get('edits') or {}).get('renamed_block'))
        if nren:
            L.append(f'- In {nren} files the single data block was named /nirs1 in the source; it is stored as /nirs '
                     '(the name SNIRF readers open), content unchanged.')
        L += ed_lines
    elif fmt == 'nirs':
        L.append('- Homer .nirs files (MATLAB) were written to SNIRF 1.1: raw intensity `d` -> dataTimeSeries '
                 '(dataType 1), `t` -> time, SD.MeasList -> measurementList, SD.Lambda -> wavelengths, SD.SrcPos/DetPos '
                 '-> probe positions when non-zero, `s` onsets -> stim groups (CondNames when present). Durations are '
                 'not stored in Homer `s`, so events.tsv duration is n/a.')
    elif fmt == 'nirx':
        L.append('- NIRx exports (.hdr + .wl1/.wl2) were written to SNIRF 1.1: channels are the S-D-Mask pairs in '
                 'S-D-Key order, time = sample index / SamplingRate, events from the header marker table (or .evt '
                 'file); durations are n/a.')
    elif fmt == 'table' and cfg.get('reader') == 'homer_mat':
        L.append('- Homer-format MATLAB files (.mat with d, t, s, SD) were written to SNIRF 1.1: raw intensity `d` -> '
                 'dataTimeSeries (dataType 1), `t` -> time, SD.MeasList -> measurementList, SD.Lambda -> wavelengths, '
                 'SD.SrcPos/DetPos -> probe positions when non-zero, `s` onsets (or configured aux trigger rows, see '
                 'Events) -> stim groups. Durations are not stored in Homer `s`, so events.tsv duration is n/a.')
        if cfg.get('table_note'):
            L.append('- ' + cfg['table_note'])
    elif fmt == 'table':
        rd = cfg.get('reader', 'table')
        desc = {'shimadzu_txt': 'Shimadzu LABNIRS/FOIRE text exports', 'nirskit_mat': 'NIRS-KIT-style MATLAB structs',
                'homer_mat': 'Homer-format MATLAB files (.mat)', 'hitachi_csv': 'Hitachi ETG csv exports',
                'mne_fif': 'MNE-Python FIF raw files',
                'epochs': 'Epoch-only release files (each epoch written as its own run)',
                'nirstoolbox_mat': 'NIRS toolbox nirs.core.Data objects (MATLAB .mat, one object per recording, read with mat-io)',
                'table': 'signal tables'}.get(rd, 'signal tables')
        nts = ' '.join(str(r.get('notes')) for r in report['recordings'])
        hdr_pairs = 'pairs from the export header' in nts
        if 'source/detector of each column as stated by the release' in nts:
            probe = 'Source/detector indices of each column are the transmitter/receiver pairs stated by the release; '
        elif 'from the struct probe2d.probeSet grid' in nts:
            probe = ('Source/detector indices are decoded from the probe grid stored in the source struct (probe2d.probeSet: '
                     'each channel lies between one source and one detector); ')
        elif 'from the struct channel labels' in nts:
            probe = 'Source/detector indices are the transmitter/receiver of each channel label stored in the source struct; '
        elif hdr_pairs:
            probe = 'Source/detector indices are the probe pairs listed in the export header; '
        elif cfg.get('layout_note'):
            probe = cfg['layout_note'].rstrip('.') + '; '
        else:
            probe = ('The tables carry no probe pair list, so source/detector indices are the channel numbers of the '
                     'export (S<k>_D<k>), not optode identities; ')
        probe += 'no positions are stored (optodes n/a).' if not ({r.get('pos_dim') for r in report['recordings'] if r.get('ok')} - {0}) \
            else 'positions as stored in the source.'
        tys = set()
        for r in report['recordings']:
            tys |= set((r.get('types') or {}).keys())
        sig = []
        if tys & {'NIRSCWHBO', 'NIRSCWHBR'} or 'MISC' in tys and not tys & {'NIRSCWAMPLITUDE', 'NIRSCWOPTICALDENSITY'}:
            sig.append('Hemoglobin columns became processed channels (SNIRF dataType 99999 with dataTypeLabel '
                       + ('HbO/HbR/HbT; BIDS types NIRSCWHBO/NIRSCWHBR, HbT as MISC'
                          + ('; some HbT columns were left out, see the notes)' if cfg.get('exclude_hbt') else ')')
                          if 'MISC' in tys
                          else 'HbO/HbR; BIDS types NIRSCWHBO/NIRSCWHBR; the HbT columns were left out, see the notes)'
                          if cfg.get('exclude_hbt') else 'HbO/HbR; BIDS types NIRSCWHBO/NIRSCWHBR)'))
        if 'NIRSCWAMPLITUDE' in tys:
            sig.append('Raw light-intensity columns became CW amplitude channels (SNIRF dataType 1, one channel per '
                       'source-detector pair and wavelength)')
        if 'NIRSCWOPTICALDENSITY' in tys:
            sig.append('Optical-density columns became processed channels (SNIRF dataType 99999, dataTypeLabel dOD)')
        nev = sum(r.get('events_tsv') or 0 for r in report['recordings'] if r.get('ok'))
        L.append(f'- {desc} were written to SNIRF 1.1. ' + ('; '.join(sig) + '; ' if sig else '') + 'values are '
                 'unchanged. ' + probe + (' Event codes from the marker (or Task) column became stim groups.' if nev and
                                          not any(r.get('events_from', '').startswith('events_') for r in report['recordings'])
                                          and rd not in ('nirstoolbox_mat', 'nirstoolbox')
                                          else ' Events are the stimulus groups stored in each object (onset, duration, '
                                          'amplitude).' if nev and rd in ('nirstoolbox_mat', 'nirstoolbox') else ''))
        if cfg.get('table_note'):
            L.append('- ' + cfg['table_note'])
    L.append('- Subject labels: plain source codes are kept; other source codes (names, initials, dates in folder '
             'names) are replaced by p###. The source-file -> BIDS mapping is kept by the depositor and not included.')
    L.append('- No signal was filtered, resampled, cropped or rescaled' + (' by this conversion (the released files '
             'are already processed by the depositor, see Dataset type)' if is_derivative(cfg) else '') + '. The conversion was checked by re-reading every '
             'output SNIRF and comparing samples, time vector and channel list with the source file (all equal'
             + ('; for channels left out by the dataset config, see the notes, the comparison is with the source '
                'without them' if (cfg.get('exclude_hbt') or cfg.get('drop_pairs')) else '')
             + '), and by counting events independently in the source.')
    nm = sum(1 for r in report['recordings'] if r.get('ok') and r.get('mne_ok'))
    L.append(f"- {nm} of {report['n_ok']} converted files open with mne.io.read_raw_snirf (MNE-Python).")
    L.append('- Original files are not included under sourcedata/ in this copy (they keep acquisition dates and '
             'source folder names that this copy removes); they remain available from the source repository.')
    notes = sorted({n for r in report['recordings'] for n in (r.get('notes') or [])})
    if notes:
        L.append('- Notes from the readers: ' + '; '.join(notes) + '.')
    L.append('')
    L += facts_readme_lines(cfg)
    L += known_issues_lines(cfg, report)
    L.append('## Optode positions\n')
    dims = {r.get('pos_dim') for r in report['recordings'] if r.get('ok')}
    if dims == {2}:
        L.append('- The source files store a flat 2-D probe layout (z = 0 or 2-D arrays only). optodes.tsv gives x, y '
                 'of that layout with z n/a; these are layout coordinates, not anatomical positions.')
    elif dims == {0}:
        L.append('- The converted recording files carry no optode positions. Probe layouts or positions kept in other '
                 'files of the release (for example probeInfo.mat or layout files) are not converted; optodes.tsv '
                 'lists the optodes with n/a coordinates.')
    elif any(r.get('optodes_from_source') for r in report['recordings']):
        L.append('- optodes.tsv and coordsystem.json are copied from the source BIDS sidecars (coordinate system and units '
                 'as stated there). The probe positions inside the SNIRF files are in another frame and are left as '
                 'released; use the BIDS sidecars for the positions.')
    else:
        if any(r.get('coordsystem_from_source') for r in report['recordings']):
            L.append(f"- Positions stored in the source files were kept as they are (dimensions seen: {sorted(dims)}); "
                     'coordsystem.json carries the coordinate system stated by the source BIDS coordsystem.json.')
        elif cfg.get('coord_description'):
            L.append(f"- Positions stored in the source files were kept as they are (dimensions seen: {sorted(dims)}). "
                     f"Coordinate frame: {cfg['coord_description']}")
        else:
            L.append(f"- Positions stored in the source files were kept as they are (dimensions seen: {sorted(dims)}). "
                     'The coordinate frame is not stated in the files, so coordsystem.json says Other.')
    if _v(row, 'position_label'):
        L.append(f"- Census position class: {row['position_label']}.")
    L.append('')
    L.append('## Events\n')
    ne = sum(r.get('events_tsv') or 0 for r in report['recordings'] if r.get('ok'))
    nx = sum(1 for r in report['recordings'] if r.get('ok') and str(r.get('events_from', '')).startswith('events_'))
    if ne and nx:
        L.append(f"- {ne} events over all runs, one events.tsv per run with events. For {nx} runs the events come from "
                 'release files other than the recording file or from the schedule the release states (see the notes '
                 'below); the SNIRF stim groups are kept as in the source.')
    elif ne and cfg.get('stim_copy_prefix'):
        L.append(f"- {ne} events over all runs, one events.tsv per run with events; trial_type is the stimulus name in the "
                 'source file with the prefix of the release copy it comes from.')
    elif ne:
        L.append(f"- {ne} events over all runs, one events.tsv per run with events; trial_type is the stimulus name in the "
                 'source file.')
    else:
        L.append('- 0 events over all runs.')
    srct = sum(1 for r in report['recordings'] if r.get('events_from') == 'source_events_tsv')
    if srct:
        L.append(f'- For {srct} runs the source BIDS events.tsv was copied as is (it is the curated event list).')
    dup = sum((r.get('events_stats') or {}).get('duplicate_rows', 0) for r in report['recordings'] if r.get('events_from') != 'source_events_tsv')
    ph = sum((r.get('events_stats') or {}).get('placeholder_rows', 0) for r in report['recordings'] if r.get('events_from') != 'source_events_tsv')
    if dup:
        L.append(f'- {dup} stimulus rows repeat another row exactly (the source files carry duplicate stim groups, as '
                 'Homer3 exports do); each event is listed once in events.tsv. The SNIRF files keep the source stim groups.')
    if ph:
        L.append(f'- {ph} placeholder stimulus entries (a condition with no trials stored as a single 0) are not events '
                 'and are not listed.')
    if ne == 0:
        # a release-wide 'no markers' claim only when nothing in the config says otherwise (reviews: markers in aux rows
        # or in other release files)
        if cfg.get('events_note'):
            L.append('- The converted files carry no events. ' + cfg['events_note'])
        else:
            L.append('- The fNIRS files of this release carry no event markers.')
    elif cfg.get('events_note'):
        L.append('- ' + cfg['events_note'])
    if _v(row, 'conditions') and cfg.get('census_conditions_in_readme', True):
        L.append(f"- Condition labels found by the census (in the release files; not necessarily in events.tsv): "
                 f"{row['conditions'][:400]}.")
    L.append('')
    gaps = []
    nsu = report.get('n_source_unusable') or 0
    if nsu:
        gaps.append(f"{nsu} source file(s) are unusable as released (no signal data, truncated or corrupt file; see the "
                    "error list below) and are not included")
    if report['n_fail'] - nsu:
        gaps.append(f"{report['n_fail'] - nsu} selected recordings could not be converted (see the depositor's conversion report)")
    if not pd and not cfg.get('paper_url'):
        # config paper_url: the associated paper has no DOI (e.g. a NeurIPS Datasets and Benchmarks paper), it is linked
        # by URL; then the paper is identified (review zenodo_23635490 P1-1)
        gaps.append('no associated paper identified')
    if not known(row.get('licence')) and not cfg.get('license'):
        gaps.append('no licence stated by the source')
    if cfg.get('known_gaps'):
        gaps += cfg['known_gaps']
    if gaps:
        L.append('## Known gaps\n')
        L += [f'- {g}.' for g in gaps]
        L.append('')
    txt = '\n'.join(L) + '\n'
    return ' '.join(w if ('http' in w or 'doi' in w.lower()) else scrub(w) for w in txt.split(' '))
