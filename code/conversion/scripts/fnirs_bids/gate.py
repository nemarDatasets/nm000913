"""Gates for one converted dataset: BIDS validator, round trip (from the conversion report), events count, privacy,
size and file count. Writes <work>/gate_report.json and prints GATE_OK or GATE_FAIL <reasons>.

Usage: python -m fnirs_bids.gate --bids <tree> --work <work> [--validator <bids-validator-deno>]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter

from .privacy import scan_tree

VALIDATOR = '<workspace>'


def validator_cmd(exe, tree):
    return [exe, tree, '--json', '--max-rows', '-1']


def run_validator(tree, exe, out_json):
    # --max-rows -1: the validator reads only the first 1000 TSV rows by default, so a participants.tsv with more
    # subjects than that fails PARTICIPANT_ID_MISMATCH although it lists every sub- folder (figshare_32022984)
    p = subprocess.run(validator_cmd(exe, tree), capture_output=True, text=True, timeout=7200)
    txt = p.stdout
    try:
        d = json.loads(txt[txt.find('{'):])
    except Exception:  # noqa: BLE001
        return {'parse_error': True, 'rc': p.returncode, 'stderr': p.stderr[-2000:]}
    with open(out_json, 'w') as f:
        json.dump(d, f)
    iss = d.get('issues', {}).get('issues', [])
    sev = Counter(i.get('severity') for i in iss)
    codes = Counter((i.get('severity'), i.get('code')) for i in iss)
    return {'rc': p.returncode, 'errors': sev.get('error', 0), 'warnings': sev.get('warning', 0),
            'codes': {f'{a}:{b}': n for (a, b), n in codes.most_common()},
            'schema': d.get('summary', {}).get('schemaVersion'), 'validator': d.get('summary', {}).get('validatorVersion')}


def tree_stats(tree):
    n = b = 0
    for dp, dns, fns in os.walk(tree):
        dns[:] = [x for x in dns if x not in ('.git', '.nemar')]
        for fn in fns:
            n += 1
            b += os.path.getsize(os.path.join(dp, fn))
    return n, b


def source_rows(recs):
    """Recordings with an independent source-row count (streamed csv tables): n checked and the mismatches."""
    chk = [r for r in recs if r.get('n_times_src_independent') is not None]
    bad = [{'bids': r.get('bids', '?'), 'src_rows': r['n_times_src_independent'], 'n_times_out': r.get('n_times_out')}
           for r in chk if r['n_times_src_independent'] != r.get('n_times_out')]
    return {'n': len(chk), 'mismatch': len(bad), 'examples': bad[:5]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--bids', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--validator', default=VALIDATOR)
    a = ap.parse_args(argv)
    rep = json.load(open(os.path.join(a.work, 'conversion_report.json')))
    g = {'id': rep['id'], 'cid': rep['cid']}
    g['validator'] = run_validator(a.bids, a.validator, os.path.join(a.work, 'validator.json'))
    recs = rep['recordings']
    ok = [r for r in recs if r.get('ok')]
    g['roundtrip'] = {'n': len(recs), 'ok': len(ok), 'data_exact': sum(bool(r.get('data_exact')) for r in recs),
                      'n_times_ok': sum(bool(r.get('n_times_ok')) for r in recs),
                      'time_equal': sum(bool(r.get('time_equal')) for r in recs),
                      'mne_ok': sum(bool(r.get('mne_ok')) for r in recs)}
    sr = source_rows(recs)
    if sr['n']:
        g['source_rows'] = sr
    g['events'] = {'expected': sum(r.get('events_expected') or 0 for r in ok),
                   'tsv': sum(r.get('events_tsv') or 0 for r in ok),
                   'src_stim_rows': sum(r.get('events_src') or 0 for r in ok),
                   'duplicate_rows': sum((r.get('events_stats') or {}).get('duplicate_rows', 0) for r in ok),
                   'placeholder_rows': sum((r.get('events_stats') or {}).get('placeholder_rows', 0) for r in ok),
                   'from_source_events_tsv': sum(r.get('events_from') == 'source_events_tsv' for r in ok)}
    warn = []
    try:
        sc = int(float(rep.get('subjects_census') or 0))
    except ValueError:
        sc = 0
    exp = rep.get('subjects_expected')
    if exp:
        if rep.get('subjects') != int(exp):
            warn.append(f"subjects {rep.get('subjects')} vs config subjects_expected {exp}")
            g['subjects_mismatch'] = True
    elif sc and rep.get('subjects') and abs(rep['subjects'] - sc) > max(1, 0.1 * sc):
        rules = rep.get('subject_rules') or {}
        n_bids = rules.get('bids', 0)
        if n_bids and n_bids >= 0.9 * sum(rules.values()):
            # labels are the depositor's own BIDS sub- folders: the census count is the estimate that differs
            warn.append(f"subjects {rep['subjects']} (source BIDS sub- labels) vs census {sc}: census estimate differs")
        else:
            warn.append(f"subjects {rep['subjects']} vs census {sc}")
            g['subjects_mismatch'] = True
    if any('task-unknown' in r.get('bids', '') for r in ok):
        warn.append('task label unknown')
    g['warnings'] = warn
    toks = []
    tf = os.path.join(a.work, 'forbidden_tokens.txt')
    if os.path.exists(tf):
        toks = [x.strip() for x in open(tf, encoding='utf-8') if x.strip()]
    pv = scan_tree(a.bids, toks)
    with open(os.path.join(a.work, 'privacy.json'), 'w') as f:
        json.dump(pv, f, indent=1)
    g['privacy'] = {'n_files': pv['n_files'], 'findings': pv['n_findings'],
                    'kinds': dict(Counter(x['kind'] for x in pv['findings'])), 'tokens_checked': len(toks)}
    g['files'], g['bytes'] = tree_stats(a.bids)
    g['subjects'], g['hours'] = rep.get('subjects'), rep.get('hours')
    reasons = []
    v = g['validator']
    if v.get('parse_error') or v.get('errors', 1) != 0:
        reasons.append(f"validator errors={v.get('errors', 'parse_error')}")
    if not rep.get('rt_all'):
        reasons.append(f"roundtrip ok {g['roundtrip']['ok']}/{g['roundtrip']['n']}")
    if sr['mismatch']:
        e = sr['examples'][0]
        reasons.append(f"source row count (independent text pass) differs from SNIRF n_times in {sr['mismatch']}/"
                       f"{sr['n']} recordings, e.g. {e['bids']} {e['src_rows']} vs {e['n_times_out']}")
    if g['events']['expected'] != g['events']['tsv']:
        reasons.append(f"events expected={g['events']['expected']} tsv={g['events']['tsv']}")
    # onset (or onset+duration) more than twice the run length + 10 s: not seconds (samples or ms); small overruns
    # stay allowed. Not caught: onsets in samples at <= ~2 Hz sampling.
    late = [r.get('bids', '?') for r in ok if r.get('events_max_onset_s') is not None and r.get('duration_s')
            and float(r['events_max_onset_s']) > 2 * float(r['duration_s']) + 10]
    allow = set(rep.get('events_beyond_recording_ok') or [])
    if allow:
        kept = [b for b in late if b in allow]
        if kept:
            warn.append(f'events onsets beyond the recording in {len(kept)} runs listed in config events_beyond_recording_ok '
                        '(source stim marks past the signal, stated in Known issues)')
        late = [b for b in late if b not in allow]
    g['events']['onsets_beyond_recording'] = len(late)
    g['events']['onset_unparsable'] = sum(int(r.get('events_onset_unparsable') or 0) for r in ok)
    if late:
        reasons.append(f'events onsets far beyond the recording in {len(late)} runs (unit not seconds?), e.g. {late[0]}')
    if g['events']['onset_unparsable']:
        reasons.append(f"events.tsv onsets not numeric: {g['events']['onset_unparsable']} rows")
    if g.get('subjects_mismatch'):
        reasons.append('subject count differs from the census/config (set subjects_expected in the dataset config with evidence)')
    if pv['n_findings']:
        reasons.append(f"privacy findings={pv['n_findings']}")
    g['verdict'] = 'GATE_OK' if not reasons else 'GATE_FAIL'
    g['reasons'] = reasons
    with open(os.path.join(a.work, 'gate_report.json'), 'w') as f:
        json.dump(g, f, indent=1)
    print(json.dumps({k: g[k] for k in ('validator', 'roundtrip', 'events', 'privacy', 'files', 'bytes', 'subjects', 'hours',
                                        'warnings')}))
    print(g['verdict'] + ('' if not reasons else ' ' + '; '.join(reasons)))
    return 0 if not reasons else 1


if __name__ == '__main__':
    sys.exit(main())
