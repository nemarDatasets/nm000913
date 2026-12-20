"""SNIRF read/write with h5py.

* read_snirf(path): Recording from the first /nirs block, first data block (the BIDS file holds one recording).
* write_snirf(rec, path, subject_id, date): a SNIRF 1.1 file from a Recording (Homer .nirs, NIRx, tables).
* sanitized_copy(src, dst, subject_id): near-native path for SNIRF sources: copies every group/dataset of the source
  byte-for-byte except /nirs*/metaDataTags, whose identifying tags are rewritten (SubjectID -> BIDS label,
  MeasurementDate -> YYYY-MM-01, free-text tags outside an allow-list dropped). Returns the list of edits.
"""
from __future__ import annotations

import re

import h5py
import numpy as np

from .model import Channel, Recording, Stim

STR = h5py.string_dtype('utf-8')
# metaDataTags we keep verbatim (technical, not identifying); every other tag is dropped and logged as a count.
# UnixTime is a full timestamp (date included) and is dropped like every other unlisted tag.
KEEP_TAGS = {'LengthUnit', 'TimeUnit', 'FrequencyUnit', 'ManufacturerName', 'Model', 'SoftwareVersion',
             'MeasurementTime', 'MNE_coordFrame'}
DATE_RX = re.compile(r'^\s*(\d{4})-(\d{2})-(\d{2})')


STIM_RX = re.compile(r'stim[^/]*')      # stim1, stim01, and non-standard names such as stim1.1 or stim_A

# SNIRF v1.1 metaDataTags LengthUnit/TimeUnit: "case-sensitive SI ... unit", samples "mm", "cm", "m" / "s", "ms".
# Some writers spell the unit out (OpenNeuro ds007714/ds007719: LengthUnit 'millimeter'); MNE accepts only the
# symbols. The spelled-out SI name is written as its symbol (same unit, value unchanged).
UNIT_WORDS = {'millimeter': 'mm', 'millimeters': 'mm', 'millimetre': 'mm', 'millimetres': 'mm',
              'centimeter': 'cm', 'centimeters': 'cm', 'centimetre': 'cm', 'centimetres': 'cm',
              'meter': 'm', 'meters': 'm', 'metre': 'm', 'metres': 'm',
              'second': 's', 'seconds': 's', 'millisecond': 'ms', 'milliseconds': 'ms'}
# SNIRF v1.1 measurementList dataUnit: optional, "International System of Units (SI units) identifier ... should
# follow the CMIXF-12 standard". 'dimensionless' is not a CMIXF-12 unit (a dimensionless quantity has no unit
# symbol), so the optional field is left out of the copy; BIDS channels.tsv units then read n/a.
NON_SI_DATA_UNITS = {'dimensionless'}


def unit_symbol(v: str) -> str:
    """SI symbol for a spelled-out length/time unit name (see UNIT_WORDS); anything else unchanged."""
    return UNIT_WORDS.get(str(v).strip().lower(), v) if v else v


def data_unit(v: str) -> str:
    """measurementList dataUnit as kept: '' for the non-SI tokens of NON_SI_DATA_UNITS."""
    return '' if str(v).strip().lower() in NON_SI_DATA_UNITS else v


def _stim_key(k):
    m = re.match(r'stim(\d+)', k)
    return (int(m.group(1)) if m else 10 ** 6, k)


def _s(v) -> str:
    if isinstance(v, h5py.Dataset):
        v = v[()]
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return ''
        v = v.ravel()[0]
    if isinstance(v, bytes):
        return v.decode('utf-8', 'replace')
    return str(v)


def _arr(g, name, default=None):
    if name not in g:
        return default
    return np.asarray(g[name][()])


def _int(g, name, default=0):
    a = _arr(g, name)
    if a is None or a.size == 0:
        return default
    return int(np.asarray(a).ravel()[0])


def nirs_blocks(f) -> list[str]:
    return sorted([k for k in f.keys() if re.fullmatch(r'nirs\d*', k)], key=lambda k: int(k[4:] or 0))


def data_blocks(g) -> list[str]:
    return sorted([k for k in g.keys() if re.fullmatch(r'data\d+', k)], key=lambda k: int(k[4:]))


def _meas_lists(dg):
    ml = sorted([k for k in dg.keys() if re.fullmatch(r'measurementList\d+', k)], key=lambda k: int(k[15:]))
    if ml:
        return [dg[k] for k in ml]
    if 'measurementLists' in dg:          # SNIRF 1.1 alternative: arrays in one group
        return dg['measurementLists']
    raise ValueError('no measurementList')


def read_snirf(path, block: str | None = None, data: str | None = None) -> Recording:
    with h5py.File(path, 'r') as f:
        nb = nirs_blocks(f)
        if not nb:
            raise ValueError('no /nirs group')
        g = f[block or nb[0]]
        dbs = data_blocks(g)
        if not dbs:
            raise ValueError('no data block')
        dg = g[data or dbs[0]]
        x = np.asarray(dg['dataTimeSeries'][()], dtype=np.float64)
        t = np.asarray(dg['time'][()], dtype=np.float64).ravel()
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[0] != len(t) and x.shape[1] == len(t):
            x = x.T
        ml = _meas_lists(dg)
        chans = []
        if isinstance(ml, h5py.Group):
            n = len(ml['sourceIndex'][()])
            for i in range(n):
                chans.append(Channel(int(ml['sourceIndex'][i]), int(ml['detectorIndex'][i]),
                                     int(ml['wavelengthIndex'][i]) if 'wavelengthIndex' in ml else 0,
                                     int(ml['dataType'][i]),
                                     _s(ml['dataTypeLabel'][i]) if 'dataTypeLabel' in ml else '',
                                     data_unit(_s(ml['dataUnit'][i])) if 'dataUnit' in ml else '',
                                     int(ml['dataTypeIndex'][i]) if 'dataTypeIndex' in ml else 0))
        else:
            for m in ml:
                chans.append(Channel(_int(m, 'sourceIndex'), _int(m, 'detectorIndex'), _int(m, 'wavelengthIndex'),
                                     _int(m, 'dataType', 1), _s(m['dataTypeLabel']) if 'dataTypeLabel' in m else '',
                                     data_unit(_s(m['dataUnit'])) if 'dataUnit' in m else '',
                                     _int(m, 'dataTypeIndex', 0)))
        if len(t) == 2 and x.shape[0] != 2:          # SNIRF allows [start, step]
            t = t[0] + t[1] * np.arange(x.shape[0])
        pr = g['probe']
        wl = [float(v) for v in np.asarray(pr['wavelengths'][()]).ravel()]
        mo_ = [int(v) for v in np.asarray(pr['momentOrders'][()]).ravel()] if 'momentOrders' in pr else []
        sp = dp = None
        dim = 0
        for d, (sk, dk) in ((3, ('sourcePos3D', 'detectorPos3D')), (2, ('sourcePos2D', 'detectorPos2D'))):
            if sk in pr and dk in pr:
                a, b = np.atleast_2d(_arr(pr, sk)).astype(float), np.atleast_2d(_arr(pr, dk)).astype(float)
                if a.size and b.size and (np.nan_to_num(np.abs(a)).sum() + np.nan_to_num(np.abs(b)).sum()) > 0:
                    # NaN rows (optodes without a position) stay NaN -> n/a in optodes.tsv; the others are kept
                    sp, dp, dim = a, b, d
                    if d == 3 and a.shape[1] >= 3 and not np.any(np.nan_to_num(a[:, 2])) and not np.any(np.nan_to_num(b[:, 2])):
                        sp, dp, dim = a[:, :2], b[:, :2], 2      # all z = 0: a flat layout, not 3-D positions
                    break
        ns = max([c.source for c in chans] + [0 if sp is None else sp.shape[0]])
        nd = max([c.detector for c in chans] + [0 if dp is None else dp.shape[0]])
        sl = [_s(v) for v in np.asarray(pr['sourceLabels'][()]).ravel()] if 'sourceLabels' in pr else []
        dl = [_s(v) for v in np.asarray(pr['detectorLabels'][()]).ravel()] if 'detectorLabels' in pr else []
        stims = []
        for k in sorted([k for k in g.keys() if STIM_RX.fullmatch(k)], key=_stim_key):
            sg = g[k]
            nm = _s(sg['name']) if 'name' in sg else k
            dd = np.asarray(sg['data'][()], dtype=float) if 'data' in sg else np.zeros((0, 3))
            if dd.ndim == 1:
                dd = dd.reshape(1, -1) if dd.size >= 3 else np.zeros((0, 3))
            if dd.size and dd.shape[1] < 3 and dd.shape[0] >= 3:
                dd = dd.T
            stims.append(Stim(nm, dd))
        meta = {}
        if 'metaDataTags' in g:
            for k in g['metaDataTags'].keys():
                meta[k] = _s(g['metaDataTags'][k])
    lu = unit_symbol(meta.get('LengthUnit', ''))
    rec = Recording(x, t, chans, wl, ns, nd, sp, dp, dim, lu, sl, dl, stims,
                    {k: v for k, v in meta.items() if k in ('ManufacturerName', 'Model')}, 'snirf')
    rec.moment_orders = mo_
    rec.meta['_raw_tags'] = meta
    return rec


def read_snirf_all_blocks(path) -> Recording:
    """Recording of every /nirs/dataN block of the first nirs group, channels concatenated in block order (data1,
    data2, ...); all blocks must share one time vector. n_block1 = channel count of data1 (0 for a single block)."""
    with h5py.File(path, 'r') as f:
        nb = nirs_blocks(f)
        dbs = data_blocks(f[nb[0]]) if nb else []
    rec = read_snirf(path, data=dbs[0] if dbs else None)
    if len(dbs) < 2:
        return rec
    n1 = len(rec.channels)
    for db in dbs[1:]:
        r2 = read_snirf(path, data=db)
        if not np.array_equal(r2.time, rec.time):
            raise ValueError(f'{db}: time vector differs from {dbs[0]}')
        rec.data = np.column_stack([rec.data, r2.data])
        rec.channels = rec.channels + r2.channels
    rec.n_block1 = n1
    return rec


def _wstr(g, name, value):
    g.create_dataset(name, data=str(value), dtype=STR)


def write_snirf(rec: Recording, path, subject_id: str, date: str = 'unknown', time_: str = 'unknown') -> None:
    """SNIRF 1.1 from a Recording. date must already be de-identified (YYYY-MM-01 or 'unknown')."""
    rec.validate()
    with h5py.File(path, 'w') as f:
        _wstr(f, 'formatVersion', '1.1')
        g = f.create_group('nirs')
        md = g.create_group('metaDataTags')
        _wstr(md, 'SubjectID', subject_id)
        _wstr(md, 'MeasurementDate', date)
        _wstr(md, 'MeasurementTime', time_)
        _wstr(md, 'LengthUnit', rec.length_unit or 'mm')
        _wstr(md, 'TimeUnit', 's')
        _wstr(md, 'FrequencyUnit', 'Hz')
        for k in ('ManufacturerName', 'Model'):
            if rec.meta.get(k):
                _wstr(md, k, rec.meta[k])
        nch = len(rec.channels)
        n1 = rec.n_block1 if 0 < rec.n_block1 < nch else nch
        for bi, (lo, hi) in enumerate(((0, n1), (n1, nch)), 1):
            if hi <= lo:
                continue
            d = g.create_group(f'data{bi}')
            d.create_dataset('dataTimeSeries', data=np.asarray(rec.data[:, lo:hi], dtype=np.float64))
            d.create_dataset('time', data=np.asarray(rec.time, dtype=np.float64))
            for i, c in enumerate(rec.channels[lo:hi], 1):
                m = d.create_group(f'measurementList{i}')
                m.create_dataset('sourceIndex', data=np.int32(c.source))
                m.create_dataset('detectorIndex', data=np.int32(c.detector))
                m.create_dataset('wavelengthIndex', data=np.int32(c.wavelength))
                m.create_dataset('dataType', data=np.int32(c.data_type))
                m.create_dataset('dataTypeIndex', data=np.int32(0))
                if c.data_type_label:
                    _wstr(m, 'dataTypeLabel', c.data_type_label)
                if c.data_unit:
                    _wstr(m, 'dataUnit', c.data_unit)
        for i, s in enumerate(rec.stims, 1):
            sg = g.create_group(f'stim{i}')
            _wstr(sg, 'name', s.name)
            dd = np.asarray(s.data, dtype=np.float64)
            sg.create_dataset('data', data=dd if dd.size else np.zeros((0, 3)))
        for i, (aname, avals, aunit) in enumerate(rec.aux, 1):
            av = np.asarray(avals, dtype=np.float64).ravel()
            if av.shape[0] != len(rec.time):
                raise ValueError(f'aux {aname!r} has {av.shape[0]} values, {len(rec.time)} time points')
            ag = g.create_group(f'aux{i}')
            _wstr(ag, 'name', aname)
            ag.create_dataset('dataTimeSeries', data=av)
            ag.create_dataset('time', data=np.asarray(rec.time, dtype=np.float64))
            if aunit:
                _wstr(ag, 'dataUnit', aunit)
        p = g.create_group('probe')
        p.create_dataset('wavelengths', data=np.asarray(rec.wavelengths, dtype=np.float64))
        if rec.pos_dim and rec.source_pos is not None:
            key = 'Pos3D' if rec.pos_dim == 3 else 'Pos2D'
            p.create_dataset('source' + key, data=np.asarray(rec.source_pos, dtype=np.float64))
            p.create_dataset('detector' + key, data=np.asarray(rec.detector_pos, dtype=np.float64))
        else:
            # SNIRF requires a position array; zeros mark "not known" and are documented in README/optodes.tsv (n/a)
            p.create_dataset('sourcePos3D', data=np.zeros((rec.n_sources, 3)))
            p.create_dataset('detectorPos3D', data=np.zeros((rec.n_detectors, 3)))
        if rec.source_labels:
            p.create_dataset('sourceLabels', data=np.array(rec.source_labels, dtype=object), dtype=STR)
        if rec.detector_labels:
            p.create_dataset('detectorLabels', data=np.array(rec.detector_labels, dtype=object), dtype=STR)


def deidentify_date(v: str) -> str:
    m = DATE_RX.match(v or '')
    return f'{m.group(1)}-{m.group(2)}-01' if m else 'unknown'


def _aux_is_clock(g) -> bool:
    try:
        nm = g['name'][()]
        nm = (nm[0] if hasattr(nm, '__len__') and not isinstance(nm, (bytes, str)) else nm)
        nm = nm.decode('utf-8', 'replace') if isinstance(nm, bytes) else str(nm)
    except Exception:  # noqa: BLE001
        nm = ''
    if re.search(r'time ?stamp|clock|date|wall|utc|epoch|hh:?mm', nm, re.I):
        return True
    try:
        d = g['dataTimeSeries'][()]
        import numpy as _np
        d = _np.asarray(d, dtype=float).ravel()
        # values in the range of POSIX seconds/ms or yyyymmdd stamps: absolute time
        return bool(d.size and _np.nanmedian(_np.abs(d)) > 1e8)
    except Exception:  # noqa: BLE001
        return False


def apply_type_override(channels, ov):
    """Dataset config `data_type_override` {dataType, dataTypeLabel[, from_label]} on Recording channels (in place);
    returns the number changed. from_label limits it to channels whose source dataTypeLabel equals that value."""
    n = 0
    for c in channels:
        if ov.get('from_label') is not None and c.data_type_label.strip().lower() != str(ov['from_label']).strip().lower():
            continue
        c.data_type = int(ov['dataType'])
        c.data_type_label = str(ov.get('dataTypeLabel') or '')
        n += 1
    return n


def _fix_data_blocks(go, edits, ov):
    """In a copied /nirs group: dataTimeSeries stored channel x time (shape[0] != len(time)) is written time x channel
    (the SNIRF layout readers expect; values unchanged), and the configured dataType override is applied."""
    for dk in data_blocks(go):
        dg = go[dk]
        if 'dataTimeSeries' in dg and 'time' in dg:
            x = dg['dataTimeSeries'][()]
            nt = np.asarray(dg['time'][()]).size
            if x.ndim == 2 and x.shape[0] != nt and x.shape[1] == nt and nt != 2:
                del dg['dataTimeSeries']
                dg.create_dataset('dataTimeSeries', data=np.ascontiguousarray(x.T))
                edits['transposed_data'] = edits.get('transposed_data', 0) + 1
        try:
            mls = _meas_lists(dg)
        except ValueError:
            mls = []
        if isinstance(mls, h5py.Group):
            vals = [_s(v) for v in np.asarray(mls['dataUnit'][()]).ravel()] if 'dataUnit' in mls else []
            if vals and all(v and data_unit(v) == '' for v in vals):
                del mls['dataUnit']
                edits['dropped_dataUnit_dimensionless'] = edits.get('dropped_dataUnit_dimensionless', 0) + len(vals)
        else:
            for m in mls:
                if 'dataUnit' in m and _s(m['dataUnit']) and data_unit(_s(m['dataUnit'])) == '':
                    del m['dataUnit']
                    edits['dropped_dataUnit_dimensionless'] = edits.get('dropped_dataUnit_dimensionless', 0) + 1
        if ov:
            for m in _meas_lists(dg) if not isinstance(_meas_lists(dg), h5py.Group) else []:
                lab = _s(m['dataTypeLabel']) if 'dataTypeLabel' in m else ''
                if ov.get('from_label') is not None and lab.strip().lower() != str(ov['from_label']).strip().lower():
                    continue
                if 'dataType' in m:
                    del m['dataType']
                m.create_dataset('dataType', data=np.int32(int(ov['dataType'])))
                if 'dataTypeLabel' in m:
                    del m['dataTypeLabel']
                if ov.get('dataTypeLabel'):
                    _wstr(m, 'dataTypeLabel', ov['dataTypeLabel'])
                edits['data_type_override'] = edits.get('data_type_override', 0) + 1


def _max_optode_index(go):
    """Largest sourceIndex / detectorIndex used by any measurement list of a /nirs group."""
    ms = md = 0
    for dk in data_blocks(go):
        try:
            mls = _meas_lists(go[dk])
        except ValueError:
            continue
        if isinstance(mls, h5py.Group):
            s_ = np.asarray(mls['sourceIndex'][()]).ravel() if 'sourceIndex' in mls else np.zeros(0)
            d_ = np.asarray(mls['detectorIndex'][()]).ravel() if 'detectorIndex' in mls else np.zeros(0)
            ms, md = max([ms] + [int(v) for v in s_]), max([md] + [int(v) for v in d_])
        else:
            for m in mls:
                if 'sourceIndex' in m:
                    ms = max(ms, int(np.asarray(m['sourceIndex'][()]).ravel()[0]))
                if 'detectorIndex' in m:
                    md = max(md, int(np.asarray(m['detectorIndex'][()]).ravel()[0]))
    return ms, md


def _drop_stale_pos3d(go, pr, edits):
    """sourcePos3D/detectorPos3D with fewer rows than the source/detector indices the measurement lists use belong
    to another montage (osf_6skpg: 21 sources and 11 detectors in labels, 2-D positions and measurement lists, 3-D
    arrays 20x3 / 16x3). Readers index them by sourceIndex and fail. Both 3-D arrays are left out of the copy when
    the 2-D arrays cover every index (positions come from the 2-D layout; nothing is invented); otherwise unchanged."""
    if 'sourcePos3D' not in pr or 'detectorPos3D' not in pr or 'sourcePos2D' not in pr or 'detectorPos2D' not in pr:
        return
    ms, md = _max_optode_index(go)
    s3, d3 = np.atleast_2d(np.asarray(pr['sourcePos3D'][()])), np.atleast_2d(np.asarray(pr['detectorPos3D'][()]))
    s2, d2 = np.atleast_2d(np.asarray(pr['sourcePos2D'][()])), np.atleast_2d(np.asarray(pr['detectorPos2D'][()]))
    if (s3.shape[0] >= ms and d3.shape[0] >= md) or s2.shape[0] < ms or d2.shape[0] < md:
        return
    del pr['sourcePos3D']
    del pr['detectorPos3D']
    edits['dropped_stale_pos3D'] = edits.get('dropped_stale_pos3D', 0) + 1


def _fix_probe(go, edits):
    """In a copied /nirs group: landmarkLabels stored as a 2-D (1, N) or (N, 1) string array (NeuroDOT ndot2snirf
    export) is written as the 1-D string array SNIRF v1.1 specifies (`["s",...]`); labels and order unchanged."""
    pr = go.get('probe')
    if pr is None:
        return
    _drop_stale_pos3d(go, pr, edits)
    if 'landmarkLabels' not in pr:
        return
    a = np.asarray(pr['landmarkLabels'][()])
    if a.ndim == 2 and 1 in a.shape:
        vals = [v.decode('utf-8', 'replace') if isinstance(v, bytes) else str(v) for v in a.ravel()]
        del pr['landmarkLabels']
        pr.create_dataset('landmarkLabels', data=np.array(vals, dtype=object), dtype=STR)
        edits['landmarkLabels_1d'] = edits.get('landmarkLabels_1d', 0) + 1


def sanitized_copy(src, dst, subject_id: str, length_unit: str | None = None, force_unit: str | None = None,
                   data_type_override: dict | None = None) -> dict:
    """Copy every object of src into dst unchanged except metaDataTags (see module doc). A file whose only block is
    named /nirs1 (or /nirsN) is written as /nirs, the name readers such as MNE open; content unchanged.
    A missing LengthUnit is taken from `length_unit` (dataset config with evidence) and is never defaulted when the
    file stores non-zero positions. Returns counts of edits."""
    edits = {'subject_id': 0, 'date': 0, 'dropped_tags': 0, 'kept_tags': 0, 'extra_nirs_blocks': 0, 'renamed_block': 0}
    with h5py.File(src, 'r') as fi, h5py.File(dst, 'w') as fo:
        for a, v in fi.attrs.items():
            fo.attrs[a] = v
        blocks = nirs_blocks(fi)
        for k in fi.keys():
            if re.fullmatch(r'nirs\d*', k):
                kout = 'nirs' if len(blocks) == 1 else k
                if kout != k:
                    edits['renamed_block'] += 1
                go = fo.create_group(kout)
                gi = fi[k]
                for a, v in gi.attrs.items():
                    go.attrs[a] = v
                std = [kk for kk in gi.keys() if re.fullmatch(r'stim\d+', kk)]
                nxt = max([int(kk[4:]) for kk in std] + [0])
                for kk in sorted(gi.keys(), key=_stim_key):
                    if kk == 'metaDataTags':
                        continue
                    if STIM_RX.fullmatch(kk) and not re.fullmatch(r'stim\d+', kk):
                        # non-standard stim group name (readers such as MNE fail on it): stored as stim<N>, a missing
                        # `name` dataset gets the original suffix; data unchanged
                        nxt += 1
                        fi.copy(gi[kk], go, name=f'stim{nxt}')
                        if 'name' not in go[f'stim{nxt}']:
                            _wstr(go[f'stim{nxt}'], 'name', kk[4:].lstrip('_.') or kk)
                        edits['renamed_stim'] = edits.get('renamed_stim', 0) + 1
                        continue
                    if STIM_RX.fullmatch(kk) and 'name' not in gi[kk]:
                        fi.copy(gi[kk], go, name=kk)
                        _wstr(go[kk], 'name', kk[4:])
                        edits['stim_name_added'] = edits.get('stim_name_added', 0) + 1
                        continue
                    if re.fullmatch(r'aux\d+', kk) and _aux_is_clock(gi[kk]):
                        # aux channels holding wall-clock time stamps carry the real recording date/time (a review
                        # found them after the depositor had removed the date tags): not copied
                        edits['dropped_clock_aux'] = edits.get('dropped_clock_aux', 0) + 1
                        continue
                    fi.copy(gi[kk], go, name=kk)
                md = go.create_group('metaDataTags')
                tags = gi['metaDataTags'] if 'metaDataTags' in gi else {}
                for t in tags.keys() if tags else []:
                    if t in KEEP_TAGS:
                        fi.copy(tags[t], md, name=t)
                        edits['kept_tags'] += 1
                    elif t not in ('SubjectID', 'MeasurementDate'):
                        edits['dropped_tags'] += 1
                _wstr(md, 'SubjectID', subject_id)
                edits['subject_id'] += 1
                old = _s(tags['MeasurementDate']) if tags and 'MeasurementDate' in tags else ''
                new = deidentify_date(old)
                if new != old:
                    edits['date'] += 1
                _wstr(md, 'MeasurementDate', new)
                if force_unit:
                    # dataset config with evidence: the stated unit is wrong (same probe stated in two units)
                    if 'LengthUnit' in md:
                        del md['LengthUnit']
                    _wstr(md, 'LengthUnit', force_unit)
                    edits['forced_LengthUnit'] = edits.get('forced_LengthUnit', 0) + 1
                if 'LengthUnit' not in md:
                    pr = gi.get('probe')
                    has_pos = False
                    if pr is not None:
                        for kk in ('sourcePos3D', 'sourcePos2D', 'detectorPos3D', 'detectorPos2D'):
                            if kk in pr and np.any(np.asarray(pr[kk][()], dtype=float)):
                                has_pos = True
                    if has_pos and not length_unit:
                        raise ValueError('LengthUnit missing in a source with optode positions (set length_unit in the '
                                         'dataset config only with evidence)')
                    _wstr(md, 'LengthUnit', length_unit or 'mm')
                    edits['added_LengthUnit'] = edits.get('added_LengthUnit', 0) + 1
                for t in ('LengthUnit', 'TimeUnit'):
                    if t in md and unit_symbol(_s(md[t])) != _s(md[t]):
                        v_ = unit_symbol(_s(md[t]))
                        del md[t]
                        _wstr(md, t, v_)
                        edits[t + '_symbol'] = edits.get(t + '_symbol', 0) + 1
                for req, val in (('MeasurementTime', 'unknown'), ('TimeUnit', 's'), ('FrequencyUnit', 'Hz')):
                    if req not in md:
                        _wstr(md, req, val)
                        edits.setdefault('added_' + req, 0)
                        edits['added_' + req] += 1
                _fix_data_blocks(go, edits, data_type_override)
                _fix_probe(go, edits)
                if len(blocks) > 1 and k != blocks[0]:
                    edits['extra_nirs_blocks'] += 1
            else:
                fi.copy(fi[k], fo, name=k)
    return edits


def source_event_rows(path):
    """Independent count of the real events in a SNIRF file, read straight from HDF5 (not via Recording):
    unique (onset, name) rows over all /nirs*/stim* groups, placeholder groups (fewer than 3 columns, or a
    single all-zero row) excluded. Returns (raw_rows, unique_rows)."""
    raw, uniq = 0, set()
    with h5py.File(path, 'r') as f:
        g = f[nirs_blocks(f)[0]]
        for k in g.keys():
            if not STIM_RX.fullmatch(k) or 'data' not in g[k]:
                continue
            d = np.atleast_2d(np.asarray(g[k]['data'][()], dtype=float))
            if d.shape[1] < 3 and d.shape[0] >= 3:
                d = d.T
            nm = _s(g[k]['name']) if 'name' in g[k] else k
            if d.size == 0 or d.shape[1] < 3 or (d.shape[0] == 1 and not np.any(d)):
                continue
            for r in d:
                raw += 1
                uniq.add((round(float(r[0]), 6), nm))
    return raw, len(uniq)
