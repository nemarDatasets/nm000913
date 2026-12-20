"""Gowerlabs LUMO recordings (``<name>.LUMO/`` folders) into the Recording model, pure Python (no Gowerlabs software).

Format as read by Gowerlabs' own MATLAB reader lumomat (github.com/Gowerlabs/lumomat, +lumofile/read_lumo.m,
private/load_lumo_desc.m, private/load_lumo_enum.m, write_SNIRF.m) and checked on the files of
doi:10.17632/84gbpd8s5s (LUMO file version 0.1.1, software 0.5.0; goal300 lane, Nov 2026):

* ``metadata.toml``: ``lumo_file_version``, ``[file_names]`` (recordingdata / hardware / event / layout / log file
  names) and ``[[intensity_files]]`` (``file_name``, ``time_range`` = [first, last] frame time in ms after ``t_0``).
* ``recordingdata.toml`` ``[variables]``: ``wavelength`` (nm), ``nodes``, ``n_srcs``, ``n_dets``, ``n_chans``,
  ``chans_list`` (one [global source, global detector, wavelength index] triple per channel, 1-based),
  ``chans_list_act`` (1 = channel valid, lumomat keeps ``~act`` as the saturation flag), ``framerate`` (Hz),
  ``number_of_frames``, ``t_0`` (ms, epoch).
* ``intensity_NN.bin``: 48-byte header (uint8 magic 0x92, 3 x uint8 version, 4 reserved, uint64 n_chans, uint64
  n_frames, 20 reserved, uint8 'more chunks follow' flag (0 on the last chunk), uint8 big-endian flag, 2 reserved),
  then float32 little-endian values frame-major (n_frames x n_chans; lumomat ``fread([nchns, nframes])``).
* ``hardware.toml``: ``[[Hub.Group.Node]]`` with ``node_id`` and its ``[[...Source]]`` (description
  ``SRC<A|B|C>_<wl>nm``, ``group_location_index`` = global source index, ``Source_power``) and ``[[...Detector]]``
  (description ``ADC Detector Channel <k>``, ``group_location_index`` = global detector index). Optodes per tile:
  sources A/B/C, detectors 1-4 (k = 0..3 in files before version 0.4, 1..4 from 0.4 on).
* ``layout.json`` (optional): ``docks`` (``dock_id`` 'dock_<node id>': a tile takes the id of its dock) with
  ``optodes`` (``optode_id`` 'optode_<1-4|a-c>', ``coordinates_3d`` x/y/z). The file states no unit; lumomat's
  SNIRF writer labels these coordinates mm (``LengthUnit 'mm'``), so the unit is left to the dataset config.
* ``events.toml`` (optional): ``[[events]]`` ``name``, ``Timestamp`` (ms after ``t_0``; a string before 0.4).

Output: one raw CW amplitude channel (SNIRF dataType 1) per chans_list entry, S<global source>_D<global detector>,
sorted by (source, detector, wavelength); time = frame index / framerate (first frame at 0 s); event onsets =
(Timestamp - first frame time) / 1000 s, so onsets and samples share one origin. Events before the first or after
the last frame are left out (counted in the notes). Values are written as stored (float32 -> float64).
"""
from __future__ import annotations

import json
import os
import re
import struct
import tomllib

import numpy as np

from .model import CW_AMPLITUDE, Channel, Recording, Stim

MAGIC = 0x92
HDR = 48
SRC_RX = re.compile(r'^SRC([ABC])_(\d+)nm$')
DET_RX = re.compile(r'^ADC Detector Channel (\d+)$')


def _toml(path):
    with open(path, 'rb') as f:
        return tomllib.load(f)


def _version(s):
    v = [int(x) for x in str(s).split('.')]
    return tuple(v + [0] * (3 - len(v)))


def read_intensity(path, n_chans=None):
    """One intensity_NN.bin -> (array (n_frames, n_chans) float32, header dict)."""
    with open(path, 'rb') as f:
        b = f.read()
    if len(b) < HDR or b[0] != MAGIC:
        raise ValueError(f'{os.path.basename(path)}: not a LUMO intensity file (magic {b[:1].hex()})')
    nch, nfr = struct.unpack('<QQ', b[8:24])
    more, bigend = b[44], b[45]
    if bigend:
        raise ValueError(f'{os.path.basename(path)}: big-endian intensity data is not supported')
    if n_chans is not None and nch != n_chans:
        raise ValueError(f'{os.path.basename(path)}: {nch} channels, recordingdata says {n_chans}')
    need = HDR + 4 * nch * nfr
    if len(b) != need:
        raise ValueError(f'{os.path.basename(path)}: {len(b)} bytes, header implies {need}')
    x = np.frombuffer(b, dtype='<f4', offset=HDR).reshape(nfr, nch)
    return x, {'version': tuple(b[1:4]), 'n_chans': nch, 'n_frames': nfr, 'more': bool(more)}


def read_lumo(files) -> Recording:
    """files: {file name inside the .LUMO folder: local path} (or a .LUMO directory path)."""
    if isinstance(files, (str, os.PathLike)):
        d = str(files)
        files = {n: os.path.join(d, n) for n in os.listdir(d)}
    files = {os.path.basename(k): v for k, v in files.items()}
    if 'metadata.toml' not in files:
        raise ValueError('LUMO: metadata.toml missing')
    md = _toml(files['metadata.toml'])
    ver = _version(md.get('lumo_file_version', '0'))
    fn = md.get('file_names') or {}
    rd_name = fn.get('recordingdata_file', 'recordingdata.toml')
    # before version 0.2 the hardware description was named layout_file and the cap layout was layout.json
    hw_name = fn.get('hardware_file') or fn.get('layout_file') or 'hardware.toml'
    lay_name = fn.get('layout_file', 'layout.json') if fn.get('hardware_file') else 'layout.json'
    for need in (rd_name, hw_name):
        if need not in files:
            raise ValueError(f'LUMO: {need} missing')
    var = _toml(files[rd_name]).get('variables') or {}
    wls = [float(w) for w in var['wavelength']]
    nch = int(var['n_chans'])
    chl = np.asarray(var['chans_list'], dtype=int).reshape(-1, 3)
    if len(chl) != nch:
        raise ValueError(f'LUMO: chans_list has {len(chl)} entries, n_chans {nch}')
    fps = float(var['framerate'])
    # intensity chunks in time order
    ints = sorted(md.get('intensity_files') or [], key=lambda e: e['time_range'][0])
    if not ints:
        raise ValueError('LUMO: no intensity_files in metadata.toml')
    parts, notes = [], []
    for k, e in enumerate(ints):
        if e['file_name'] not in files:
            raise ValueError(f"LUMO: {e['file_name']} missing")
        x, h = read_intensity(files[e['file_name']], nch)
        if h['more'] == (k == len(ints) - 1):
            raise ValueError(f"LUMO: {e['file_name']} chunk flag says {'more' if h['more'] else 'last'} chunk")
        parts.append(x)
    data = np.concatenate(parts, axis=0).astype(np.float64)
    nfr = data.shape[0]
    if var.get('number_of_frames') is not None and int(var['number_of_frames']) != nfr:
        notes.append(f"intensity files hold {nfr} frames, recordingdata number_of_frames {var['number_of_frames']}")
    t_first_ms = float(ints[0]['time_range'][0])
    time = np.arange(nfr, dtype=np.float64) / fps
    # hardware: global source/detector index -> (node id, optode id)
    hw = _toml(files[hw_name])
    nodes = hw['Hub']['Group']['Node']
    nodes = nodes if isinstance(nodes, list) else [nodes]
    src_opt, det_opt, powers = {}, {}, {}
    for nd in nodes:
        nid = int(nd['node_id'])
        for s in nd.get('Source') or []:
            m = SRC_RX.match(str(s['description']))
            if not m:
                raise ValueError(f"LUMO: unknown source description {s['description']!r}")
            if float(m.group(2)) not in wls:
                raise ValueError(f"LUMO: source {s['description']} wavelength not in recordingdata {wls}")
            gi = int(s['group_location_index'])
            prev = src_opt.setdefault(gi, (nid, 'optode_' + m.group(1).lower()))
            if prev != (nid, 'optode_' + m.group(1).lower()):
                raise ValueError(f'LUMO: global source {gi} on two optodes')
            if s.get('Source_power') is not None:
                powers.setdefault(nid, set()).add(float(s['Source_power']))
        for dd in nd.get('Detector') or []:
            m = DET_RX.match(str(dd['description']))
            if not m:
                raise ValueError(f"LUMO: unknown detector description {dd['description']!r}")
            k = int(m.group(1)) + (1 if ver < (0, 4, 0) else 0)
            if not 1 <= k <= 4:
                raise ValueError(f"LUMO: detector {dd['description']!r} outside optodes 1-4")
            det_opt[int(dd['group_location_index'])] = (nid, f'optode_{k}')
    n_src, n_det = int(var.get('n_srcs') or max(src_opt)), int(var.get('n_dets') or max(det_opt))
    if not (chl[:, 0].max() <= n_src and chl[:, 1].max() <= n_det and chl[:, 2].max() <= len(wls) and chl.min() >= 1):
        raise ValueError('LUMO: chans_list index outside n_srcs / n_dets / wavelengths')
    order = sorted(range(nch), key=lambda i: (chl[i, 0], chl[i, 1], chl[i, 2]))
    chans = [Channel(int(chl[i, 0]), int(chl[i, 1]), int(chl[i, 2]), CW_AMPLITUDE) for i in order]
    data = data[:, order]
    act = var.get('chans_list_act')
    if act is not None and len(act) == nch:
        n_bad = int(sum(1 for a in act if not a))
        if n_bad:
            notes.append(f'{n_bad} of {nch} channels flagged not valid (saturated) by the LUMO software '
                         '(recordingdata chans_list_act = 0); values kept as recorded')
    # positions from the embedded layout
    spos = dpos = None
    if lay_name in files:
        with open(files[lay_name], encoding='utf-8') as f:
            lo = json.load(f)
        opt = {}
        for dk in lo.get('docks') or []:
            m = re.match(r'^dock_(\d+)$', str(dk.get('dock_id')))
            if not m:
                continue
            for o in dk.get('optodes') or []:
                c = o.get('coordinates_3d')
                if c:
                    opt[(int(m.group(1)), str(o.get('optode_id')).lower())] = (float(c['x']), float(c['y']), float(c['z']))
        try:
            spos = np.array([opt[src_opt[i]] for i in range(1, n_src + 1)])
            dpos = np.array([opt[det_opt[i]] for i in range(1, n_det + 1)])
        except KeyError as e:
            notes.append(f'layout.json has no 3-D position for optode {e}; positions not converted')
            spos = dpos = None
    else:
        notes.append('no layout.json in the LUMO folder; positions not converted')
    # events
    stims = []
    ev_name = fn.get('event_file', 'events.toml')
    if ev_name in files:
        evs = _toml(files[ev_name]).get('events') or []
        by, out_ = {}, 0
        t_last = time[-1] if nfr else 0.0
        for e in evs:
            on = (float(e['Timestamp']) - t_first_ms) / 1000.0
            if on < 0 or on > t_last:
                out_ += 1
                continue
            by.setdefault(str(e['name']), []).append(on)
        for name, ons in by.items():
            ons = np.sort(np.array(ons))
            stims.append(Stim(name, np.column_stack([ons, np.zeros(len(ons)), np.ones(len(ons))]), duration_known=False))
        if out_:
            notes.append(f'{out_} event marker(s) stamped before the first or after the last intensity frame are left '
                         'out (events.toml Timestamp outside the recorded frames)')
        notes.append(f'event onsets = events.toml Timestamp (ms after recording start) minus the first frame time '
                     f'({t_first_ms:g} ms); markers have no duration')
    rec = Recording(data, time, chans, wls, n_src, n_det,
                    source_pos=spos, detector_pos=dpos, pos_dim=3 if spos is not None else 0, length_unit='',
                    source_labels=[f'{src_opt[i][0]}{src_opt[i][1][-1].upper()}' if i in src_opt else f'S{i}'
                                   for i in range(1, n_src + 1)],
                    detector_labels=[f'{det_opt[i][0]}-{det_opt[i][1][-1]}' if i in det_opt else f'D{i}'
                                     for i in range(1, n_det + 1)],
                    stims=stims, source_format=f"lumo {'.'.join(map(str, ver))}")
    rec.notes.append(f'Gowerlabs LUMO file version {".".join(map(str, ver))}: {len(ints)} intensity file(s), '
                     f'{nch} channels (every source x detector x wavelength combination the file lists), '
                     f'{len(nodes)} tiles, {fps:g} Hz; raw intensity as stored (float32, unit not stated)')
    rec.notes += notes
    rec.meta['_lumo'] = {'version': '.'.join(map(str, ver)), 'software_version': md.get('software_version'),
                         'n_tiles': len(nodes), 'framerate': fps,
                         'source_power': {str(k): sorted(v) for k, v in sorted(powers.items())}}
    rec.meta['_forbidden'] = []
    return rec
