"""Resolve census virtual paths ('a.zip!dir/b.7z!x.snirf') to local files, extracting archive members into a work dir.

The download tree is opened read-only; extracted members go to <work>/stage/. Members needed from one archive are
extracted in one pass (7z/tar/rar cannot be read at random cheaply).
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tarfile
import zipfile

PYLIB = '<workspace>'
ARCH_RX = re.compile(r'(?i)\.(zip|7z|rar|tar|tgz|tar\.gz|tar\.bz2|tbz2|tar\.xz|txz)$')


def _need_pylib():
    if PYLIB not in sys.path and os.path.isdir(PYLIB):
        sys.path.append(PYLIB)       # appended: the job's own numpy/h5py stay first


def kind(name):
    n = name.lower()
    if n.endswith('.zip'):
        return 'zip'
    if n.endswith('.7z'):
        return '7z'
    if n.endswith('.rar'):
        return 'rar'
    return 'tar'


def list_members(path, name=None):
    k = kind(name or path)
    if k == 'zip' or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return [i.filename for i in z.infolist() if not i.is_dir()]
    if k == '7z':
        _need_pylib()
        import py7zr
        with py7zr.SevenZipFile(path) as z:
            return [i.filename for i in z.list() if not i.is_directory]
    if k == 'rar':
        _need_pylib()
        import libarchive
        with libarchive.file_reader(path) as arc:
            return [e.pathname for e in arc if e.isfile]
    with tarfile.open(path) as t:
        return [m.name for m in t.getmembers() if m.isfile()]


def _dest(work, archive, member):
    h = hashlib.sha1((archive + '!' + member).encode()).hexdigest()[:16]
    d = os.path.join(work, 'stage', h)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, os.path.basename(member) or 'member')


def extract_many(path, members, work, name=None):
    """{member: local_path} for every member in `members` (one pass)."""
    out = {}
    todo = [m for m in members if not os.path.exists(_dest(work, path, m))]
    for m in members:
        if m not in todo:
            out[m] = _dest(work, path, m)
    if not todo:
        return out
    k = kind(name or path)
    want = set(todo)
    if k == 'zip' or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for m in todo:
                dst = _dest(work, path, m)
                with z.open(m) as src, open(dst + '.part', 'wb') as f:
                    shutil.copyfileobj(src, f, 8 << 20)
                os.replace(dst + '.part', dst)
                out[m] = dst
    elif k == '7z':
        _need_pylib()
        import py7zr
        tmp = os.path.join(work, 'stage', '_7z_' + hashlib.sha1(path.encode()).hexdigest()[:10])
        with py7zr.SevenZipFile(path) as z:
            z.extract(path=tmp, targets=list(want))
        for m in todo:
            p = os.path.join(tmp, m)
            if os.path.exists(p):
                dst = _dest(work, path, m)
                os.replace(p, dst)
                out[m] = dst
    elif k == 'rar':
        _need_pylib()
        import libarchive
        with libarchive.file_reader(path) as arc:
            for e in arc:
                if e.pathname in want and e.isfile:
                    dst = _dest(work, path, e.pathname)
                    with open(dst + '.part', 'wb') as f:
                        for blk in e.get_blocks():
                            f.write(blk)
                    os.replace(dst + '.part', dst)
                    out[e.pathname] = dst
    else:
        with tarfile.open(path) as t:
            for m in t:
                if m.isfile() and m.name in want:
                    dst = _dest(work, path, m.name)
                    with t.extractfile(m) as src, open(dst + '.part', 'wb') as f:
                        shutil.copyfileobj(src, f, 8 << 20)
                    os.replace(dst + '.part', dst)
                    out[m.name] = dst
                    want.discard(m.name)
                    if not want:
                        break       # all wanted members written: do not gunzip the rest (dryad_gxd2547xn)
    missing = [m for m in members if m not in out]
    if missing:
        raise FileNotFoundError(f'{len(missing)} members not extracted from {os.path.basename(path)}')
    return out


class Stager:
    """Resolves virtual paths below one download root; caches archive listings and extracted nested archives."""

    def __init__(self, root, work):
        self.root, self.work = root, work
        self._lists = {}
        self._nested = {}

    def _archive_local(self, parts):
        """Local path of the archive named by parts (['a.zip', 'in/b.7z']), extracting nested levels."""
        key = '!'.join(parts)
        if key in self._nested:
            return self._nested[key]
        if len(parts) == 1:
            p = os.path.join(self.root, parts[0])
        else:
            outer = self._archive_local(parts[:-1])
            p = extract_many(outer, [parts[-1]], self.work, name=parts[-2])[parts[-1]]
        self._nested[key] = p
        return p

    def members(self, archive_parts):
        key = '!'.join(archive_parts)
        if key not in self._lists:
            self._lists[key] = list_members(self._archive_local(archive_parts), archive_parts[-1])
        return self._lists[key]

    def resolve_many(self, vpaths):
        """{vpath: local path}; groups members per archive."""
        out, groups = {}, {}
        for v in vpaths:
            parts = v.split('!')
            if len(parts) == 1:
                out[v] = os.path.join(self.root, v)
            else:
                groups.setdefault(tuple(parts[:-1]), []).append((v, parts[-1]))
        for arch, items in groups.items():
            lp = self._archive_local(list(arch))
            got = extract_many(lp, [m for _, m in items], self.work, name=arch[-1])
            for v, m in items:
                out[v] = got[m]
        return out

    def siblings(self, vpath, exts):
        """Virtual paths of files next to vpath sharing its stem, for the given extensions (NIRx sets)."""
        parts = vpath.split('!')
        stem = re.sub(r'\.[^./]+$', '', parts[-1])
        if len(parts) == 1:
            cands = [stem + e for e in exts]
            return [c for c in cands if os.path.exists(os.path.join(self.root, c))]
        mem = set(self.members(parts[:-1]))
        pre = '!'.join(parts[:-1]) + '!'
        out = []
        missing = []
        for e in exts:
            for c in (stem + e, stem + e.upper()):
                if c in mem:
                    out.append(pre + c)
                    break
            else:
                missing.append(e)
        arch = parts[-2]
        if missing and re.sub(r'(?i)\.zip$', '', os.path.basename(arch)) == os.path.basename(parts[-1]):
            # single-file zip '<stem>.wl1.zip' holding only '<stem>.wl1' (github_gmgiorjiani): the other files of
            # the set sit next to the zip, plain ('<stem>.hdr') or zipped one per file ('<stem>.wl2.zip!<stem>.wl2')
            d = os.path.dirname(arch)
            b = os.path.basename(stem)
            outer = parts[:-2]
            up = set(self.members(outer)) if outer else None
            opre = '!'.join(outer) + '!' if outer else ''

            def there(rel):
                return (rel in up) if up is not None else os.path.exists(os.path.join(self.root, rel))
            for e in missing:
                for x in (e, e.upper()):
                    plain = os.path.join(d, b + x) if d else b + x
                    if there(plain):
                        out.append(opre + plain)
                        break
                    z = plain + '.zip'
                    if there(z):
                        inner = self.members(outer + [z])
                        hit = [m for m in inner if os.path.basename(m) == b + x]
                        if len(hit) == 1:
                            out.append(opre + z + '!' + hit[0])
                            break
        return out
