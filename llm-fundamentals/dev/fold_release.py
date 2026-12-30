"""Build the complete Fold guide and an offline copy from archived evidence and Git tags.

Requires the local exp/ tags and data directory. No network, GPU or model loading.
Use fold_guide.py alone for a single HTML page or for incomplete studies.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import fold_guide as guide

ROOT = Path(__file__).resolve().parents[2]
NAME = '2026-12-29-fold'
INSTRUCTIONS = f"""Extract the whole archive, then open {NAME}/index.html in a browser.
All plots, traces and linked measurements work offline. The tag and directory
for each study are in {NAME}/experiments.tsv. Reports and Python dependencies
are under llm-fundamentals alongside the saved numeric evidence. Local links
to the original data directory in Markdown refer to the lab machine.

To check all files on Linux, run this in the extracted directory
    sha256sum -c SHA256SUMS

To regenerate the page from the saved measurements with Python 3.10 or newer
    python3 llm-fundamentals/dev/fold_guide.py --data . -o {NAME}/rebuilt.html

To recount both headline results with NumPy and Make, from this directory
    make -C llm-fundamentals/00248-path-deploy audit DATA="$PWD/llm-fundamentals" PYTHON=python3
    make -C llm-fundamentals/00256-path-detail audit DATA="$PWD/llm-fundamentals" PYTHON=python3

These CPU checks use saved scores and the original timing records.
The original corpus, model checkpoints, runtime environment and full Git
history are separate. See the individual Makefiles to rerun model inference.
The included source manifests record files as they appeared at each tag.
"""


def tag_files(tag, manifest, root=ROOT):
    """Read tagged blobs without relying on a matching working tree."""
    entries = {}
    for row in manifest.splitlines():
        digest, name = row.split('  ', 1)
        path = Path(name)
        guide.require(path.parts[:1] == ('llm-fundamentals',) and '..' not in path.parts
                      and path.as_posix() == name and '\\' not in name,
                      f'unsafe source path {name}')
        guide.require(name not in entries, f'duplicate source path {name}')
        entries[name] = digest
    guide.require(any(file.endswith('.py') for file in entries), f'no source for {tag}')
    requests = ''.join(f'{tag}:{file}\n' for file in entries)
    blobs = BytesIO(check_output(['git','cat-file','--batch'], cwd=root, input=requests.encode()))
    for name, expected in entries.items():
        header = blobs.readline().split()
        guide.require(len(header)==3 and header[1]==b'blob', f'missing {tag}:{name}')
        body = blobs.read(int(header[2]))
        guide.require(blobs.read(1)==b'\n' and sha256(body).hexdigest()==expected,
                      f'hash mismatch for {tag}:{name}')
        yield name, body


def collect(root):
    plots, source = guide.collect(data=root)
    files = {}
    rows = ['experiment\ttag\tcommit\treport_in_repository\tdata_archive']
    for record in source:
        n = record['id']
        guide.require('file' in record, f'missing F{n}')
        folder = record['file'].parent
        archive = folder.parent
        checks = archive/f'checks-F{n}'
        tag = f'exp/{n:05}'
        commit = check_output(['git','rev-parse',tag], cwd=ROOT, text=True).strip()
        remote = checks/'remote.log'
        guide.require(f'{commit}\trefs/tags/{tag}' in remote.read_text().splitlines(),
                      f'{tag} differs from published reference')
        manifest = checks/'source.sha256'
        report = None
        for name, body in tag_files(tag, manifest.read_text()):
            guide.require(files.setdefault(name,body)==body, f'different revisions of {name}')
            if name.startswith(f'llm-fundamentals/{n:05}-') and name.endswith('/README.md'):
                report = name
        guide.require(report, f'missing report for {tag}')
        rows.append(f'F{n}\t{tag}\t{commit}\t{report}\t{archive.relative_to(root).as_posix()}')
        evidence = {manifest, remote, record['file'], folder/'setup.json'}
        if record['file'].name=='verified.json':
            evidence.add(folder/'scores.json')
        if n==248:
            control = folder/'dense.json'
            expected = json.loads((folder/'setup.json').read_bytes())['dense']
            guide.require(guide.digest(control)==expected, 'F248 Dense control hash mismatch')
            evidence.add(control)
        for key in ('trace','pilots'):
            if key in record:
                evidence.add(record[key])
        for path in evidence:
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    files['llm-fundamentals/dev/fold_guide.py'] = Path(guide.__file__).read_bytes()
    files[f'{NAME}/index.html'] = guide.html(plots, source, root/NAME).encode()
    files[f'{NAME}/experiments.tsv'] = ('\n'.join(rows)+'\n').encode()
    files['OPEN.txt'] = INSTRUCTIONS.encode()
    files['SHA256SUMS'] = ''.join(f'{sha256(body).hexdigest()}  {name}\n'
                                  for name,body in sorted(files.items())).encode()
    return files


def release(root):
    files = collect(root)
    dest = root/NAME
    dest.mkdir(exist_ok=True)
    output = root/f'{NAME}.zip'
    with TemporaryDirectory(dir=root) as temp:
        staging = Path(temp)
        bundle = staging/output.name
        with ZipFile(bundle, 'w', compression=ZIP_DEFLATED, compresslevel=5) as z:
            for name, body in sorted(files.items()):
                z.writestr(name, body)
        with ZipFile(bundle) as z:
            for name, body in files.items():
                guide.require(z.read(name)==body, f'ZIP mismatch for {name}')
        for file in ('index.html','experiments.tsv'):
            (staging/file).write_bytes(files[f'{NAME}/{file}'])
            (staging/file).replace(dest/file)
        bundle.replace(output)
    print(len(guide.RUNS), 'studies,', len(files), 'files,', output.stat().st_size, 'bytes')
    print(dest/'index.html')
    print(output)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=guide.DATA)
    release(parser.parse_args().data.expanduser().absolute())
