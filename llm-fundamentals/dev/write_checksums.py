"""Create or verify the SHA256SUMS manifest used across experiment archives."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path


def manifest(folder):
    rows = []
    for item in sorted(folder.rglob('*')):
        if item.is_file() and item.name != 'SHA256SUMS':
            with item.open('rb') as file:
                digest = file_digest(file,'sha256').hexdigest()
            rows.append(f'{digest}  {item.relative_to(folder)}\n')
    if not rows:
        raise ValueError('No outputs to checksum')
    return ''.join(rows)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    payload = manifest(args.folder)
    target = args.folder/'SHA256SUMS'
    if args.check:
        if target.read_text() != payload:
            raise ValueError('Archive contents differ')
    else:
        target.write_text(payload)
    print('Checked' if args.check else 'Recorded',len(payload.splitlines()),'files')
