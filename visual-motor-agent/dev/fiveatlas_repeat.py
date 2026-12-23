"""Task 00402. Check fresh training outputs against a published manifest."""
import hashlib
import json
from pathlib import Path
import sys


def verify(archive, fresh):
    checks = {}
    for row in (archive/"SHA256RESULT").read_text().splitlines():
        digest, filename = row.split("  ", 1)
        if filename.startswith("src/") or filename.endswith(".log"):
            continue
        checks[filename] = digest
    actual = {p.relative_to(fresh).as_posix() for p in fresh.rglob("*") if p.is_file()}
    missing, extra = set(checks)-actual, actual-set(checks)
    if not actual or missing or extra:
        raise ValueError(f"Missing {missing}, extra {extra}")
    mismatches = []
    for name, digest in checks.items():
        with (fresh/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                mismatches.append(name)
    if mismatches:
        raise ValueError(f"Different content in {mismatches}")
    return dict(matched=len(checks), weights=sum("/weights/" in k for k in checks),
                moments=sum("/moments/" in k for k in checks),
                forecasts=sum("/forecasts/" in k for k in checks),
                bytes=sum((fresh/k).stat().st_size for k in checks))


if __name__ == "__main__":
    print(json.dumps(verify(*map(Path, sys.argv[1:]))))
