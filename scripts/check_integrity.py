"""Verify versioned files against the repository SHA-256 manifest."""
import hashlib
from lunarlander.paths import ROOT, CHECKS_DIR


def main():
    manifest=CHECKS_DIR/'SHA256SUMS.txt'
    count=0
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        expected,relative=line.split('  ',1)
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT): raise ValueError(f'Invalid path: {relative}')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=expected: raise ValueError(f'File differs from recorded version: {relative}')
        count+=1
    print(f'Verified {count} files against SHA256SUMS.txt')


if __name__=='__main__': main()
