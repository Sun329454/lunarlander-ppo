"""Record exact local source alongside Git and dependency identifiers."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timezone

from .paths import ROOT


def record_provenance(output, *, root=ROOT, sources=None):
    root=Path(root).resolve()
    sources=list(sources) if sources is not None else sorted((root/'lunarlander').glob('*.py'))
    def git(*args):
        result=subprocess.run(['git','-C',str(root),*args],capture_output=True,text=True)
        return result.stdout.strip() if result.returncode==0 else None
    versions={}
    for name in ('torch','stable-baselines3','gymnasium','numpy','Box2D','pandas','matplotlib'):
        try:
            versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name]=None
    snapshot=Path(output)/'source'
    snapshot.mkdir(exist_ok=False)
    hashes={}
    for source in sources:
        source=Path(source).resolve()
        relative=source.relative_to(root)
        content=source.read_bytes()
        target=snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(content)
        hashes[relative.as_posix()]=hashlib.sha256(content).hexdigest()
    pathspec=['--','.']
    if Path(output).resolve().is_relative_to(root):
        pathspec.append(f':(exclude){Path(output).resolve().relative_to(root).as_posix()}')
    status=git('status','--porcelain','--untracked-files=normal',*pathspec)
    manifest=dict(git_commit=git('rev-parse','HEAD'),
        git_dirty=None if status is None else bool(status),git_status=status,
        recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),platform=platform.platform(),versions=versions,
        source_sha256=hashes)
    (Path(output)/'provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest
