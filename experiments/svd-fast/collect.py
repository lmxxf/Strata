"""Collect evidence, excluding executables; binaries remain at indexed target paths."""
import argparse,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--tags',nargs='*');a=p.parse_args();lab=Path('C:/Strata-Lab');root=lab/'svd-fast-results'
label='-'.join(a.tags) if a.tags else 'all';dest=lab/f'svd-fast-{label}.tar.gz'
paths=sorted({x for tag in a.tags for x in root.glob(tag+'*')}) if a.tags else [root]
def keep(info):
 if info.name.endswith(('.exe','.pyc')) or '__pycache__' in info.name:return None
 return info
with tarfile.open(dest,'w:gz') as t:
 for path in paths:t.add(path,arcname=str(path.relative_to(lab)),filter=keep)
print(dest, dest.stat().st_size)
