"""Deploy source from the local authoritative checkout, never reverse-sync target edits."""
import subprocess,tarfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
files=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().split('\0')
files += subprocess.check_output(['git','ls-files','--others','--exclude-standard','-z'],cwd=root).decode().split('\0')
archive=Path('/tmp/strata-cuda5090-source.tar.gz')
with tarfile.open(archive,'w:gz') as t:
 for name in sorted(set(files)):
  if not name or not (root/name).is_file():continue
  if name.startswith(('docs/bench-results/','docs/paper/','app/','results/')):continue
  t.add(root/name,arcname=name,recursive=False)
print('SOURCE_ARCHIVE',archive.stat().st_size,flush=True)
subprocess.run(['scp',str(archive),'rtx5090:C:/Strata-Lab/source.tar.gz'],check=True)
subprocess.run(['ssh','rtx5090','cmd /c "if not exist C:\\Strata-Lab\\Strata mkdir C:\\Strata-Lab\\Strata"'],check=True)
subprocess.run(['ssh','rtx5090','tar -xf C:/Strata-Lab/source.tar.gz -C C:/Strata-Lab/Strata'],check=True)
