"""Execute a local PowerShell script through SSH without shell interpolation."""
import argparse,base64,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('script');p.add_argument('--output');a=p.parse_args()
s=Path(a.script).read_text();s="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8;\n"+s
cmd='powershell -NoProfile -ExecutionPolicy Bypass -EncodedCommand '+base64.b64encode(s.encode('utf-16le')).decode()
r=subprocess.run(['ssh','-o','ConnectTimeout=10',a.host,cmd],capture_output=True)
text=r.stdout.decode('utf-8',errors='replace')+r.stderr.decode('utf-8',errors='replace')
if a.output:Path(a.output).write_text(text)
print(text);raise SystemExit(r.returncode)
