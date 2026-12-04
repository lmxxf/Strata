"""Temporary LAN-only transfer service; exposes only explicit experiment assets."""
import argparse,hashlib,json,os
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.parse import urlsplit,unquote
p=argparse.ArgumentParser();p.add_argument('--bind',default='192.168.31.44');p.add_argument('--port',type=int,default=8893);p.add_argument('--manifest',action='store_true');a=p.parse_args()
roots={'data':Path('C:/Strata-Lab/Strata-data'),'inputs':Path('C:/Strata-Lab/svd-inputs'),'python':Path('C:/Strata-Lab/Python'),'msvc':Path('D:/DLSSNR-Lab/build-tools/VC/Tools/MSVC'),'vcaux':Path('D:/DLSSNR-Lab/build-tools/VC/Auxiliary/Build'),'winsdk':Path('C:/Program Files (x86)/Windows Kits/10')}
manifest=[]
for prefix,root in roots.items():
 for f in root.rglob('*'):
  if not f.is_file() or '__pycache__' in f.parts:continue
  rel=f.relative_to(root)
  if prefix=='winsdk' and rel.parts[0] not in ('Include','Lib','bin'):continue
  manifest.append({'path':prefix+'/'+rel.as_posix(),'bytes':f.stat().st_size})
class Handler(SimpleHTTPRequestHandler):
 def do_GET(self):
  if self.path=='/manifest.json':
   b=json.dumps(manifest).encode();self.send_response(200);self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b);return
  super().do_GET()
 def translate_path(self,path):
  bits=unquote(urlsplit(path).path).strip('/').split('/');root=roots.get(bits[0])
  if root is None:return str(Path('C:/Strata-Lab/invalid_asset_path'))
  candidate=(root/Path(*bits[1:])).resolve()
  if root.resolve() not in candidate.parents:return str(Path('C:/Strata-Lab/invalid_asset_path'))
  return str(candidate)
 def list_directory(self,path):self.send_error(403);return None
print('Serving',len(manifest),'files',flush=True)
ThreadingHTTPServer((a.bind,a.port),Handler).serve_forever()
