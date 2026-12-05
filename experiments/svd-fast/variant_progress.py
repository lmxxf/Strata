import json,re
from pathlib import Path
root=Path('C:/Strata-Lab/svd-fast-results');p=root/'variant-driver.log'
if p.exists():
 lines=p.read_text(encoding='utf-8-sig',errors='replace').splitlines()
 markers=[x for x in lines if x.startswith(('BUILD_ENGINE ','GATE ','MODEL_1M ','WAIT '))]
 print('\n'.join(markers[-5:]));build=[x for x in lines if re.match(r'^\[\d+/\d+\]',x)];print('\n'.join(build[-2:]))
for segment in [16384,8192]:
 folder=root/f'segment{segment}';result=folder/'svd-1m-yarn/result.json'
 if result.exists():
  d=json.loads(result.read_text(encoding='utf-8-sig'));print(segment,d.get('status'),d.get('correct'),d.get('prefill_seconds'),d.get('decode_tps'))
 log=folder/'campaign.stdout.txt'
 if log.exists():print(segment,'\n'+'\n'.join(log.read_text(encoding='utf-8-sig',errors='replace').splitlines()[-3:]))
for name in ['variant-driver.exit','variants-complete.json']:
 p=root/name
 if p.exists():print(name,p.read_text(encoding='utf-8-sig'))
