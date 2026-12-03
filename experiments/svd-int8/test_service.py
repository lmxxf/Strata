"""A short OpenAI-compatible service smoke test, explicitly not the 1M workload."""
import argparse,json,time,urllib.request
from datetime import datetime,timezone
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8080');p.add_argument('--output',required=True);a=p.parse_args()
request=dict(model='qwen3.8-flash-next-svd-1m',messages=[dict(role='user',content='Reply with exactly: SERVICE_OK')],max_tokens=32,temperature=0,chat_template_kwargs=dict(enable_thinking=False))
with urllib.request.urlopen(a.url+'/v1/models',timeout=15) as response:models=json.load(response)
start=time.perf_counter()
req=urllib.request.Request(a.url+'/v1/chat/completions',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'},method='POST')
with urllib.request.urlopen(req,timeout=180) as response:
 status=response.status;body=json.load(response)
content=body['choices'][0]['message']['content']
record=dict(test='oneclick_short_service_smoke',timestamp=datetime.now(timezone.utc).isoformat(),url=a.url,http_status=status,request=request,models=models,response=body,elapsed_seconds=time.perf_counter()-start,passed=status==200 and content.strip()=='SERVICE_OK')
Path(a.output).write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(passed=record['passed'],http_status=status,answer=content),ensure_ascii=False))
raise SystemExit(0 if record['passed'] else 1)
