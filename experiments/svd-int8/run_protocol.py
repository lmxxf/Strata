"""Direct Strata token protocol, with a separate prefill-only blind document phase.
Run under guarded-job.ps1 on the target. Raw protocol/stderr are retained.
"""
import argparse,hashlib,json,os,queue,re,subprocess,sys,threading,time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'terminal/tools'))
from strata_tokenizer import Tokenizer
from blind_scoring import facts
from needle_score import score as score_needles
p=argparse.ArgumentParser()
for key in ('engine','model','ple','pack','profile','output'):p.add_argument('--'+key,required=True)
p.add_argument('--memory-telemetry',action='store_true');p.add_argument('--balance',action='store_true');p.add_argument('--input');p.add_argument('--context',type=int,required=True)
p.add_argument('--kv',choices=['fp16','int8','svd-int8'],default='svd-int8');p.add_argument('--budget',type=float,default=.1875)
p.add_argument('--rope',choices=['none','linear','yarn'],default='none');p.add_argument('--prefill',type=int,default=4096)
p.add_argument('--reserve-mib',type=int,default=1536);p.add_argument('--new-tokens',type=int,default=192)
p.add_argument('--probe',action='store_true');p.add_argument('--resident-budget-gib',type=float);p.add_argument('--timeout',type=float,default=21600)
p.add_argument('--kv-svd-ssd-mib',type=int)
p.add_argument('--no-capture',action='store_true');p.add_argument('--kv-svd-ssd');p.add_argument('--kv-svd-ssd-prefetch',choices=['0','1'],default='0')
p.add_argument('--idx-int8',action='store_true')
p.add_argument('--kv-svd-lens')
p.add_argument('--kv-svd-swap',action='store_true')
p.add_argument('--followup',action='store_true')
p.add_argument('--threshold-check',action='store_true')
a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
cmd=[a.engine,'--serve','--pack',a.pack,'--native',a.model,'--ple-gguf',a.ple,'--expert-profile',a.profile,'--expert-cache','auto','--prefill',str(a.prefill),'--spec','2','--lookup-max-t','0','--suffix-draft','0','--short-read','0','--max-context',str(a.context),'--pool-workers','15','--kv',a.kv,'--vram-reserve-mib',str(a.reserve_mib),'--prompt-cache','1','--prompt-cache-every','0','--prompt-cache-root','0','--turn-token','-1','--conversation-cache-mib','0','--conversation-cache-slots','0','--adapt-every','0']
if a.resident_budget_gib is not None:cmd+=['--resident-budget-gib',str(a.resident_budget_gib)]
if a.kv=='svd-int8':
 cmd+=['--kv-svd-budget',str(a.budget)]
 if a.balance:cmd+=['--kv-svd-balance']
cmd+=['--rope-scaling',a.rope]
if a.rope!='none':cmd+=['--rope-scale','4','--yarn-orig-ctx','262144']
if a.kv_svd_lens:cmd+=['--kv-svd-lens',a.kv_svd_lens]
if a.kv_svd_swap:cmd+=['--kv-svd-swap']
if a.idx_int8:cmd+=['--idx-int8']
if a.no_capture:cmd+=['--no-capture']
if a.kv_svd_ssd:cmd+=['--kv-svd-ssd',a.kv_svd_ssd,'--kv-svd-ssd-prefetch',a.kv_svd_ssd_prefetch]
if a.kv_svd_ssd_mib:cmd+=['--kv-svd-ssd-mib',str(a.kv_svd_ssd_mib)]
runtime_env=os.environ.copy()
runtime_env['STRATA_ROUTE_TAIL_SKIP']='0'
runtime_env['STRATA_KVA']='0'
runtime_env['STRATA_ROUTE_PRIOR']='0'
runtime_env['PATH']=str(Path(a.engine).resolve().parent/'rocm/bin')+os.pathsep+runtime_env.get('PATH','')
(out/'command.json').write_text(json.dumps(dict(argv=cmd,environment={k:v for k,v in runtime_env.items() if k.startswith('STRATA_')}),indent=2)+'\n')
lines=queue.Queue();started=time.perf_counter();result=dict(started_at=datetime.now(timezone.utc).isoformat(),status='starting',kv=a.kv,budget=a.budget,balance=a.balance,rope=a.rope,context_capacity=a.context,engine_sha256=hashlib.sha256(Path(a.engine).read_bytes()).hexdigest())
with (out/'stderr.txt').open('w',encoding='utf-8') as stderr,(out/'protocol.txt').open('w',encoding='utf-8') as protocol:
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,encoding='utf-8',errors='replace',bufsize=1,env=runtime_env)
 result['engine_pid']=proc.pid
 def reader():
  for line in proc.stdout:lines.put(line.rstrip('\r\n'))
  lines.put(None)
 threading.Thread(target=reader,daemon=True).start()
 def until(prefix):
  received=[];deadline=time.monotonic()+a.timeout
  while True:
   line=lines.get(timeout=max(.1,deadline-time.monotonic()))
   if line is None:
    proc.wait(timeout=30)
    raise RuntimeError(f'engine exited: {proc.returncode}')
   protocol.write(line+'\n');protocol.flush();received.append(line)
   if line.startswith('ERR '):raise RuntimeError(line)
   if line.startswith('PP '):print(line,flush=True)
   if line.startswith(prefix):return received
 def send(text):proc.stdin.write(text+'\n');proc.stdin.flush()
 def memory(stage):
  if a.memory_telemetry:
   send('MEMORY');line=until('MEMORY ')[-1]
   result.setdefault('runtime_device_memory',{})[stage]={k:int(v) for k,v in (field.split('=',1) for field in line.split()[1:])}
 try:
  until('READY ');result['startup_seconds']=time.perf_counter()-started
  memory('ready')
  if a.probe:result['status']='ready'
  else:
   input_dir=Path(a.input);manifest=json.loads((input_dir/'input.json').read_text(encoding='utf-8'));doc=(input_dir/'document.tokens').read_text(encoding='utf-8').strip();question=(input_dir/'question.tokens').read_text(encoding='utf-8').strip()
   combined=doc+','+question
   if len(doc.split(','))!=manifest['document_tokens'] or len(combined.split(','))!=manifest['input_tokens']:raise ValueError('input length mismatch')
   if hashlib.sha256(combined.encode()).hexdigest()!=manifest['prompt_sha256']:raise ValueError('input hash mismatch')
   begin=time.perf_counter()
   # The sentinel is not consumed by prefill=1; all document tokens are consumed.
   send('GEN 0 prefill=1 '+doc+',0');document_lines=until('DONE ')
   if a.kv=='svd-int8':
    seal_start=time.perf_counter()
    send('SEAL');seal_line=until('SEALED ')[-1]
    if int(seal_line.split()[1])!=manifest['document_tokens']:raise RuntimeError('document seal length mismatch')
    result['seal_seconds']=time.perf_counter()-seal_start
    result['document_seal']=seal_line
   result['document_wall_seconds']=time.perf_counter()-begin
   memory('document_sealed' if a.kv=='svd-int8' else 'document_prefilled')
   begin=time.perf_counter();send(f'GEN {a.new_tokens} temperature=0 logprobs=20 '+doc+','+question);answer_lines=until('DONE ')
   result['question_generation_wall_seconds']=time.perf_counter()-begin
   memory('answer_complete')
   done=answer_lines[-1].split();cached=int(done[8])
   if cached!=manifest['document_tokens']:raise RuntimeError(f'blind prefix was not reused: {cached} != {manifest["document_tokens"]}')
   ids=[int(x.split()[1]) for x in answer_lines if x.startswith('T ')]
   tok=Tokenizer.from_gguf(Path(a.model));result['raw_decoded_output']=tok.decode(ids)
   text_ids=list(ids)
   eos={tok.ids[x] for x in ('<|im_end|>','<|endoftext|>') if x in tok.ids}
   while text_ids and text_ids[-1] in eos:text_ids.pop()
   answer=tok.decode(text_ids)
   normalized=answer.replace('*','').replace('`','')
   if 'expected' in manifest:
    matches,observed=score_needles(manifest['expected'],answer)
    result['observed_pairs']=observed
   else:
    case=manifest['case'];matches=[k in answer for k in case.get('keywords',[])]
    result['exact_match']=answer.strip()==case.get('target','').strip()
    result['case_id']=case['id']
    fraction,all_correct=facts(case,dict(output=answer,stop_reason='eos' if done[5]=='stop' else done[5]))
    result['historical_fact_fraction']=fraction;result['historical_all_facts_correct']=all_correct
   result.update(status='completed',input=manifest,answer=answer,output_ids=ids,matches=matches,correct=sum(matches),cached_document_tokens=cached,first_answer_token=ids[0] if ids else None,first_answer_logprobs=next((x for x in answer_lines if x.startswith('LP ')),None),document_done=document_lines[-1],answer_done=answer_lines[-1],decode_ms=float(done[4]),decode_tps=1000*int(done[1])/float(done[4]) if float(done[4])>0 else None)
   result['prefill_seconds']=float(document_lines[-1].split()[3])/1000+float(done[3])/1000+result.get('seal_seconds',0)
   result['prefill_tps']=manifest['input_tokens']/result['prefill_seconds'] if result['prefill_seconds']>0 else None
   if a.followup:
    # Extend the live token stream, preserving the first answer, then repeat
    # the question. Keep this separate from all first-turn timings.
    more=combined+','+','.join(map(str,ids))+','+question
    send('GEN 120 temperature=0 '+more)
    reply=until('DONE ')
    result['followup_done']=reply[-1]
    result['followup_ids']=[int(line.split()[1]) for line in reply if line.startswith('T ')]
    if int(reply[-1].split()[8])<manifest['input_tokens']:raise RuntimeError('lost live prefix')
    if a.threshold_check:
     prefix=more.split(',')+list(map(str,result['followup_ids'][:-1]))
     result['threshold']=[]
     for delta in (4095,4096):
      old=len(prefix)
      prefix+=doc.split(',')[:delta]
      send('GEN 0 prefill=1 '+','.join(prefix)+',0')
      receipt=until('DONE ')[-1]
      if int(receipt.split()[8])!=old:raise RuntimeError(f'threshold prefix {old}: {receipt}')
      result['threshold'].append(receipt)
     send('GEN 120 temperature=0 '+','.join(prefix)+','+question)
     reply=until('DONE ')
     result['after_restore']=reply[-1]
     result['restore_ids']=[int(line.split()[1]) for line in reply if line.startswith('T ')]
  send('QUIT');proc.wait(timeout=120);result['returncode']=proc.returncode
 except Exception as e:
  result.update(status='failed',error=str(e),returncode=proc.poll());raise
 finally:
  if proc.poll() is None:proc.terminate();proc.wait(timeout=30)
  result['finished_at']=datetime.now(timezone.utc).isoformat()
  (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:result.get(k) for k in ('status','case_id','correct','exact_match','prefill_tps','decode_tps','error')},ensure_ascii=False),flush=True)
