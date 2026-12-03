"""Generate exact-length blind QA inputs; no model output or expected-result fabrication."""
import argparse, hashlib, json, random, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'terminal/tools'))
from strata_tokenizer import Tokenizer
p=argparse.ArgumentParser();p.add_argument('--gguf',required=True);p.add_argument('--tokens',type=int,required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=20261203)
a=p.parse_args();t=Tokenizer.from_gguf(Path(a.gguf));rng=random.Random(a.seed)
expected=[(f'TARGET_{i:02d}',f'{rng.randrange(10**9):09d}') for i in range(8)]
question='请逐项输出以下目标的校验码，格式为目标=校验码，不要解释：'+','.join(k for k,v in expected)
q=t.encode('\n'+question+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',parse_special=True)
prefix=t.encode('<|im_start|>user\n以下是档案，请查阅并回答末尾问题。\n',parse_special=True)
length=a.tokens-len(q)
if length<4096:raise ValueError('long test needs at least 4096 document tokens')
doc=list(prefix);record=0
while len(doc)<length:
 lines=[f'普通记录{record+j:07d}：设备编号{rng.randrange(10**8):08d}，状态正常，巡检批次{rng.randrange(10**6):06d}。\n' for j in range(256)]
 doc.extend(t.encode(''.join(lines)));record+=256
doc=doc[:length];positions=[]
for i,(key,value) in enumerate(expected):
 pos=int(length*(.05+.9*i/7));needle=t.encode(f'\n重要档案：目标{key}的校验码是{value}。\n');doc[pos:pos+len(needle)]=needle;positions.append(pos)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
for name,ids in [('document',doc),('question',q),('prompt',doc+q)]:
 (out/(name+'.tokens')).write_text(','.join(map(str,ids)),encoding='utf-8')
manifest=dict(seed=a.seed,input_tokens=len(doc)+len(q),document_tokens=len(doc),question_tokens=len(q),sealed_full_segments=len(doc)//4096,partial_document_rows=len(doc)%4096,positions=positions,expected=expected,prompt_sha256=hashlib.sha256((out/'prompt.tokens').read_bytes()).hexdigest(),tokenizer_pre=t.pre)
(out/'input.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(manifest,ensure_ascii=False))
