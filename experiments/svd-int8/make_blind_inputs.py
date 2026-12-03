"""Historical ten dense questions, with exact document lengths and fixed distractors."""
import argparse,hashlib,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'terminal/tools'))
from strata_tokenizer import Tokenizer
p=argparse.ArgumentParser();p.add_argument('--gguf',required=True);p.add_argument('--document-tokens',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args()
t=Tokenizer.from_gguf(Path(a.gguf));cases=json.loads((Path(__file__).parent/'fixtures/blind_cases.json').read_text(encoding='utf-8'))
for ci,case in enumerate(cases):
 prefix=t.encode('<|im_start|>user\n请阅读以下资料。\n',parse_special=True);core=t.encode(case['document']);question=t.encode('\n问题：'+case['question']+'\n只输出答案，不要分析。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',parse_special=True)
 required=a.document_tokens-len(prefix)-len(core)
 if required<0:raise ValueError('document budget too small')
 rng=random.Random(20261202+ci);filler=[]
 while len(filler)<required:
  text=''.join(f'设备索引{rng.randrange(10**8):08d}，巡检正常，库房代号{rng.randrange(10**8):08d}。\n' for _ in range(128));filler.extend(t.encode(text))
 filler=filler[:required];position=int(len(filler)*(.1+.8*ci/9));doc=prefix+filler[:position]+core+filler[position:]
 out=Path(a.output)/case['id'];out.mkdir(parents=True,exist_ok=True)
 for name,ids in [('document',doc),('question',question),('prompt',doc+question)]: (out/(name+'.tokens')).write_text(','.join(map(str,ids)),encoding='utf-8')
 manifest=dict(case=case,input_tokens=len(doc)+len(question),document_tokens=len(doc),question_tokens=len(question),core_position=len(prefix)+position,prompt_sha256=hashlib.sha256((out/'prompt.tokens').read_bytes()).hexdigest())
 (out/'input.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(f'Wrote {len(cases)} cases; document tokens={a.document_tokens}')
