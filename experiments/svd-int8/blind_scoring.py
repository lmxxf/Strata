import re
def facts(case,row):
 text=row['output']
 if case['group']=='qa':
  part,cause,color=case['keywords'];rules={'反装堵塞冷却':[['反装'],['堵','阻']],'受潮触点粘连':[['受潮'],['粘连']],'裂缝吸入空气':[['裂'],['气']],'接线交叉保护':[['接线'],['交叉']],'偏置漂移误报':[['偏置'],['漂移'],['误报']],'绝缘破损漏电':[['绝缘'],['漏电']],'轴承卡滞停转':[['轴承'],['卡']],'粉尘堆积限流':[['粉尘'],['限流','流量']]}
  hits=[part in text,all(any(w in text for w in alts)for alts in rules[cause]),color in text]
 elif case['group']=='svg':
  shape,color,duration=case['keywords'];hits=[shape in text or '椭圆'in text,color.lower()in text.lower(),bool(re.search(r'(?<![0-9])'+re.escape(duration)+r'(?![0-9])',text))]
 else:
  person,item,place,team=case['keywords'];hits=[person in text,item in text,place in text,bool(re.search(r'第?\s*'+re.escape(team)+r'\s*队',text)),('晨钟'in text and'前'in text)]
 return (sum(hits)/len(hits),all(hits))if row['stop_reason']=='eos'else(0.,False)

def semantic_terms(x):
 target=x['target']
 if x['group']=='svg':return ['ellipse','ellipses','椭圆','color','colors','颜色','opacity','透明度','fill','bgcolor','xml','svg']
 if x['group']=='qa':
  terms=['failure','故障']
  if'传感器'in target:terms+=['sensor','sensors','传感器']
  if'继电器'in target:terms+=['relay','relays','继电器']
  if'隔离栅'in target:terms+=['insulation','isolator','绝缘','隔离']
  return terms
 terms=['chef','cook','cooks','厨师','厨房']
 if'木匣子'in target:terms+=['box','boxes','wooden','木匣','匣子','eaves','屋檐']
 if'蜡封信'in target:terms+=['letter','letters','envelope','envelopes','sealed','信封','蜡封','书信','salt','warehouse','盐仓','西岸']
 return terms

def match(text,terms):return any((bool(re.search(r'(?<![A-Za-z0-9_])'+re.escape(t)+r'(?![A-Za-z0-9_])',text,re.I))if t.isascii()else t in text)for t in terms)
