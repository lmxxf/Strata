"""Static byte accounting; measured allocation logs must be reported separately."""
import argparse, json
p=argparse.ArgumentParser();p.add_argument('--tokens',type=int,default=1048576);a=p.parse_args()
s=4096;d=512;n=(a.tokens+s-1)//s
rows=[]
for name,fraction in [('svd-int8-12.5',.125),('svd-int8-16',.16),('svd-int8-18.75',.1875)]:
 r=int((fraction*2*s*d-2*s)//(s+d+2))
 rows.append(dict(mode=name,rank=r,main_capacity_bytes=n*12*2*((s+d)*r+2*(s+r)),exact_tails_bytes=12*s*d*4,shared_attention_scratch_bytes=8*24*(n+1)*258*4))
rows.extend([dict(mode='int8',main_capacity_bytes=a.tokens*12*1056),dict(mode='fp16',main_capacity_bytes=a.tokens*12*2048)])
print(json.dumps(dict(type='static_plan_not_measurement',tokens=a.tokens,indexer_bytes=(a.tokens//4+2)*128*4*12,rope_table_bytes=a.tokens*32*4*2,gdn_state_bytes=36*(128*48*128+10240*3)*4,page_table_bytes=12*((a.tokens+3)//4)*4,modes=rows),indent=2))
