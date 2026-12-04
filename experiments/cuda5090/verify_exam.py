"""Reject any target-side change to the AMD document/question exam."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[2];inputs=Path('C:/Strata-Lab/svd-inputs');expected=json.loads((Path(__file__).parent/'exam_hashes.json').read_text(encoding='utf-8-sig'));checked=[]
for key,sha in expected.items():
 d=inputs/key;m=json.loads((d/'input.json').read_text(encoding='utf-8-sig'));combined=(d/'document.tokens').read_text(encoding='utf-8-sig').strip()+','+(d/'question.tokens').read_text(encoding='utf-8-sig').strip();actual=hashlib.sha256(combined.encode()).hexdigest()
 assert actual==sha==m['prompt_sha256'],key
 assert len(combined.split(','))==m['input_tokens'],key
 checked.append(dict(path=key,sha256=actual,tokens=m['input_tokens']))
Path('C:/Strata-Lab/cuda-results').mkdir(exist_ok=True)
Path('C:/Strata-Lab/cuda-results/exam-verification.json').write_text(json.dumps(checked,indent=2));print('EXAM_HASHES_MATCH_AMD',len(checked))
