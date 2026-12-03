"""Score exact key/value associations; contradictory duplicate answers never pass."""
import re

def score(expected, answer):
    text=answer.replace('*','').replace('`','')
    hits=[];observed={}
    for key,value in expected:
        pattern=r'(?<![A-Za-z0-9_])'+re.escape(key)+r'\s*[=:：]\s*([0-9]+)(?![0-9A-Za-z_])'
        values=re.findall(pattern,text)
        observed[key]=values
        hits.append(bool(values) and set(values)=={value})
    return hits,observed
