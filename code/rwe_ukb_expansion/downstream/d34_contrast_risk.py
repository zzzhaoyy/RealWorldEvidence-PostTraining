#!/usr/bin/env python3
"""Why effect-modification ('contrast') questions do not transfer (2026-12-03). sub_test: 'in which of the two groups of people is this effect stronger?'
(men / women, 60+ / under 60, smokers / not, obesity / not, diabetes / not). Hypothesis: the model's internal judgement is 'the effect is stronger in the group at
HIGHER baseline risk' (60+, diabetes, obesity, men, current smokers), while in the held-out regions the stronger effect sits in the higher-risk group only rarely
(relative effects are smaller where baseline risk is higher). Directional gold only, forced choice (position-free margin when both orders were scored).
Reference: the entity-blind rule 'pick the LOWER-risk group' = 100 - (gold share in the higher-risk group).
Usage: python d34_contrast_risk.py > out/contrast_risk.txt"""
import json, collections, re, os, numpy as np
H='/path/to/workspace/rwe_ukb_expansion_20261130/downstream/'
S=[x for x in json.load(open(H+'suite.json')) if x['set']=='sub_test' and x['gold']!=2]
RISK=('people aged 60 or older at baseline','people with diabetes at baseline','people with obesity (BMI of 30 or more)','men','current smokers')
def riskpos(x):
    o=re.findall(r'\n([AB])\. (.*)',x['messages'][1]['content']); return 0 if o[0][1] in RISK else 1
RATIO={'C2D','B2C','G2C','G2D'}
runs=['base','sft_s0','sft_s1','ukb_only','mimic_only','sft_INV','F3_chat_all']
def fc(r):
    d=json.load(open(H+f'out/{r}.json')); s1=d.get('s1',{}); return {i:(s[0]-s[1])+((s1[i][0]-s1[i][1]) if i in s1 else 0) for i,s in zip(d['ids'],d['s0'])}
grp=lambda x: (x['meta']['mod'], 'ratio' if x['meta']['family'] in RATIO else 'additive')
print('gold: share where the STRONGER effect is in the higher-risk group (60+, diabetes, obesity, men, smokers)')
for key in ['all','mod','scale']:
    c=collections.defaultdict(list)
    for x in S:
        k='all' if key=='all' else (x['meta']['mod'] if key=='mod' else grp(x)[1]); c[k].append(x['gold']==riskpos(x))
    print('  ',{k:(len(v),round(100*np.mean(v),1)) for k,v in sorted(c.items())})
print('\nmodel forced choice: share picking the higher-risk group | accuracy (directional)')
for r in runs:
    if not os.path.exists(H+f'out/{r}.json'): continue
    m=fc(r); pick=lambda x: 0 if m[x['id']]>0 else 1
    a=np.array([pick(x)==riskpos(x) for x in S]); acc=np.array([pick(x)==x['gold'] for x in S])
    bym={}
    for mod in ['age','diabetes','obesity','sex','smoking']:
        ii=[i for i,x in enumerate(S) if x['meta']['mod']==mod]; bym[mod]=(round(100*a[ii].mean()),round(100*acc[ii].mean()))
    print(f'  {r:12s} risk-group {100*a.mean():5.1f}  acc {100*acc.mean():5.1f}  by modifier (risk%,acc%): {bym}')
