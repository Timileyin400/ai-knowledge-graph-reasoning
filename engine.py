"""Closed-world evidence-grounded knowledge QA. Python standard library only.
Educational benchmark, not clinical decision support or an online LLM.
"""
import csv, json, math, random, re, heapq, itertools, statistics
from pathlib import Path
from collections import defaultdict, deque
ROOT=Path(__file__).resolve().parent
GRAPH=json.loads((ROOT/'data/graph.json').read_text(encoding='utf-8'))
QA=json.loads((ROOT/'data/qa.json').read_text(encoding='utf-8'))
ALIAS={r[0]:r[1:] for r in csv.reader((ROOT/'data/aliases.tsv').open(encoding='utf-8'),delimiter='\t') if r and not r[0].startswith('#')}
SCHEMAS={
'A':('证型','方剂',('治法','代表方'),'Which formula is linked to {}?'),
'B':('症状','治法',('见于','治法'),'Which therapy is linked to the symptom {}?'),
'C':('症状','方剂',('见于','治法','代表方'),'Which formula is linked to the symptom {}?'),
'D':('药材','证型',('逆:组成','逆:代表方','逆:治法'),'Which syndromes are linked to formulas containing {}?'),
'E':('功效','证型',('逆:功效','逆:组成','逆:代表方','逆:治法'),'Which syndromes are linked through herbs with the effect {}?')}
ADJ=defaultdict(list); EDGES=set()
for t in GRAPH['triples']:
    a,r,b=t['head'],t['rel'],t['tail']
    ADJ[a].append((r,b)); ADJ[b].append(('逆:'+r,a))
    EDGES.add((a,r,b)); EDGES.add((b,'逆:'+r,a))
for n in ADJ: ADJ[n].sort()
TYPE={n:d['type'] for n,d in GRAPH['nodes'].items()}
def words(s): return set(re.findall(r'[a-z]+',s.lower()))
def stem(s):
    for end in ('ation','ment','ing','ness','ed','s'):
        if s.endswith(end) and len(s)>len(end)+3:return s[:-len(end)]
    return s
def grams(s):
    s=' '.join(sorted(words(s))); return {s[i:i+3] for i in range(len(s)-2)}
def jac(a,b):return len(a&b)/max(1,len(a|b))
def sim(a,b):
    wa,wb=words(a),words(b); sa,sb={stem(x) for x in wa},{stem(x) for x in wb}
    return [jac(wa,wb),len(wa&wb)/max(1,len(wa)),jac(sa,sb),jac(grams(a),grams(b))]
def feat(q,aliases):
    rows=[sim(q,a) for a in aliases]
    return [max(r[i] for r in rows) for i in range(4)]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def candidates(kind):
    return sorted(n for n in ALIAS if TYPE[n]==SCHEMAS[kind][0])
def group_split():
    """Split by entity, not by paraphrase; all aliases are allowed in the closed-world index."""
    rng=random.Random(42); split={}
    for typ in sorted(set(TYPE[n] for n in ALIAS)):
        ns=sorted(n for n in ALIAS if TYPE[n]==typ);rng.shuffle(ns)
        a=max(2,int(len(ns)*.35));b=max(a+1,int(len(ns)*.55))
        for i,n in enumerate(ns):split[n]='train' if i<a else ('val' if i<b else 'test')
    return split
SPLIT=group_split()
def train_retrieval():
    # positive and hard negative pairs: only train entity support aliases, no test paraphrases.
    examples=[]; rows=[]
    for n in sorted(ALIAS):
        if SPLIT[n]!='train':continue
        ref,support,_=ALIAS[n]; toks=support.split()
        qs=[support,' '.join(toks[::2]),' '.join(toks[1:]) or support]
        for q in qs:
            p=feat(q,[ref,support]);rows.append(p)
            negs=[m for m in ALIAS if TYPE[m]==TYPE[n] and m!=n]
            fs=[feat(q,ALIAS[m][:2]) for m in negs]
            for neg in sorted(fs,key=sum,reverse=True)[:4]:
                examples.append(([a-b for a,b in zip(p,neg)],1)); rows.append(neg)
    # shrink feature scale toward pooled variance, as in experiment 4's statistical shrinkage.
    mu=[statistics.mean(r[i] for r in rows) for i in range(4)]
    var=[statistics.pvariance(r[i] for r in rows) for i in range(4)]
    pooled=statistics.mean(var);lam=8;n=len(rows)
    sigma=[max(.05,math.sqrt((n*v+lam*pooled)/(n+lam))) for v in var]
    w=[.25]*4
    for _ in range(100):
        g=[0.0]*4
        for d,_ in examples:
            z=[v/s for v,s in zip(d,sigma)]
            p=1/(1+math.exp(max(-35,min(35,dot(w,z)))))
            for i in range(4):g[i]-=p*z[i]
        for i in range(4):w[i]=max(0,w[i]-.15*(g[i]/len(examples)+.10*w[i]))
    return {'weights':w,'mu':mu,'sigma':sigma,'train_pairs':len(examples)}
RETR=train_retrieval()
def retrieve(q,kind,mode='calibrated'):
    cs=candidates(kind);out=[]
    for n in cs:
        if q.strip()==n:score=10.
        else:
            fs=feat(q,ALIAS[n][:1] if mode=='lexical' else ALIAS[n][:2])
            if mode=='lexical':score=fs[0]
            elif mode=='glossary':score=dot([.25]*4,fs)
            else:
                score=dot(RETR['weights'],[(v-m)/s for v,m,s in zip(fs,RETR['mu'],RETR['sigma'])])
        out.append({'entity':n,'score':round(score,5)})
    return sorted(out,key=lambda d:(-d['score'],d['entity']))
# type distances are computed from graph only, no gold.
TD=defaultdict(lambda:99)
tg=defaultdict(set)
for a,r,b in EDGES:tg[TYPE[a]].add(TYPE[b])
for t in sorted(set(TYPE.values())):
    q=deque([(t,0)]);seen={t}
    while q:
        u,d=q.popleft();TD[t,u]=d
        for v in tg[u]-seen:seen.add(v);q.append((v,d+1))
def path_features(nodes,rels,kind):
    target=SCHEMAS[kind][1]; schema=SCHEMAS[kind][2]; h=len(schema);n=nodes[-1]
    mis=sum(a!=b for a,b in zip(rels,schema))
    return [TD[TYPE[n],target],1/(1+len(ADJ[n])),mis,max(0,TD[TYPE[n],target]-(h-len(rels))),h-len(rels)]
HAND=[1,.25,1,.7,.6]
def search(start,kind,method='astar',budget=18,weights=None,strict=False):
    src,target,schema,_=SCHEMAS[kind];h=len(schema);ws=weights or HAND
    counter=itertools.count();heap=[];q=deque();paths={};events=[];expanded=0
    def push(nodes,rels):
        if method=='bfs':q.append((nodes,rels))
        else:heapq.heappush(heap,(len(rels)+dot(ws,path_features(nodes,rels,kind)),next(counter),nodes,rels))
    push((start,),())
    while (q if method=='bfs' else heap) and expanded<budget:
        if method=='bfs':nodes,rels=q.popleft()
        else:_,__,nodes,rels=heapq.heappop(heap)
        expanded+=1;n=nodes[-1]
        events.append({'node':n,'depth':len(rels),'path':list(nodes),'relations':list(rels)})
        if len(rels)==h:
            if TYPE[n]==target and n not in paths:paths[n]={'nodes':list(nodes),'rels':list(rels)}
            continue
        for rel,b in ADJ[n]:
            if b in nodes:continue
            if strict and rel!=schema[len(rels)]:continue
            push(nodes+(b,),rels+(rel,))
    return {'paths':paths,'expanded':expanded,'events':events,'budget':budget,'complete':not (q if method=='bfs' else heap)}
def f1(pred,gold):
    p,g=set(pred),set(gold);return 2*len(p&g)/(len(p)+len(g)) if p or g else 1.
def valid_path(start,kind,claim,path):
    if not path:return False
    ns,rs=path['nodes'],path['rels']
    return (ns[0]==start and ns[-1]==claim and tuple(rs)==SCHEMAS[kind][2]
      and len(ns)==len(rs)+1 and all((a,r,b) in EDGES for a,r,b in zip(ns,rs,ns[1:])))
def ga_train(budget=18):
    """New GA fit on train entity IDs only; original 3rd assignment's GA approach, no old weights reuse."""
    rng=random.Random(42);train=[q for q in QA if SPLIT[q['start']]=='train']
    pop=[HAND]+[[rng.uniform(0,3) for _ in HAND] for _ in range(15)];history=[]
    def fitness(w):
        rs=[search(q['start'],q['kind'],'astar',budget,w,False) for q in train]
        return statistics.mean(f1(r['paths'],q['answer'])-.002*r['expanded'] for r,q in zip(rs,train))
    best=HAND
    for _ in range(10):
        ranked=sorted([(fitness(w),w) for w in pop],key=lambda x:x[0],reverse=True)
        history.append(round(ranked[0][0],6));best=ranked[0][1]
        elite=[w for _,w in ranked[:4]];pop=elite[:]
        while len(pop)<16:
            a,b=rng.sample(elite,2)
            pop.append([max(0,min(4,(x if rng.random()<.5 else y)+rng.gauss(0,.25))) for x,y in zip(a,b)])
    return {'weights':best,'fitness_history':history,'train_questions':len(train),'budget':budget}
def load_weights():
    f=ROOT/'results/ga.json'
    return json.loads(f.read_text(encoding='utf-8'))['weights'] if f.exists() else HAND
CONFIGS={
 'lexical_bfs':('lexical','bfs',False,False,False),
 'glossary_bfs':('glossary','bfs',False,False,False),
 'calibrated_astar':('calibrated','astar',False,False,False),
 'rule_chain':('calibrated','bfs',True,False,True),
 'without_calibration':('glossary','astar',True,True,True),
 'without_rules':('calibrated','astar',False,True,True),
 'without_verify':('calibrated','astar',True,True,False),
 'full':('calibrated','astar',True,True,True),
}
def run(query,kind,config='full',budget=18,inject=False,seed=42):
    mode,method,strict,ga,verify=CONFIGS[config]
    ranked=retrieve(query,kind,mode)
    start=ranked[0]['entity']
    # reject unmatched input for live use. Chinese exact entity and nonzero glossary overlap pass.
    if not any(feat(query,ALIAS[start][:2])) and query.strip()!=start and config=='full':
        return {'entity':None,'ranking':ranked[:5],'paths':{},'draft':[],'answer':[],'rejected':[],'expanded':0,'events':[],'status':'未匹配知识实体，拒绝生成','unsupported':[],'complete':True}
    s=search(start,kind,method,budget,load_weights() if ga else HAND,strict)
    paths=s['paths'];draft=list(paths)
    if inject:
        # same seeded injected claim for every configuration, not an actual LLM output.
        pool=sorted(n for n in TYPE if TYPE[n]==SCHEMAS[kind][1])
        bad=[n for n in pool if n not in paths]
        if bad:draft.append(random.Random(seed).choice(bad))
    unsupported=[p for p in draft if not valid_path(start,kind,p,paths.get(p))]
    answer=[p for p in draft if p not in unsupported] if verify else draft[:]
    return {'entity':start,'ranking':ranked[:5],'paths':paths,'draft':draft,'answer':answer,'rejected':unsupported if verify else [],'unsupported':[p for p in answer if p in unsupported], 'expanded':s['expanded'],'events':s['events'],'complete':s['complete'],'status':'证据核验完成' if verify else '未启用证据核验'}
def evaluate():
    (ROOT/'results').mkdir(exist_ok=True)
    ga=ga_train();(ROOT/'results/ga.json').write_text(json.dumps(ga,ensure_ascii=False,indent=2),encoding='utf-8')
    test=[q for q in QA if SPLIT[q['start']]=='test']
    rows=[]
    for method in CONFIGS:
        for q in test:
            query=ALIAS[q['start']][2]; injected=int(q['id'][1:])%3==0
            r=run(query,q['kind'],method,18,injected,42+int(q['id'][1:]))
            p,g=set(r['answer']),set(q['answer'])
            rows.append({'id':q['id'],'method':method,'kind':q['kind'],'query':query,'gold':q['answer'],'entity_gold':q['start'],'entity':r['entity'],'pred':sorted(p),'exact':int(p==g),'f1':f1(p,g),'r1':int(r['entity']==q['start']),'r3':int(q['start'] in [x['entity'] for x in r['ranking'][:3]]),'wrong':len(p-g),'claims':len(p),'unsupported':len(r['unsupported']),'coverage':int(bool(p)),'expanded':r['expanded'],'injected':injected})
    summary={}
    for m in CONFIGS:
        rs=[r for r in rows if r['method']==m];n=len(rs);claims=sum(r['claims'] for r in rs)
        summary[m]={k:round(statistics.mean(r[k] for r in rs),4) for k in ('exact','f1','r1','r3','coverage','expanded')}
        summary[m].update(n=n,claims=claims,wrong_rate=round(sum(r['wrong'] for r in rs)/max(1,claims),4),unsupported_rate=round(sum(r['unsupported'] for r in rs)/max(1,claims),4))
    split_counts={s:sum(SPLIT[q['start']]==s for q in QA) for s in ('train','val','test')}
    # Search-only: use gold start (not gold answers or answer counts) to isolate retrieval error.
    se={}
    for budget in [6,12,18,36,1000]:
        for label,method,strict,w in [('BFS','bfs',False,HAND),('A*手工','astar',False,HAND),('GA-A*','astar',False,ga['weights']),('规则链','bfs',True,HAND),('规则GA-A*','astar',True,ga['weights'])]:
            rs=[search(q['start'],q['kind'],method,budget,w,strict) for q in test]
            se.setdefault(str(budget),{})[label]={'exact':round(statistics.mean(set(r['paths'])==set(q['answer']) for r,q in zip(rs,test)),4),'f1':round(statistics.mean(f1(r['paths'],q['answer']) for r,q in zip(rs,test)),4),'expanded':round(statistics.mean(r['expanded'] for r in rs),2)}
    payload={'seed':42,'nodes':len(TYPE),'triples':len(GRAPH['triples']),'qa_total':len(QA),'entities':len(ALIAS),'split':split_counts,'split_entities':{s:list(sorted(n for n in SPLIT if SPLIT[n]==s)) for s in split_counts},'retrieval_fit':RETR,'ga':ga,'budget':18,'injected_count':sum(int(q['id'][1:])%3==0 for q in test),'summary':summary,'search_only':se}
    (ROOT/'results/metrics.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'results/per_question.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    with (ROOT/'results/summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['method']+list(next(iter(summary.values()))));writer.writeheader();writer.writerows({'method':k,**v} for k,v in summary.items())
    print(json.dumps(payload['summary'],ensure_ascii=False,indent=2));print('split',split_counts)
    return payload
if __name__=='__main__':evaluate()
