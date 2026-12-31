/* Local graph inference: same algorithm/data as engine.py; no server needed. */
const {graph,aliases,schemas,metrics,configs,examples}=DATA;
const T=Object.fromEntries(Object.entries(graph.nodes).map(([n,d])=>[n,d.type]));
const adj={},edges=new Set();for(const t of graph.triples){(adj[t.head]??=[]).push([t.rel,t.tail]);(adj[t.tail]??=[]).push(['逆:'+t.rel,t.head]);edges.add(JSON.stringify([t.head,t.rel,t.tail]));edges.add(JSON.stringify([t.tail,'逆:'+t.rel,t.head]));}
const lex=(a,b)=>a<b?-1:a>b?1:0;Object.values(adj).forEach(a=>a.sort((u,v)=>lex(u[0],v[0])||lex(u[1],v[1])));
const td={};let tg={};for(const [a,r,b] of [...edges].map(JSON.parse)){(tg[T[a]]??=new Set()).add(T[b]);}
for(const t of new Set(Object.values(T))){let q=[[t,0]],seen=new Set([t]);while(q.length){let [u,d]=q.shift();td[t+'|'+u]=d;for(const v of tg[u]||[]){if(!seen.has(v)){seen.add(v);q.push([v,d+1])}}}}
const dist=(a,b)=>td[a+'|'+b]??99, W=metrics.retrieval_fit, HAND=[1,.25,1,.7,.6];
const words=s=>new Set((s.toLowerCase().match(/[a-z]+/g)||[])),stem=s=>{for(const e of ['ation','ment','ing','ness','ed','s'])if(s.endsWith(e)&&s.length>e.length+3)return s.slice(0,-e.length);return s};
const grams=s=>{s=[...words(s)].sort().join(' ');return new Set(Array.from({length:Math.max(0,s.length-2)},(_,i)=>s.slice(i,i+3)))};
const overlap=(a,b)=>[...a].filter(x=>b.has(x)).length,jac=(a,b)=>overlap(a,b)/Math.max(1,new Set([...a,...b]).size);
function sim(a,b){let wa=words(a),wb=words(b),sa=new Set([...wa].map(stem)),sb=new Set([...wb].map(stem));return [jac(wa,wb),overlap(wa,wb)/Math.max(1,wa.size),jac(sa,sb),jac(grams(a),grams(b))]}
function feat(q,as){let r=as.map(a=>sim(q,a));return [0,1,2,3].map(i=>Math.max(...r.map(a=>a[i])))}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
function rank(q,kind,mode){return Object.keys(aliases).filter(n=>T[n]===schemas[kind][0]).map(n=>{let fs=feat(q,aliases[n].slice(0,mode==='lexical'?1:2));let score=q.trim()===n?10:mode==='lexical'?fs[0]:mode==='glossary'?dot([.25,.25,.25,.25],fs):dot(W.weights,fs.map((v,i)=>(v-W.mu[i])/W.sigma[i]));return {entity:n,score:Math.round(score*1e5)/1e5}}).sort((a,b)=>b.score-a.score||lex(a.entity,b.entity))}
function search(start,kind,method,budget,ws,strict){let [src,target,schema]=schemas[kind],h=schema.length,queue=[],paths={},events=[],seq=0;
function push(ns,rs){let n=ns[ns.length-1],mis=rs.filter((r,i)=>r!==schema[i]).length;let f=rs.length+dot(ws,[dist(T[n],target),1/(1+(adj[n]||[]).length),mis,Math.max(0,dist(T[n],target)-(h-rs.length)),h-rs.length]);queue.push({ns,rs,f,i:seq++});}
push([start],[]);while(queue.length&&events.length<budget){if(method!=='bfs')queue.sort((a,b)=>a.f-b.f||a.i-b.i);let {ns,rs}=queue.shift(),n=ns[ns.length-1];events.push({node:n,depth:rs.length,path:ns,relations:rs});if(rs.length===h){if(T[n]===target&&!paths[n])paths[n]={nodes:ns,rels:rs};continue}for(let [r,b] of adj[n]||[]){if(ns.includes(b)||(strict&&r!==schema[rs.length]))continue;push([...ns,b],[...rs,r]);}}
return {paths,events,complete:queue.length===0}}
function valid(start,kind,claim,p){return !!p&&p.nodes[0]===start&&p.nodes.at(-1)===claim&&JSON.stringify(p.rels)===JSON.stringify(schemas[kind][2])&&p.nodes.length===p.rels.length+1&&p.rels.every((r,i)=>edges.has(JSON.stringify([p.nodes[i],r,p.nodes[i+1]])))}
function localRun(q,kind,config='full',budget=18,inject=false){let [mode,method,strict,ga,verify]=configs[config],ranking=rank(q,kind,mode),start=ranking[0].entity;if(!feat(q,aliases[start].slice(0,2)).some(Boolean)&&q.trim()!==start&&config==='full')return {entity:null,ranking:ranking.slice(0,5),paths:{},draft:[],answer:[],rejected:[],expanded:0,events:[],status:'未匹配知识实体，拒绝生成',unsupported:[],complete:true};
const {paths,events,complete}=search(start,kind,method,budget,ga?metrics.ga.weights:HAND,strict),draft=Object.keys(paths);if(inject){const pool=Object.keys(T).filter(n=>T[n]===schemas[kind][1]&&!paths[n]).sort(lex);if(pool.length)draft.push(pool[0])}
let unsupported=draft.filter(a=>!valid(start,kind,a,paths[a]));return {entity:start,ranking:ranking.slice(0,5),paths,draft,answer:verify?draft.filter(a=>!unsupported.includes(a)):draft,rejected:verify?unsupported:[],unsupported:verify?[]:unsupported,expanded:events.length,events,complete,status:verify?'证据核验完成':'未启用证据核验'}
}
async function localFetch(url){let data;if(url==='/api/metrics')data=metrics;else if(url==='/api/examples')data=examples;else {let p=new URLSearchParams(url.split('?')[1]);let b=Number(p.get('budget'));if(!p.get('q')||!schemas[p.get('kind')]||!configs[p.get('config')]||!Number.isInteger(b)||b<1||b>1000)data={error:'请求参数无效'};else data=localRun(p.get('q'),p.get('kind'),p.get('config'),b,p.get('inject')==='1')}return {json:async()=>data}}
