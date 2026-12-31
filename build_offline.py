import json
from engine import *
data={'graph':GRAPH,'aliases':{n:a[:2] for n,a in ALIAS.items()},'schemas':SCHEMAS,'metrics':json.loads((ROOT/'results/metrics.json').read_text()),'configs':CONFIGS,'examples':[{'id':q['id'],'kind':q['kind'],'phrase':ALIAS[q['start']][2],'question':SCHEMAS[q['kind']][3].format(ALIAS[q['start']][2]),'split':SPLIT[q['start']]} for q in QA]}
html=(ROOT/'web/index.html').read_text(encoding='utf-8')
script='const DATA='+json.dumps(data,ensure_ascii=False).replace('</','<\\/')+';\n'+(ROOT/'web/offline.js').read_text(encoding='utf-8')
out=html.replace('<script>','<script>'+script+'\n',1).replace('fetch(', 'localFetch(')
# avoid same identifier for data vs frontend model: the dataset examples is scoped in separate object
out=out.replace('configs,examples}=DATA','configs,examples:exampleData}=DATA').replace("data=examples;else","data=exampleData;else")
(ROOT/'web/离线运行演示.html').write_text(out,encoding='utf-8')
(ROOT/'results/browser_test.js').write_text(script.replace('configs,examples}=DATA','configs,examples:exampleData}=DATA').replace("data=examples;else","data=exampleData;else")+'\nconsole.log(JSON.stringify(localRun("cold stomach pain","C","full",18,true)));',encoding='utf-8')
print('Generated',ROOT/'web/离线运行演示.html')
