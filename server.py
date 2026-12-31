"""Local web demo. Usage: python3 server.py [--port 8765]."""
import argparse,json
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
from engine import ROOT,QA,ALIAS,SCHEMAS,CONFIGS,run,SPLIT
class Handler(BaseHTTPRequestHandler):
    def reply(self,body,content_type='application/json; charset=utf-8',status=200):
        if isinstance(body,(dict,list)):body=json.dumps(body,ensure_ascii=False).encode()
        elif isinstance(body,str):body=body.encode()
        self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def do_GET(self):
        u=urlparse(self.path)
        if u.path=='/':return self.reply((ROOT/'web/index.html').read_bytes(),'text/html; charset=utf-8')
        if u.path=='/api/examples':
            return self.reply([{'id':q['id'],'kind':q['kind'],'phrase':ALIAS[q['start']][2],'question':SCHEMAS[q['kind']][3].format(ALIAS[q['start']][2]),'split':SPLIT[q['start']]} for q in QA])
        if u.path=='/api/metrics':return self.reply((ROOT/'results/metrics.json').read_bytes())
        if u.path=='/api/query':
            p=parse_qs(u.query)
            try:
                phrase=p['q'][0].strip();kind=p['kind'][0];config=p.get('config',['full'])[0]
                budget=int(p.get('budget',['18'])[0]);inject=p.get('inject',['0'])[0]=='1'
                if not phrase or len(phrase)>180 or kind not in SCHEMAS or config not in CONFIGS or not 1<=budget<=1000:raise ValueError('输入无效')
                return self.reply(run(phrase,kind,config,budget,inject))
            except (KeyError,ValueError):return self.reply({'error':'请求参数无效'},status=400)
        return self.reply({'error':'not found'},status=404)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    print(f'知识推理实验台：http://127.0.0.1:{a.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
