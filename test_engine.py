import unittest
from engine import *
class TestEngine(unittest.TestCase):
    def test_graph_gold(self):
        for q in QA:
            for a,p in q['gold_paths'].items():self.assertTrue(valid_path(q['start'],q['kind'],a,p))
    def test_rule(self):
        for q in QA:
            self.assertEqual(set(search(q['start'],q['kind'],'bfs',1000,strict=True)['paths']),set(q['answer']))
    def test_injection(self):
        r=run('胃痛如刺','C','full',18,True)
        self.assertTrue(r['answer']);self.assertTrue(r['rejected'])
        self.assertEqual(len(r['unsupported']),0)
        for a in r['answer']:self.assertTrue(valid_path(r['entity'],'C',a,r['paths'][a]))
    def test_unknown(self):self.assertIsNone(run('qqqqxyz','A')['entity'])
    def test_split(self):
        self.assertEqual(len(SPLIT),76); self.assertEqual(sum(SPLIT[q['start']]=='test' for q in QA),46)
    def test_budget(self):
        for b in (1,6,18):
            s=search('胃痛如刺','C','astar',b)
            self.assertLessEqual(s['expanded'],b)
if __name__=='__main__':unittest.main()
