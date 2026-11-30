"""Exercise real EventAgent and retrieval code with controlled prefix-only perception."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'experiments/early_commit'),str(ROOT/'runtime'),str(ROOT/'evaluation/starter/ps1-anticipatory-commerce')]
from policy import make_agent_class,reuse_rows
from final_agent import Retrieval

PRODUCT={'product_id':'fixture-product','category':'shoes','colour':'blue','size':'9','brand':'Brand','price':100}
class Fixed:
    def __init__(self,p):self.p=p
    def predict_proba(self,x):return np.array([[1-self.p,self.p] for _ in x])
class NegativeValue:
    def predict(self,x):return np.array([-1. for _ in x])
class Tools:
    def __init__(self):self.searches=0
    def search(self,q,f,k):self.searches+=1;return [dict(PRODUCT)]
class FakeCore:
    def __init__(self):
        self.schema={'classes':{'category':['shoes'],'colour':['blue'],'size':['9'],'brand':['Brand']},'size_by_category':{'shoes':['9']}}
        self.reader=SimpleNamespace(parse=lambda w,final=False:{'filters':{'category':'shoes','colour':'blue','size':'9'},'revision_pending':False,'pending_slots':[]})
        self.engine=SimpleNamespace(eligible=lambda s:True,candidate=lambda s,cache:cache[1][0] if cache[1] else None,post=lambda *args:[0.])
    def state(self,w):
        f={'category':'shoes','colour':'blue','size':'9'}
        return f,f,{'a':f,'b':f,'pending':False,'revisions':0}
    def early_features(self,w,st):
        pre=np.zeros(20);pre[18]=.5
        return pre,[]

class IntegrationTests(unittest.TestCase):
    def agent(self,post=None,**early):
        tools=Tools()
        def forbidden(w):raise AssertionError('Final prediction accessed during observe')
        agent=make_agent_class()(tools,ROOT/'runtime',{'route':'q_union_s','early':{'mode':'event','pre':0.,'post':.98,'max_searches':2,'interval':2,**early}},core=FakeCore(),predict=forbidden,models={'pre':Fixed(1.),'post':post or Fixed(1.),'cal':None})
        agent.start('one');return agent,tools

    def test_actual_agent_reconsiders_reuses_and_never_reads_final_prediction(self):
        risk=Fixed(.1);agent,tools=self.agent(post=risk,max_searches=1)
        for word in ['blue','shoes','size','nine','for','me']:self.assertIsNone(agent.observe(word))
        self.assertEqual(tools.searches,1)
        risk.p=1.
        self.assertIsNone(agent.observe('and'))
        result=agent.observe('now')
        # Cache reconsideration remains legal after the one-search budget is spent.
        self.assertEqual(result['commit'],PRODUCT['product_id'])
        self.assertEqual(tools.searches,1)
        self.assertIsNone(agent.observe('extra'))
        agent.start('two');self.assertFalse(agent.gate.committed);self.assertEqual(agent.gate.searches,0)

    def test_actual_agent_obeys_search_budget_when_cache_cannot_be_reused(self):
        agent,tools=self.agent(post=Fixed(.1))
        for word in ['a','b','c','d','e','f','g','h','i','j','k','l']:
            agent.ret.cache=None
            agent.observe(word)
        self.assertEqual(tools.searches,2)
        self.assertEqual(agent.gate.searches,2)

    def test_identical_prefix_actions_independent_of_request_id(self):
        a,ta=self.agent();b,tb=self.agent();b.start('unrelated-id')
        prefix=['blue','shoes','size','nine','for','me','please']
        self.assertEqual([a.observe(w) for w in prefix],[b.observe(w) for w in prefix])
        self.assertEqual(ta.searches,tb.searches)

    def test_negative_search_value_prevents_actual_search(self):
        agent,tools=self.agent(value=0.)
        agent.models['search_value']=NegativeValue()
        for w in ['blue','shoes','size','nine','for','me']:self.assertIsNone(agent.observe(w))
        self.assertEqual(tools.searches,0)

    def test_retrieval_cannot_reuse_widened_or_truncated_sets(self):
        ret=Retrieval(Tools());ret.cache=({'colour':'blue','max_price':150},[PRODUCT],'old')
        self.assertEqual(reuse_rows(ret,['new'],{'colour':'blue','max_price':120}),[PRODUCT])
        self.assertIsNone(reuse_rows(ret,['new'],{'colour':'blue','max_price':200}))
        self.assertIsNone(reuse_rows(ret,['new'],{'max_price':120}))
        ret.cache=({'colour':'blue'},[PRODUCT]*64,'same')
        self.assertIsNone(reuse_rows(ret,['same'],{'colour':'blue'}))

if __name__=='__main__':unittest.main()
