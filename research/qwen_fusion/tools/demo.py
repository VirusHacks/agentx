"""Stream a custom query through the actual agent, without reading benchmark labels."""
from pathlib import Path
import argparse, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'evaluation/starter/ps1-anticipatory-commerce'))
from evaluate import Tools, load_agent
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['gpu','cpu'],default='gpu');p.add_argument('query',nargs='+');a=p.parse_args()
location=ROOT/('runtime' if a.mode=='gpu' else 'fallback')/'agent.py'
class TraceTools(Tools):
    def search(self,query='',filters=None,k=10):
        rows=super().search(query,filters,k)
        print('SEARCH',self.searches,filters,'->',len(rows),'hits')
        return rows
tools=TraceTools();agent=load_agent(str(location))(tools);agent.start('demo')
for word in ' '.join(a.query).split():
    out=agent.observe(word);print('OBSERVE',repr(word),'->',out if out else 'WAIT')
t0=time.perf_counter();final=agent.finish();print('FINAL',final,'| searches',tools.searches,'| finish seconds',round(time.perf_counter()-t0,3))
