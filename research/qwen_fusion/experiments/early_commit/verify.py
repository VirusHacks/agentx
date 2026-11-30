"""Verify actual streaming causality, search bounds, and memoization parity."""
import argparse
from pathlib import Path
import json
import joblib
from benchmark import MemoCore,Core,EventAgent,run_policy,threadpool_limits
from inputs import RUNTIME,load,write
import evaluate


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',type=Path,required=True)
    args=ap.parse_args();parts,cache=load();core=MemoCore()
    models=joblib.load(args.study/'controllers.joblib')
    selection=json.loads((args.study/'selection.json').read_text())
    policies=json.loads((args.study/'candidate_policies.json').read_text())
    config=policies[selection['best_active_diagnostic']]
    seen={};checks=commits=0
    def forbidden(words):raise AssertionError('Observe invoked final prediction')
    tools=evaluate.Tools();agent=EventAgent(tools,RUNTIME,{'route':'q_union_s','early':config},core=core,models=models,predict=forbidden)
    with threadpool_limits(limits=1):
        for i,r in enumerate(parts['paired_64']):
            tools.searches=0;agent.start('unrelated-'+str(i));prefix=[];ncommits=0
            for word in r['words']:
                prefix.append(word);action=agent.observe(word)
                ncommits+=int(bool(action and action.get('commit')))
                value=(action,tools.searches)
                key=tuple(prefix)
                if key in seen:
                    checks+=1
                    if seen[key]!=value:raise AssertionError('Identical-prefix mismatch')
                seen[key]=value
                if tools.searches>config['max_searches']:raise AssertionError('Early search budget exceeded')
            if ncommits>1:raise AssertionError('Multiple early commitments')
            commits+=ncommits
        if not checks or not commits:raise AssertionError('Causality check did not exercise shared prefixes and active decisions')
        reqs=parts['public_dev'][:12];pred=cache['public_dev'][:12]
        a,_,_=run_policy(core,models,reqs,pred,config)
        b,_,_=run_policy(Core(RUNTIME),models,reqs,pred,config)
        if a!=b:raise AssertionError('Memoized/live CPU state mismatch')
    report={'shared_prefix_checks':checks,'active_requests':commits,'requests':len(parts['paired_64']),
            'early_search_budget':config['max_searches'],'prefix_mismatches':0,'memoized_vs_ordinary_core_requests':len(reqs),
            'memoized_vs_ordinary_core_mismatches':0,'final_predictions_used_during_observe':False}
    write(args.study/'causality_verification.json',report);print(report)

if __name__=='__main__':main()
