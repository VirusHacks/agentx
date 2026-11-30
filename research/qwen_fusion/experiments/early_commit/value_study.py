"""Follow-up: learn whether a counted early search has positive expected score value."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from benchmark import MemoCore,run_policy,save_run,historical_for,threadpool_limits
from inputs import ROOT,DIAGNOSTIC,load,read,write,runtime_hashes,digest
from policy import probability


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--previous',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    before=runtime_hashes();parts,pred=load();core=MemoCore()
    models=joblib.load(args.previous/'controllers.joblib')
    training=read(args.previous/'risk_fit_prefixes.jsonl')
    lengths={r['id']:len(r['words']) for r in parts['risk_fit']}
    targets=[]
    for row in training:
        value=-.02
        if row['post'] is not None:
            p=probability(models['cal'],[probability(models['post'],row['post'])])
            if p>=.95:
                value=(.6*(lengths[row['id']]-row['t'])/lengths[row['id']] if row['correct'] else -1.)-.02
        targets.append(value)
    counts=Counter(r['id'] for r in training)
    weights=np.asarray([1/counts[r['id']] for r in training]);weights*=len(training)/weights.sum()
    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=3.,random_state=42)
    with threadpool_limits(limits=1):
        model.fit([r['pre'] for r in training],targets,sample_weight=weights)
        models['search_value']=model;joblib.dump(models,out/'controllers.joblib')
        write(out/'training_audit.json',{'rows':len(training),'requests':len(counts),'positive_value_labels':sum(v>0 for v in targets),
                                       'source_prefix_sha256':digest(args.previous/'risk_fit_prefixes.jsonl'),
                                       'label':'Immediate candidate commitment after reference p>=0.95, assuming correct final resolution, minus one extra search. A training surrogate, not an exact future-policy value.',
                                       'no_new_diagnostic_fit':True})
        policies={'wait':{'mode':'wait'}}
        for full in (False,True):
            for value in (0.,.01,.03,.06):
                for post in (.95,.98,.995):
                    policies[f'value{value}_full{int(full)}_post{post}']={'mode':'event','pre':.3,'post':post,'value':value,'full_slots':full,'max_searches':2,'interval':2}
        write(out/'candidate_policies.json',policies)
        selected=[]
        for name,p in policies.items():
            rr,s,obs=run_policy(core,models,parts['policy_select'],pred['policy_select'],p)
            save_run(out,'policy_select',name,parts['policy_select'],rr,s,obs)
            selected.append({'policy':name,**s})
        wait=selected[0]
        best=max([r for r in selected if r['wrong_commits']==0 and r['accuracy']>=wait['accuracy']],key=lambda r:(r['score'],-r['searches'],r['policy']=='wait'))['policy']
        active=max(selected[1:],key=lambda r:r['score'])['policy']
        write(out/'policy_selection.json',selected)
        write(out/'selection.json',{'selected':best,'config':policies[best],'best_active_diagnostic':active,'basis':'policy_select only; zero observed wrong commits; no final accuracy regression; highest score'})
        write(out/'selected_policy.json',{'selected':policies[best]})
        configs={'wait':policies['wait'],'value_selected':policies[best],'value_active_diagnostic':policies[active]}
        summaries=[]
        for dataset in ('validation',*DIAGNOSTIC):
            core.clear()
            for name,p in configs.items():
                rr,s,obs=run_policy(core,models,parts[dataset],pred.get(dataset),p,archived=historical_for(dataset))
                save_run(out,dataset,name,parts[dataset],rr,s,obs)
                summaries.append({'dataset':dataset,'policy':name,**s})
                write(out/'summary.json',summaries)
    if runtime_hashes()!=before:raise RuntimeError('Frozen files changed')
    write(out/'manifest.json',{'runtime_hashes':before,'runtime_unchanged':True,'previous_study':str(args.previous),
                              'selected_before_diagnostics':best,'gpu_inference':False,
                              'interpretation':'Follow-up development experiment; validation/diagnostics have been inspected in v1. They are not untouched test data.'})

if __name__=='__main__':main()
