"""Rebuild the E5/UCB report charts from current logs and a pinned historical summary."""
import hashlib
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/pdfs/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
OUT=ROOT/'docs/writeup/assets'
SUMMARY=ROOT/'evaluation/final_evaluation/summary.json'
BEFORE=ROOT/'docs/writeup/evidence/before-summary.json'
data=json.loads(SUMMARY.read_text()); before=json.loads(BEFORE.read_text())
INK,MUTED,TEAL,BLUE,RED='#13263C','#586B7C','#087E80','#2865C7','#B44040'
OLD='#98A7B6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
'axes.titlesize':9,'axes.titleweight':'bold','axes.titlecolor':INK,'text.color':INK,
'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':INK,'axes.spines.top':False,
'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#DCE4EB',
'grid.color':'#E5EBF0','grid.linewidth':.6,'svg.fonttype':'none','savefig.facecolor':'white'})
figures={}
source_paths=[SUMMARY,BEFORE]
def save(fig,name,evidence):
    for ext in ['png','svg']:
        target = OUT/f'{name}.{ext}'
        fig.savefig(target,dpi=330)
        if ext == 'svg':
            target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
    figures[name]=evidence;plt.close(fig)
for name,configs in data.items():
    for config in ['agent_reader','agent_stdlib','baseline']:
        path=SUMMARY.parent/'logs'/f'{name}__{config}.jsonl';source_paths.append(path)
        rows=[json.loads(s) for s in path.read_text().splitlines()];a=configs[config]
        assert len(rows)==a['requests']
        assert sum(r['correct'] for r in rows)==round(a['accuracy']*len(rows))
        assert sum(r['wrong_commits'] for r in rows)==a['wrong_commits']
        assert abs(100*sum(r['score'] for r in rows)/len(rows)-a['score'])<1e-8

# 12-set paired score plot. Point-position comparison uses a disclosed zoomed axis.
names=['Public dev','Prospective 64','Paired 64','Synthetic test','Synthetic stress','Robustness 256',
       'Fresh wording 01','Fresh wording 02','Fresh wording 03','Fresh synthetic 04','Fresh synthetic 05','Fresh synthetic 06']
ys=np.array([0,1,2,3,4,5,6.6,7.6,8.6,10.2,11.2,12.2])
fig=plt.figure(figsize=(7.15,3.5));ax=fig.add_axes([.25,.14,.44,.77])
ax.set_ylim(12.85,-1.6);ax.set_xlim(39.5,46.2)
ax.set_yticks(ys,names);ax.tick_params(axis='y',length=0,pad=8,labelsize=7.8)
ax.set_xticks([40,41,42,43,44,45]);ax.set_xlabel('Official score (zoomed axis)',labelpad=4)
ax.grid(axis='x');ax.set_axisbelow(True);ax.axvline(40,color='#8595A4',ls=(0,(3,3)),lw=1)
tab=fig.add_axes([.70,.14,.295,.77],sharey=ax);tab.set_xlim(0,1);tab.set_ylim(ax.get_ylim());tab.axis('off')
for x,t in [(.01,'N'),(.37,'Correct'),(.79,'Wrong')]:tab.text(x,-.95,t,fontsize=7.3,weight='bold')
plotted=[]
for i,(name,configs) in enumerate(data.items()):
    a,b=configs['agent_reader'],before[name]['agent_reader'];yy=ys[i]
    col=TEAL if name.startswith('fresh_') else BLUE
    ax.plot([b['score'],a['score']],[yy,yy],color='#C5D3DF',lw=2.4)
    ax.scatter(b['score'],yy,s=33,facecolors='white',edgecolors=OLD,zorder=3,linewidths=1.3)
    ax.scatter(a['score'],yy,s=23,c=col,zorder=4)
    ax.text(max(a['score'],b['score'])+.10,yy+.13,f'{a["score"]:.2f}',size=7.1,color=col,weight='bold')
    for x,t in [(.01,f'{a["requests"]:,}'),(.37,f'{a["accuracy"]:.2%}')]:tab.text(x,yy+.13,t,size=7.5)
    tab.text(.84,yy+.13,str(a['wrong_commits']),size=7.5,color=RED if a['wrong_commits'] else MUTED)
    plotted.append({'dataset':name,'before':b,'after':a})
fig.text(.025,.96,'Before → after | all 12 datasets',size=10,weight='bold')
fig.text(.56,.96,'○ Previous',size=7.4,color=MUTED);fig.text(.70,.96,'● Updated',size=7.4,color=BLUE)
fig.text(.83,.96,'● Fresh updated',size=7.4,color=TEAL)
save(fig,'results-12-datasets',plotted)

# Aggregate improvements with an explicit retained safety trade-off.
groups=[('Research',list(data)[:6]),('Fresh wording',list(data)[6:9]),('Fresh synth.',list(data)[9:])]
agg=[]
for label,keys in groups:
    n=sum(data[k]['agent_reader']['requests'] for k in keys)
    rows={'name':label,'n':n}
    for status,src in [('before',before),('after',data)]:
        rows[status]={'errors':sum(round((1-src[k]['agent_reader']['accuracy'])*src[k]['agent_reader']['requests']) for k in keys),
                     'wrong':sum(src[k]['agent_reader']['wrong_commits'] for k in keys)}
    agg.append(rows)
fig,(left,right)=plt.subplots(1,2,figsize=(7.15,2.1));fig.subplots_adjust(left=.08,right=.98,top=.77,bottom=.25,wspace=.28)
xx=np.arange(3);bw=.30
for ax,key,limit in [(left,'errors',9.8),(right,'wrong',14.7)]:
    for j,(status,col) in enumerate([('before',OLD),('after',TEAL)]):
        vals=[a[status][key] for a in agg];pos=xx+(j-.5)*bw
        ax.bar(pos,vals,width=bw,color=col,zorder=3)
        for x,v in zip(pos,vals):ax.text(x,v+.28,str(v),ha='center',size=8,weight='bold',color=col)
    ax.set_xticks(xx,[f'{a["name"]}\n(n={a["n"]:,})' for a in agg],fontsize=7.1)
    ax.set_ylim(0,limit);ax.grid(axis='y');ax.set_axisbelow(True);ax.tick_params(axis='x',length=0)
left.set_ylabel('Wrong final answers');right.set_ylabel('Wrong early commits')
left.set_yticks([0,2,4,6,8]);right.set_yticks([0,4,8,12])
fig.text(.025,.94,'Fresh wording errors: 8 → 2',size=9.5,weight='bold')
fig.text(.55,.94,'Early risk persists on synthetic data',size=9.1,weight='bold')
fig.text(.29,.02,'■ Previous',color=OLD,size=8);fig.text(.57,.02,'■ Updated',color=TEAL,size=8)
save(fig,'before-after-errors',agg)

# Current reader ablation, holding the updated parser and EV/UCB policy fixed.
keys=list(data)[6:9];fig,(left,right)=plt.subplots(1,2,figsize=(7.15,2.05))
fig.subplots_adjust(left=.09,right=.98,top=.77,bottom=.27,wspace=.35)
ab=[];xx=np.arange(3);bw=.31
for k in keys:
    ab.append({'dataset':k,'stdlib':data[k]['agent_stdlib'],'e5':data[k]['agent_reader']})
for ax,metric,lim in [(left,'accuracy',103),(right,'score',46)]:
    for j,(status,col) in enumerate([('stdlib',OLD),('e5',TEAL)]):
        vals=[a[status][metric]*(100 if metric=='accuracy' else 1) for a in ab]
        pos=xx+(j-.5)*bw;ax.bar(pos,vals,width=bw,color=col,zorder=3)
        for x,v in zip(pos,vals):
            ax.text(x,v+lim*.025 if j else v-lim*.14,f'{v:.2f}',ha='center',fontsize=6.8,color=col if j else INK,weight='bold')
    ax.set_xticks(xx,['Wording 01','Wording 02','Wording 03'],fontsize=7.4)
    ax.set_ylim(0,lim+lim*.06);ax.grid(axis='y');ax.set_axisbelow(True);ax.tick_params(axis='x',length=0)
left.set_ylabel('Final accuracy (%)');right.set_ylabel('Official score')
fig.text(.025,.94,'E5 improves all three wording sets',size=9.2,weight='bold')
fig.text(.55,.94,'Same parser + EV/UCB policy',size=9.2,weight='bold')
fig.text(.21,.035,'■ Reader off (stdlib)',color=OLD,size=8);fig.text(.60,.035,'■ E5 reader on',color=TEAL,size=8)
save(fig,'e5-reader-ablation',ab)
manifest={'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
'figures':figures,'note':'Current summaries verified against logs. Before: pinned committed summary; see evidence/before-provenance.json. No retraining.'}
(OUT/'plot-data.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'figures':list(figures)},indent=2))
