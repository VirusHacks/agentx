"""Notebook 05: prefix-only state reconstruction, no catalogue access."""
import re
from collections import defaultdict
from symbolic_reader import KEYS,norm,CORRECTIONS
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np

# General control vocabulary, not a lookup from held-out request IDs.
SLOT_WORDS={'brand':r'brand|maker|manufacturer|label','size':r'size|waist','max_price':r'budget|price|price ceiling|spending limit','colour':r'colou?r|shade','category':r'category|item type'}
VERB=r'forget|drop|remove|skip|disregard|ignore|waive|cancel|scrap|ditch'
QUAL=r'(?:(?:the|my|earlier|previous|old|original|stated|prior) )*'
NOUN=r'restriction|requirement|condition|choice|limit|preference|constraint'
FREE=r'flexible|unrestricted|optional|irrelevant|not important|not required|does not matter|doesn.t matter|is fine|will do'
REV_EXTRA=('rather use','let me correct that to','on second thought choose','replace that with','scratch the last choice use','not that colour make it','not that colour instead choose','change it to','switch to','instead choose','actually','rather','correction','on second thought','scratch that')
REV_MARKERS=sorted(set(CORRECTIONS)|set(REV_EXTRA),key=lambda x:-len(x.split()))

def clean(words):return ' '.join(norm(w) for w in words)
def rule_removals(words):
    """Completed removal commands. Coordinates are 1-based inclusive."""
    w=[norm(x) for x in words]; text=' '.join(w); offsets=[0]
    for x in w:offsets.append(offsets[-1]+len(x)+1)
    out=[]
    for k,n in SLOT_WORDS.items():
        n='(?:'+n+')'
        patterns=[rf'\b(?:{VERB}) {QUAL}{n}(?: (?:{NOUN}))?\b',rf'\b(?:any|whatever) {n}(?: (?:is fine|will do|works|is okay))?\b',rf'\b{n} (?:is |are )?(?:{FREE})(?: now)?\b',rf'\b(?:leave|keep|make) {QUAL}{n} (?:{FREE})\b',rf'\bno {n} (?:{NOUN})\b']
        for pat in patterns:
            for m in re.finditer(pat,text):
                start=text[:m.start()].count(' ')+1;end=text[:m.end()].count(' ')+1
                # Do not trigger while a known suffix qualifier is only partly spoken.
                out.append(dict(slot=k,value=None,start=start,end=end,operation='REMOVE',method='rule'))
    # Longest completed command per start/slot; all commands retained chronologically.
    best={}
    for e in out:
        key=(e['slot'],e['start']);old=best.get(key)
        if old is None or e['end']>old['end']:best[key]=e
    return sorted(best.values(),key=lambda e:(e['end'],e['start']))

def is_negative(words,e):
    a=e['start']-1;left=[norm(x) for x in words[max(0,a-3):a]]
    if not left:return False
    # Only local, explicit negation; numeric upper bounds are not exclusions.
    if e['slot']=='max_price':return False
    return left[-1] in ('not','avoid','except','excluding','without') or left[-2:] in (['not','in'],['anything','but'],['not','the'])

def merged_events(symbolic,spans):
    """Freeze upstream selection: A7 category/brand/price, contextual BIO colour/size."""
    out=[dict(e) for e in symbolic['events'] if e['slot'] in ('category','brand','max_price')]
    for e in spans:
        if e['slot'] in ('colour','size') and e['value'] is not None:
            out.append(dict(e,operation='SET',method='bio'))
    return sorted(out,key=lambda e:(e['end'],e['start']))

def replay(words,events,removals=(),negation=False):
    state=dict.fromkeys(KEYS);excluded=defaultdict(set);history=[]
    for e in sorted([*events,*removals],key=lambda e:(e['end'],e['operation']=='REMOVE',e['start'])):
        k=e['slot'];v=e['value'];old=state[k]
        if e['operation']=='REMOVE':
            state[k]=None;excluded[k].clear();op='REMOVE'
        elif negation and is_negative(words,e):
            excluded[k].add(v)
            if old==v:state[k]=None
            op='EXCLUDE'
        else:
            state[k]=v;excluded[k].discard(v);op='REPLACE' if old is not None and old!=v else 'SET'
        history.append(dict(e,operation=op,previous=old))
    return dict(filters=state,exclusions={k:sorted(v) for k,v in excluded.items() if v},events=history)

def pending_rule(words,events,symbolic):
    w=[norm(x) for x in words];n=len(w);last_end=max([e['end'] for e in events],default=0);tail=' '.join(w[last_end:]);
    # A full or partial correction phrase since last completed entity.
    marker=any(re.search(r'\b'+re.escape(p)+r'\b',tail) for p in REV_MARKERS)
    partial=any(tail.endswith(' '.join(p.split()[:i])) for p in REV_MARKERS for i in range(1,len(p.split())) if ' '.join(p.split()[:i]) not in ('i','no','let','on','not'))
    return bool(symbolic['revision_pending'] or marker or partial)

def features(words):
    """Only observed suffix; no final length, future words, gold filters or IDs."""
    w=[norm(x) for x in words][-9:];d={}
    for j,x in enumerate(reversed(w)):
        d[f'w{-j}={x}']=1
        for n in (2,3):
            if len(x)>=n:d[f'suf{-j}={x[-n:]}']=1
    for n in (1,2,3):
        for i in range(len(w)-n+1):d['ng='+' '.join(w[i:i+n])]=1
    text=' '.join(w)
    for k,p in SLOT_WORDS.items():d['slot_'+k]=int(bool(re.search(r'\b(?:'+p+r')\b',text)))
    d['drop_verb']=int(bool(re.search(r'\b(?:'+VERB+r')\b',text)))
    d['free']=int(bool(re.search(r'\b(?:'+FREE+r')\b',text)))
    d['any']=int('any' in w);d['neg']=int('not' in w or 'no' in w)
    d['rule_brand_end']=int(any(e['slot']=='brand' and e['end']==len(w) for e in rule_removals(w)))
    return d

class RevisionModel:
    def fit(self,requests):
        x=[];rem=[];rev=[]
        for r in requests:
            for t in range(1,len(r['words'])+1):
                x.append(features(r['words'][:t]))
                rem.append(int(any(e['operation']=='REMOVE' and e['slot']=='brand' and e['end']==t for e in r['events'])))
                rev.append(int(any(e['operation']=='REPLACE' and e['marker'] and e['start']<=t<e['end'] for e in r['events'])))
        self.vec=DictVectorizer();X=self.vec.fit_transform(x)
        self.remove=LogisticRegression(C=2,class_weight='balanced',max_iter=350,random_state=42).fit(X,rem)
        self.revision=LogisticRegression(C=2,class_weight='balanced',max_iter=350,random_state=42).fit(X,rev)
        return self
    def predict_batch(self,seqs):
        X=self.vec.transform([features(w) for w in seqs]);return self.remove.predict_proba(X)[:,1],self.revision.predict_proba(X)[:,1]

def learned_removals(scores,threshold):
    return [dict(slot='brand',value=None,start=i+1,end=i+1,operation='REMOVE',method='learned') for i,p in enumerate(scores) if p>=threshold and (i==0 or scores[i-1]<threshold)]
