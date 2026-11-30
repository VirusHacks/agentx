"""Causal experimental controller. No benchmark files or cached predictions are read here."""
import copy
import math

class EventGate:
    def __init__(self, max_searches=2, interval=2):
        self.max_searches=max_searches
        self.interval=interval
        self.searches=0
        self.last_t=-interval
        self.last_signature=None
        self.committed=False

    def ready(self, t, signature, eligible):
        if self.committed or not eligible:
            return False
        changed=signature != self.last_signature
        if not changed and t-self.last_t < self.interval:
            return False
        self.last_signature=signature
        self.last_t=t
        return True

    def can_search(self):
        return self.searches < self.max_searches

    def searched(self):
        self.searches+=1

class PredictionCache:
    """Evaluator-only injection; exact complete-word keys, never IDs or gold filters."""
    def __init__(self):self.values={}
    def add(self, words, prediction):
        key=tuple(words)
        if key in self.values and self.values[key]!=prediction:
            raise ValueError('Conflicting predictions for the same observed words')
        self.values[key]=copy.deepcopy(prediction)
    def __call__(self, words):return copy.deepcopy(self.values[tuple(words)])


def probability(model, x):
    return float(model.predict_proba([x])[0,1]) if model is not None else 0.


def reuse_rows(ret, words, filters):
    """Match frozen Retrieval.lookup's cache rule without making a new search."""
    from neural import matches
    if ret.cache is None:return None
    old,rows,old_query=ret.cache
    if len(rows)>=ret.k:return None
    if not all(k in filters and (filters[k]<=v if k=='max_price' else filters[k]==v) for k,v in old.items()):return None
    sub=[p for p in rows if matches(p,filters)]
    if len(sub)<=1 or ' '.join(words)==old_query:return sub
    return None


def make_agent_class():
    # Keep pure policy tests usable without loading the research ML stack.
    from final_agent import HybridAgent, intersect
    import slm11 as slm

    class EventAgent(HybridAgent):
        def start(self, request_id):
            super().start(request_id)
            self.gate=EventGate(self.cfg['early'].get('max_searches',2),self.cfg['early'].get('interval',2))
            self.decisions=[]

        def observe(self, word):
            self.words.append(word)
            c=self.cfg['early']; w=self.words
            if self.gate.committed:return None
            if not slm.eligible(w,self.core.reader,self.core.schema,{'min_probe_words':6}):return None
            st=self.core.state(w); s=st[2]
            shared=intersect(s['a'],s['b'])
            enough=all(k in shared for k in ('category','colour','size','brand')) if c.get('full_slots',False) else True
            signature=(tuple(sorted(s['a'].items())),tuple(sorted(s['b'].items())),s['pending'],s['revisions'],w[-1].lower().strip('.,!?') in ('please','thanks','thank','you','bas'))
            if not self.gate.ready(len(w),signature,self.core.engine.eligible(s) and enough):return None
            info=self.core.early_features(w,st)
            if info is None:return None
            pre,ys=info
            pre_p=probability(self.models.get('pre'),pre)
            if pre_p<c.get('pre',0.):return None
            f=shared
            hits=reuse_rows(self.ret,w,f)
            if hits is None:
                if not self.gate.can_search():return None
                if 'value' in c:
                    if self.models.get('search_value') is None:
                        raise ValueError('Search-value policy requires its fitted model')
                    if float(self.models['search_value'].predict([pre])[0])<c['value']:return None
                before=self.ret.calls
                hits,complete=self.ret.lookup(w,f)
                if self.ret.calls>before:self.gate.searched()
            else:complete=True
            candidate=self.core.engine.candidate(s,(f,hits)) if complete else None
            if candidate is None:return None
            post=self.core.engine.post(s,pre,ys,(f,hits),candidate)
            raw=probability(self.models.get('post'),post)
            p=probability(self.models['cal'],[raw]) if self.models.get('cal') is not None else raw
            gain=.6*p*float(pre[18])-(1-p)-.02
            commit=p>=c.get('post',.98) and gain>c.get('utility',0.)
            self.decisions.append({'t':len(w),'p':p,'pre_p':pre_p,'gain':gain,'candidate':candidate['product_id'],'commit':commit,'early_searches':self.gate.searches})
            if not commit:return None
            self.gate.committed=True
            self.commit=candidate['product_id']
            return {'commit':self.commit,'filters':f,'confidence':p}
    return EventAgent
