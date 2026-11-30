"""Causal symbolic reference reader. No request labels, product IDs or catalogue lookups.
Vocabulary is supplied at construction from catalogue attribute domains only.
"""
import re
from difflib import SequenceMatcher
from decimal import Decimal, InvalidOperation

KEYS = ('category','colour','size','brand','max_price')
ALIASES = {
 'category':{'running shoes':['running sneakers','jogging shoes','runners','running shoe','jogging shoe'], 'sneakers':['casual sneakers','casual shoes','sneaker','trainers'], 'sandals':['slides','floaters','sandal'], 't-shirts':['t-shirt','t shirt','tshirt','tee','tees','tshirts'], 'track pants':['trackpants','joggers','track pant'], 'hoodies':['hoodie','hooded sweatshirt'], 'jackets':['jacket'], 'shirts':['shirt','casual shirt'], 'dresses':['dress'], 'kurtas':['kurta'], 'jeans':['pair of jeans','denims','denim'], 'backpacks':['backpack','bag pack','rucksack','ruck sack'], 'caps':['cap'], 'headphones':['headset','headphone'], 'watches':['watch','wristwatch','wrist watch'], 'wallets':['wallet']},
 'colour':{'navy':['navy blue'],'olive':['olive green'],'grey':['gray'],'gold':['golden'],'black':['kaala','kaale','kala','kale'],'pink':['gulabi'],'red':['laal','lal'],'brown':['bhura']},
 'size':{'XS':['extra small'],'S':['small'],'M':['medium'],'L':['large'],'XL':['extra large'],'XXL':['2XL','double XL'],'6':['six'],'7':['seven'],'8':['eight'],'9':['nine'],'10':['ten','das'],'11':['eleven']},
 'brand':{}}
CORRECTIONS = ('no change that to','sorry i meant','wait i meant','actually make it','i mean','make that','or rather','no no','oops','sorry matlab','sorry','actually','nahi','matlab','no wait','change that to','instead of','i meant')
# Explicit negative exclusion ("not black") is not a replacement; unsupported by official schema.
BUDGET_CUES = ('not more than','less than','up to','under','below','within','max','budget','maximum','at most','upto','underneath')
SIZE_CUES = {'size','uk','waist','number'}
ONES = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(), range(20)))
TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(),range(20,100,10)))
HINDI = {'saadhe teen hazaar':3500,'pandrah sau':1500,'satrah sau':1700,'paanch hazaar':5000,'dhai hazaar':2500,'do hazaar':2000,'teen hazaar':3000,'char hazaar':4000,'chaar hazaar':4000}
NUMBER_WORDS=set(ONES)|set(TENS)|{'hundred','thousand'}
END_PUNCT=('.',',',';','!','?')

def norm(w):
    return w.lower().strip(' ,.!?;:—–"()[]')

def end_marker(raw):
    return raw.endswith(END_PUNCT)

def match_phrase(ws,i,phrases):
    for p in sorted(phrases,key=lambda s:(-len(s.split()),s)):
        bits=p.split()
        if ws[i:i+len(bits)]==bits:return i+len(bits),p
    return None

def amount_at(ws,raw,i,full):
    """Return amount, exclusive end, and whether numeric phrase is unfinished.
    A number can be provisionally interpreted before the next word closes it.
    """
    m=re.fullmatch(r'(?:₹|rs\.?)?(\d[\d,]*(?:\.\d+)?)(k)?',ws[i])
    if m:
        try: v=Decimal(m[1].replace(',',''))*(1000 if m[2] else 1)
        except InvalidOperation:return None
        if (full or not m[2]) and v>=100 and v==int(v):return int(v),i+1,False
    if not full:return None
    h=match_phrase(ws,i,HINDI)
    if h:return HINDI[h[1]],h[0],False
    j=i; group=total=0; scale=False
    while j<len(ws) and ws[j] in NUMBER_WORDS:
        w=ws[j]
        if w in ONES:group+=ONES[w]
        elif w in TENS:group+=TENS[w]
        elif w=='hundred':group=max(group,1)*100;scale=True
        else:total+=max(group,1)*1000;group=0;scale=True
        j+=1
        if end_marker(raw[j-1]):break
    if scale and total+group>=100:
        return total+group,j,j==len(ws) and not end_marker(raw[j-1])
    return None

class Reader:
    def __init__(self, vocab, stage=7):
        self.stage=stage
        self.vocab={k:sorted(set(v)) for k,v in vocab.items()}
        self.lex={}
        for slot in KEYS[:-1]:
            for v in self.vocab[slot]:
                forms=[v]+(ALIASES.get(slot,{}).get(v,[]) if stage>=2 else [])
                for f in forms:self.lex[tuple(norm(w) for w in f.split())]=(slot,v)
        self.max_span=max(map(len,self.lex))
        self.fuzzy_lex=[(k[0],s,v) for k,(s,v) in self.lex.items() if len(k)==1 and s in ('brand','category','colour') and len(k[0])>=4]
        self.prefixes={k[:j] for k in self.lex for j in range(1,len(k))}
        self.reset()
    def reset(self):self.words=[]
    def observe(self,word):
        self.words.append(word)
        return self.parse(self.words)
    def finish(self):return self.parse(self.words,final=True)
    def parse(self,words,final=False):
        raw=list(words); ws=[norm(w) for w in raw]; n=len(ws); state=dict.fromkeys(KEYS); events=[]; pending=set(); revision=False; i=0; budget_context=False
        while i<n:
            w=ws[i]
            marker=match_phrase(ws,i,CORRECTIONS) if self.stage>=6 else None
            if marker:
                revision=True;i=marker[0];budget_context=False;continue
            cue=match_phrase(ws,i,BUDGET_CUES)
            if cue:
                budget_context=True;i=cue[0];continue
            if w in ('rs','₹','inr'):i+=1;continue
            num=amount_at(ws,raw,i,self.stage>=4)
            if num:
                value,end,open_num=num;slot='max_price';kind='number'
            else:
                found=None;end=i+1;kind='exact'
                for length in range(min(self.max_span,n-i),0,-1):
                    key=tuple(ws[i:i+length])
                    if key in self.lex:found=self.lex[key];end=i+length;break
                if found is None and self.stage>=3 and len(w)>=4 and w.isalpha():
                    # Restrict fuzzy matching to near-identical spellings and a unique canonical answer.
                    scores={}
                    for form,s,v in self.fuzzy_lex:
                        if abs(len(form)-len(w))>1 or form[0]!=w[0]:continue
                        sc=SequenceMatcher(None,w,form).ratio()
                        if sc>=.88:scores[s,v]=max(sc,scores.get((s,v),0))
                    ranked=sorted(scores.items(),key=lambda x:-x[1])
                    if ranked and (len(ranked)==1 or ranked[0][1]-ranked[1][1]>=.07):found=ranked[0][0];kind='fuzzy'
                if found is None:
                    if self.stage>=7 and not final:
                        tail=tuple(ws[i:]);
                        if tail in self.prefixes:pending.add('entity')
                        if budget_context and (w in NUMBER_WORDS or any(tuple(p.split()[:len(tail)])==tail for p in HINDI)):pending.add('max_price')
                        if w in SIZE_CUES and i==n-1:pending.add('size')
                    i+=1;continue
                slot,value=found;open_num=False
                if slot=='size':
                    prev=ws[i-1] if i else ''; after=ws[end] if end<n else ''
                    if self.stage<5 and not (prev in SIZE_CUES):i=end;continue
                    if self.stage>=5:
                        # Do not interpret an unfinished budget number as a shoe size.
                        if budget_context and (w in NUMBER_WORDS or w.isdigit()) and prev not in SIZE_CUES and after not in SIZE_CUES:
                            if not final and end==n:pending.add('max_price')
                            i=end;continue
                        if len(w)==1 and w.isalpha() and raw[i].islower() and prev not in SIZE_CUES and after not in SIZE_CUES and not revision:i=end;continue
            previous=state[slot]
            # In early ablations, first mention wins; A6 introduces explicit revision and latest value.
            if previous is None or self.stage>=6:
                state[slot]=value
                events.append({'slot':slot,'value':value,'start':i+1,'end':end,'surface':' '.join(raw[i:end]),'method':kind,'operation':'REPLACE' if previous is not None and previous!=value else 'SET'})
            if self.stage>=6:revision=False
            budget_context=False
            if self.stage>=7 and not final:
                if open_num:pending.add('max_price')
                if end==n and tuple(ws[i:end]) in self.prefixes and not end_marker(raw[end-1]):pending.add(slot)
            i=end
        if self.stage>=7 and not final:
            if budget_context:pending.add('max_price')
            if n and ws[-1] in SIZE_CUES: # prefix cue alone vs trailing size qualifier
                if not events or events[-1]['slot']!='size' or events[-1]['end']!=n-1:pending.add('size')
            # "not X" is not a positive filter; flag unsupported negation for downstream abstention.
            if re.search(r'\bnot\s+(?!more\b|over\b|above\b)', ' '.join(ws)):pending.add('negation')
        return {'filters':state,'events':events,'revision_pending':revision,'pending_slots':sorted(pending)}
