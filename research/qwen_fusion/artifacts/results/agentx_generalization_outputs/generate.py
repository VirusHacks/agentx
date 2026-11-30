"""Notebook 09. Author a fresh controlled benchmark without loading previous requests or models."""
import sys,os,random,json,hashlib,zipfile,itertools,collections
from pathlib import Path
ROOT=Path(os.environ.get('AGENTX_ROOT','/mnt/data'));WORK=ROOT/'agentx_generalization_work';OUT=ROOT/'agentx_generalization_outputs';OUT.mkdir(exist_ok=True);WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT/'ps1-anticipatory-commerce-no-rezolve.zip') as z:z.extractall(WORK/'starter')
START=next((WORK/'starter').rglob('search.py')).parent;sys.path.insert(0,str(START))
from search import search,load_catalogue
cat=load_catalogue();rng=random.Random(291109);slots=('category','colour','brand','size','max_price')
# Independently authored language families. These are controlled paraphrases, not human-collected data.
phrases={
'backpacks':('a backpack','a two-strap bag for my back','backpack'), 'caps':('a cap','a peaked cap','cap'), 'dresses':('a dress','a one-piece dress','dress'), 'headphones':('headphones','headphones for listening to music','headphones'), 'hoodies':('a hoodie','a hooded sweatshirt','hoodie'), 'jackets':('a jacket','an outerwear jacket','jacket'), 'jeans':('jeans','denim jeans','jeans'), 'kurtas':('a kurta','a kurta for traditional wear','kurta'), 'running shoes':('running shoes','shoes meant for jogging','running shoes'), 'sandals':('sandals','open sandals','sandals'), 'shirts':('a shirt','a button-up shirt','shirt'), 'sneakers':('sneakers','casual trainers','sneakers'), 't-shirts':('a T-shirt','a tee','T-shirt'), 'track pants':('track pants','athletic track bottoms','track pants'), 'wallets':('a wallet','a wallet for cards and cash','wallet'), 'watches':('a watch','a wristwatch','watch')}
colour_forms={'black':'jet black','white':'plain white','blue':'blue','navy':'navy blue','green':'green','grey':'gray','red':'red','beige':'beige','olive':'olive green','brown':'brown','maroon':'maroon','yellow':'yellow','pink':'pink','gold':'gold coloured','silver':'silver coloured','tan':'tan'}
hindi={'black':'kaale','white':'safed','blue':'neele','navy':'navy blue','green':'hare','grey':'grey','red':'laal','beige':'beige','olive':'olive green','brown':'bhure','maroon':'maroon','yellow':'peele','pink':'gulabi','gold':'gold','silver':'silver','tan':'tan'}
nums={6:'six',7:'seven',8:'eight',9:'nine',10:'ten',11:'eleven',28:'twenty eight',30:'thirty',32:'thirty two',34:'thirty four',36:'thirty six'}
hnums={6:'chhe',7:'saat',8:'aath',9:'nau',10:'das',11:'gyarah',28:'athais',30:'tees',32:'battees',34:'chauntees',36:'chhattees'}
alpha={'XS':'extra small','S':'small','M':'medium','L':'large','XL':'extra large','XXL':'double extra large'}
def gold(p):return {k:p[k] for k in slots[:-1] if p[k]!=''}
def unique(f,p):return [x['product_id'] for x in search('',f,k=2)]==[p['product_id']]
def cap(p,f):
 for step in (100,50,10,1):
  n=((p['price']+step-1)//step)*step
  if unique({**f,'max_price':n},p):return n
 return None

def select(p,family):
 f=gold(p);b=cap(p,f)
 if b is None:return None
 # vary missing optional filters; do not silently imply missing attributes in text.
 if family in ('elliptical','context','disfluent') and unique(f,p):return f
 if family in ('elliptical','context'):
  for k in ('brand','size'):
   g={x:y for x,y in f.items() if x!=k};v=cap(p,g)
   if k in f and v is not None:return {**g,'max_price':v}
 return {**f,'max_price':b}

def size_surface(v,c,style):
 if v in alpha:return ('size '+v if style=='literal' else ('mera size '+alpha[v] if style=='hindi' else 'in '+alpha[v]))
 n=int(v)
 if style=='hindi':return ('waist ' if c=='jeans' else 'UK size ')+hnums[n]
 if style=='literal':return ('waist ' if c=='jeans' else 'UK ')+v
 return ('a '+nums[n]+' inch waist' if c=='jeans' else 'a UK '+nums[n]+' fit')
def budget_surface(v,style):
 if style=='hindi':return f'{v:,} rupaye se zyada nahi'
 if style=='decimal':return f'no more than {v/1000:g} thousand rupees'
 if style=='literal':return f'up to Rs {v:,}'
 return f'I cannot go over {v:,} rupees'

class Author:
 def __init__(self):self.words=[];self.events=[];self.state={}
 def add(self,s):self.words.extend(s.split());return self
 def event(self,k,v,s):
  start=len(self.words)+1;self.add(s);op='SET' if k not in self.state else 'REPLACE';self.state[k]=v;self.events.append(dict(slot=k,value=v,operation=op,start=start,end=len(self.words),surface=s));return self
 def field(self,k,f,s):
  if k in f:self.event(k,f[k],s)
  return self
 def row(self,id,p,f,family,tags,extra=None):
  assert self.state==f,(self.state,f);assert unique(f,p)
  # Completed event spans, not token-value oracle; stable earliest is retrospective only.
  trace=[];state={};events={e['end']:e for e in self.events}
  for t in range(1,len(self.words)+1):
   if t in events:state[events[t]['slot']]=events[t]['value']
   hits=search('',state,k=2);trace.append(dict(t=t,observed_filters=dict(state),pending_slots=[e['slot'] for e in self.events if e['start']<=t<e['end']],target_unique=len(hits)==1 and hits[0]['product_id']==p['product_id']))
  earliest=len(self.words)
  for i in range(len(trace)-1,-1,-1):
   if not trace[i]['target_unique']:break
   earliest=i+1
  return dict(id=id,text=' '.join(self.words),words=self.words,filters=f,target=p['product_id'],earliest=earliest,tags=tags,family=family,events=self.events,trace=trace,**(extra or {}))

def make(p,f,family,i):
 a=Author();c=f['category'];literal,semantic,h=phrases[c];cl=f['colour'];brand=f.get('brand');sz=f.get('size');b=f.get('max_price');s=lambda style:size_surface(sz,c,style) if sz else '';money=lambda style:budget_surface(b,style) if b is not None else ''
 def core(kind='semantic'):
  a.event('category',c,semantic if kind=='semantic' else literal).event('colour',cl,'in '+colour_forms[cl]);a.field('brand',f,'made by '+str(brand)).field('size',f,s('word'))
 tags=[]
 if family=='elliptical':
  a.field('brand',f,str(brand)).event('colour',cl,colour_forms[cl]).event('category',c,literal).field('size',f,s('literal')).field('max_price',f,money('literal'))
 elif family=='context':
  a.add(['I need to replace my old one.','Could you help me find'][i%2]);core();a.field('max_price',f,money('word'))
 elif family=='numeric':
  a.field('max_price',f,money('decimal')).add('for').event('category',c,semantic).event('colour',cl,'the colour should be '+colour_forms[cl]).field('size',f,s('word')).field('brand',f,'from '+str(brand))
 elif family=='code_mixed':
  tags=['code_mixed'];a.add(['Mujhe','Ek baar dikhao'][i%2]).event('colour',cl,hindi[cl]+' rang ka').event('category',c,h).field('brand',f,str(brand)+' ka').field('size',f,s('hindi')).field('max_price',f,money('hindi')).add('chahiye')
 elif family=='distractor':
  a.add(['This is a gift for someone turning nine.','I have already checked three other shops.'][i%2]);core();a.field('max_price',f,money('word'))
 elif family=='correction':
  tags=['correction'];wrong=rng.choice([x for x in colour_forms if x!=cl]);a.event('category',c,semantic).event('colour',wrong,'in '+wrong).field('brand',f,'from '+str(brand)).field('size',f,s('word')).field('max_price',f,money('literal')).add(['Scratch my first colour choice;','On second thought,'][i%2]).event('colour',cl,colour_forms[cl]+' instead')
 elif family=='late':
  tags=['late_constraint'];a.event('category',c,literal).event('colour',cl,'in '+colour_forms[cl]).field('brand',f,'by '+str(brand));a.add('That should do. Oh, one last detail:');a.field('size',f,s('word')).field('max_price',f,money('word'))
 elif family=='disfluent':
  a.add(['Um,','Well, let me see,'][i%2]).event('category',c,literal).add('uh,').field('brand',f,'from '+str(brand)).event('colour',cl,'the '+colour_forms[cl]+' one').field('size',f,s('literal')).field('max_price',f,money('decimal')).add('if available.')
 return a.row(f'fresh-{family}-{i:03d}',p,f,family,tags)

families=['elliptical','context','numeric','code_mixed','distractor','correction','late','disfluent'];core=[];used=set()
for family in families:
 for c in sorted(phrases):
  candidates=[p for p in cat if p['category']==c];rng.shuffle(candidates);candidates.sort(key=lambda p:p['product_id'] in used);n=0
  for p in candidates:
   f=select(p,family)
   if f is None:continue
   core.append(make(p,f,family,len(core)));used.add(p['product_id']);n+=1
   if n==2:break
  assert n==2,(family,c,n)
# Paired suffix probes: equal observed prefix, distinct uniquely determined targets.
# 16 size and 16 colour pairs; same budget and all other fields, only one changed value.
pairs=[];pair_used=set()
for field in ('size','colour'):
 groups=collections.defaultdict(list)
 for p in cat:
  if not p[field]:continue
  groups[tuple(p[k] for k in slots[:-1] if k!=field)].append(p)
 options=[]
 for group in groups.values():
  for p,q in itertools.combinations(group,2):
   if p[field]==q[field]:continue
   b=max(p['price'],q['price']);f={**gold(p),'max_price':b};g={**gold(q),'max_price':b}
   if unique(f,p) and unique(g,q):options.append((p,q,f,g))
 rng.shuffle(options);n=0
 for p,q,f,g in options:
  if p['product_id'] in pair_used or q['product_id'] in pair_used:continue
  pair_used.update((p['product_id'],q['product_id']));pid=f'pair-{field}-{n:02d}';c=p['category'];a=Author().event('category',c,phrases[c][1]).event('colour',p['colour'],'in '+colour_forms[p['colour']]).event('brand',p['brand'],'made by '+p['brand']);a.field('size',f,size_surface(p['size'],c,'word') if p['size'] else '').event('max_price',f['max_price'],budget_surface(f['max_price'],'word')).add('That should be everything.')
  prefix=list(a.words);import copy
  x=copy.deepcopy(a).add('Yes, those details are correct.');y=copy.deepcopy(a).add('Wait, I need to change that.').event(field,q[field],('use '+colour_forms[q[field]]+' instead' if field=='colour' else size_surface(q['size'],c,'word')+' instead'))
  for j,(a0,p0,f0,tags) in enumerate(((x,p,f,[]),(y,q,g,['correction']))):pairs.append(a0.row(f'{pid}-{j}',p0,f0,'paired_'+field,tags,{'pair_id':pid,'shared_prefix_words':len(prefix),'branch':j}))
  n+=1
  if n==16:break
 assert n==16,(field,n)
allrows=core+pairs;assert len({r['text'].casefold() for r in allrows})==len(allrows)
# No evaluation on prior datasets before this freeze. Freeze full labels plus a blind input-only view.
def write(path,rows):path.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf8')
for name,rows in [('core',core),('paired',pairs)]:
 write(OUT/f'{name}.jsonl',rows);write(OUT/f'{name}_inputs_only.jsonl',[{k:r[k] for k in ('id','text','words')} for r in rows])
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*.jsonl')) if p.name in ('core.jsonl','paired.jsonl','core_inputs_only.jsonl','paired_inputs_only.jsonl')};(OUT/'frozen_manifest.json').write_text(json.dumps({'seed':291109,'counts':{'core':len(core),'paired':len(pairs)},'sha256':manifest,'policy':'No training or threshold selection on these requests. Once inspected, they are a diagnostic benchmark; obtain fresh independent tests for final selection.'},indent=2))
print('FROZEN',len(core),len(pairs),manifest,flush=True)
