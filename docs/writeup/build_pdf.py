"""Build the source-grounded AgentX technical write-up. Run from any directory.

Install reportlab; optional PyMuPDF is used by verify_pdf.py for rendering.
The report reads the saved final evaluation, not a newly run benchmark.
"""
from pathlib import Path
import hashlib
import json
import subprocess

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/writeup'
OUT.mkdir(parents=True, exist_ok=True)
SUMMARY = ROOT / 'evaluation/final_evaluation/summary.json'
DATA = json.loads(SUMMARY.read_text())
PDF = ROOT / 'docs/AgentX-Technical-Writeup.pdf'
REPOSITORY = 'https://github.com/VirusHacks/agentx'
W, H = A4
M = 40
CW = W - 2 * M
INK = '#13263C'
TEXT = '#283B4E'
MUTED = '#586B7C'
BLUE = '#2865C7'
TEAL = '#087E80'
AMBER = '#A36517'
RED = '#B44040'
LINE = '#DCE4EB'
PANEL = '#F3F6FA'
PALE = '#EAF3F5'

font_dir = Path('/System/Library/Fonts/Supplemental')
if (font_dir / 'Arial.ttf').exists():
    for name, file in [('Body', 'Arial.ttf'), ('Bold', 'Arial Bold.ttf'), ('Italic', 'Arial Italic.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Italic', boldItalic='Bold')
else:
    # Portable, dependency-free fallback; report text uses ASCII except supported Greek.
    for name, original in [('Body', 'Helvetica'), ('Bold', 'Helvetica-Bold'), ('Italic', 'Helvetica-Oblique')]:
        pdfmetrics.registerFont(pdfmetrics.Font(name, original, 'WinAnsiEncoding'))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Italic', boldItalic='Bold')

C = canvas.Canvas(str(PDF), pagesize=A4, pageCompression=1)
C.setTitle('AgentX | Knowing When to Commit | Technical Write-up')
C.setAuthor('AgentX project')
C.setSubject('Anticipatory Commerce: architecture, models, evaluation, constraints and reproducibility')
y = 0
page_number = 0
layout = []


def para(text, x=M, top=None, width=CW, size=10, leading=None, color=TEXT, bold=False):
    global y
    top = y if top is None else top
    p = Paragraph(text, ParagraphStyle('p', fontName='Bold' if bold else 'Body', fontSize=size,
                  leading=leading or size * 1.4, textColor=colors.HexColor(color)))
    _, height = p.wrap(width, H)
    p.drawOn(C, x, H - top - height)
    if top == y:
        y = top + height
    return height


def body(text, size=10, gap=9):
    para(text, size=size)
    space(gap)


def space(h=10):
    global y
    y += h


def line(top, x=M, width=CW, color=LINE):
    C.setStrokeColor(colors.HexColor(color))
    C.setLineWidth(.6)
    C.line(x, H-top, x+width, H-top)


def rect(x, top, width, height, fill=PANEL, stroke=None, radius=6):
    C.setFillColor(colors.HexColor(fill))
    C.setStrokeColor(colors.HexColor(stroke or fill))
    C.roundRect(x, H-top-height, width, height, radius, fill=1, stroke=bool(stroke))


def heading(text):
    space(5)
    para(text, size=11.2, color=INK, bold=True)
    space(7)


def note(text):
    body(text, size=7.8, gap=6)


def callout(title, text, fill=PALE):
    global y
    top = y
    ps = ParagraphStyle('callout', fontName='Body', fontSize=8.5, leading=11.5, textColor=colors.HexColor(TEXT))
    p = Paragraph(f'<b>{title}</b><br/>{text}', ps)
    _, ph = p.wrap(CW-24, H)
    rect(M, top, CW, ph+22, fill=fill)
    p.drawOn(C, M+12, H-top-ph-11)
    y = top+ph+31


def table(headers, rows, widths, size=9, highlight=None):
    global y
    styles = [ParagraphStyle('cell', fontName='Body', fontSize=size, leading=size*1.32,
                            textColor=colors.HexColor(TEXT)),
              ParagraphStyle('head', fontName='Bold', fontSize=size-0.3, leading=size*1.25,
                            textColor=colors.white)]
    values = [[Paragraph(str(v), styles[1]) for v in headers]]
    values += [[Paragraph(str(v), styles[0]) for v in row] for row in rows]
    t = Table(values, colWidths=[CW*f for f in widths])
    commands = [('BACKGROUND', (0,0), (-1,0), colors.HexColor(INK)),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('LEFTPADDING', (0,0), (-1,-1), 7), ('RIGHTPADDING',(0,0),(-1,-1),7),
                ('TOPPADDING',(0,0),(-1,-1),5), ('BOTTOMPADDING',(0,0),(-1,-1),5),
                ('LINEBELOW',(0,1),(-1,-1),.4,colors.HexColor(LINE))]
    for i in range(1, len(values)):
        if i % 2 == 0:
            commands.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor(PANEL)))
    if highlight:
        for i in highlight:
            commands.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor(PALE)))
    t.setStyle(TableStyle(commands))
    _, h = t.wrap(CW,H)
    t.drawOn(C,M,H-y-h)
    y += h+8


def start(section, title, subtitle):
    global y, page_number
    page_number += 1
    C.bookmarkPage(f'page{page_number}')
    C.addOutlineEntry(f'{page_number}. {section}', f'page{page_number}', 0)
    rect(0,0,W,7,INK,radius=0)
    y = 30
    para(f'AGENTX  /  TECHNICAL WRITE-UP  /  {section.upper()}', size=8.1, color=TEAL, bold=True)
    space(12)
    para(title, size=21, leading=24, color=INK, bold=True)
    space(8)
    para(subtitle, size=8.6, leading=11.5, color=MUTED)
    space(9)
    line(y)
    space(8)


def end(source):
    assert y < H-67, f'Page {page_number} overflow: content ends at {y:.1f}'
    layout.append({'page':page_number, 'content_bottom_pt':round(y,1), 'available_bottom_pt':round(H-67,1)})
    para(source, top=H-57, size=7.4, leading=9.5, color=MUTED)
    line(H-34)
    C.setFont('Body',7.5)
    C.setFillColor(colors.HexColor(MUTED))
    C.drawString(M,22,'AgentX  |  Techfest IIT Bombay')
    C.setFillColor(colors.HexColor(TEAL))
    label = 'github.com/VirusHacks/agentx'
    C.drawString(M+190,22,label)
    C.linkURL(REPOSITORY,(M+190,20,M+190+pdfmetrics.stringWidth(label,'Body',7.5),31),relative=0)
    C.drawRightString(W-M,22,f'{page_number} / 3')
    C.showPage()


def metrics(items, compact=False):
    global y
    top=y; gap=9; width=(CW-gap*(len(items)-1))/len(items)
    for i,(value,label,desc) in enumerate(items):
        x=M+i*(width+gap)
        rect(x,top,width,66 if compact else 78,fill='#FFFFFF',stroke=LINE)
        rect(x,top,width,3,fill=TEAL if i%2 else BLUE,radius=0)
        para(label.upper(),x=x+8,top=top+11,width=width-14,size=7.1,bold=True,color=MUTED)
        para(value,x=x+8,top=top+27,width=width-16,size=21,bold=True,color=INK)
        para(desc,x=x+8,top=top+(48 if compact else 52),width=width-16,size=7.1 if compact else 8,leading=9 if compact else 10.2,color=MUTED)
    y=top+(74 if compact else 87)


def plot(name, height):
    global y
    path = ROOT / 'docs/writeup/assets' / f'{name}.png'
    if not path.exists():
        raise FileNotFoundError('Run docs/writeup/build_figures.py before building the PDF')
    C.drawImage(str(path), M, H-y-height, width=CW, height=height, mask='auto')
    y += height + 3


def architecture():
    global y
    path = ROOT / 'docs/writeup/assets/architecture-isometric-v2.png'
    # Preserve the generated asset's native aspect ratio; never stretch labels.
    from reportlab.lib.utils import ImageReader
    width, height = ImageReader(str(path)).getSize()
    display_height = CW * height / width
    C.drawImage(str(path), M, H-y-display_height, width=CW, height=display_height, mask='auto')
    y += display_height + 6
    note('<b>Figure 1.</b> Default CPU path: parser + E5 slot support + calibrated EV/UCB policy. '
         'SageMaker trains the models offline. The optional Qwen endpoint is disabled in the reported CPU configuration; '
         'all product IDs come from counted search.')


# 1. System and headline results
start('01 / Updated system', 'AgentX: knowing when to commit',
      'Challenge 1: Anticipatory Commerce | Techfest IIT Bombay 2026-27<br/>'
      f'<font color="{TEAL}"><b>PROJECT REPOSITORY</b>  <link href="{REPOSITORY}">github.com/VirusHacks/agentx</link></font>')
body('A multilingual shopping agent combining explicit language rules, a <b>Qwen-distilled E5 slot reader</b> and '
     '<b>uncertainty-aware early commitment</b>. SageMaker-trained models run locally on CPU. [1, 2]',size=9.3,gap=8)
metrics([('45.25','Public-dev score','45.07 before; 0 wrong early'),('100%','Research accuracy','1,234 / 1,234 requests'),
         ('99.96%','Fresh accuracy','9,896 / 9,900 requests'),('0.21 ms','Per-word mean','Reported observe() latency')])
heading('1  Anticipation under a penalty for mistakes')
body('<b>1,074 products.</b> A wrong early commit costs 1.0; a correct final answer earns 0.4. '
     'The score rewards anticipation and penalises wasted searches. Perfect final-only answers score <b>40</b>. [1]',size=8.9,gap=4)
callout('Official score, averaged over requests and multiplied by 100',
        '0.4 x correct + 0.6 x correct x early_share - wrong_commits - 0.02 x min(wasted_searches, 10). '
        'Early share is zero if any commit or the final answer is wrong.')
heading('2  Runtime architecture: rules, E5, risk control, verification')
architecture()
body('<b>What changed:</b> negation, contrastive and Devanagari parsing; E5 replaces MiniLM; '
     'catalogue-constrained Bayesian decoding fills uncertain slots; ensemble disagreement raises commit risk.<br/>'
     '<b>Default evaluation:</b> no GPU or endpoint call. finish() verifies every request. Optional prefetch uses the '
     'same counted search boundary and is disabled by default. [2]',size=8.5,gap=5)
end('Sources: [1, 2] system and scoring; [3] evaluations; [4] training pipeline; [5] reported component timings. Evidence key on page 3.')

# 2. Updated quantitative evidence
start('02 / Before and after', 'Better accuracy, measured trade-offs',
      'Same 12 datasets | previous MiniLM-era snapshot vs updated E5/UCB runtime | saved evaluator logs')
metrics([('8 → 2','Wording errors','75% fewer; 900 requests'),('151 / 300','Early dev requests','147 before; 8.77% early share'),
         ('301 / 300','Dev searches','1.003 calls per request'),('0','Wrong early commits','Research + fresh wording')],compact=True)
heading('3  Score and accuracy across every evaluation set')
plot('results-12-datasets',240)
note('<b>Figure 2.</b> Hollow: previous score; filled: updated score. Correct = current final accuracy; Wrong = current early wrong commits. '
     'The score axis is zoomed. Fresh suffixes are random seeds. [3]')
heading('4  Final errors fall; early commitment still carries risk')
plot('before-after-errors',150)
note('<b>Figure 3.</b> Same requests before and after. Research accuracy rises from 1,232/1,234 to 1,234/1,234. '
     'Fresh synthetic final errors rise from 1 to 2; wrong early commits rise from 11 to 12. [3]')
callout('Fresh wording: 99.78% final accuracy, zero wrong early commits',
        '<b>898 / 900 correct</b>, up from 892; mean score <b>41.59</b>, up from 41.01. '
        'Across all 9,900 fresh requests: <b>9,896 correct</b>, up from 9,891. '
        'The 12 synthetic wrong early commits all recover at finish(); final accuracy does not erase those events.')
end('Before: committed summary pinned in docs/writeup/evidence/. After: current summaries verified against all saved per-request logs.')

# 3. Models, measured contribution and constraints
start('03 / Models and validation', 'Multilingual perception, explicit risk',
      'SageMaker training changes the models; local CPU inference preserves the lightweight evaluation path.')
heading('5  Models used and their roles')
table(['Model / status','Training and form','Runtime role'],[
    ['<b>multilingual-e5-small</b><br/>Tier 2 · CPU reader',
     'intfloat; 12 layers. Qwen3-4B SFT teacher; attention pooling and prototype cosine heads. SageMaker A10G training.',
     '64.5 MiB INT8 ONNX; ~7.8 ms/invocation. Pruned SentencePiece + Python Viterbi. Bayesian slot decoding; exact rules retain priority.'],
    ['<b>5-MLP ensemble</b><br/>Commit controller',
     'Each: 30 inputs > 32 ReLU > p, r. Retrained on 20,000 parser replays; 6,000 calibration requests.',
     '114 KiB JSON; pure Python. Isotonic risk calibration + 1.5 x ensemble standard deviation; lambda = 2.75.'],
    ['<b>Qwen3-4B SFT</b><br/>Teacher / optional Tier 3',
     'Team adapter: Dash10107/agentx-qwen4b-ddp. Teacher-labelled hard examples for E5 training.',
     'Optional SageMaker endpoint at finish() only if slots remain incomplete. Fills missing slots. Disabled by default.']
],[.25,.37,.38],size=8.5)
body('<b>Decision:</b> p_eff = min(1, p_cal + 1.5 x sigma_p), with a 0.05 floor outside low-risk states. '
     'After hard guards pass, commit iff <b>(1-p_eff) x 0.6 x r > 2.75 x p_eff</b>. '
     'p is answer-change risk; r is remaining request share. [2, 4]',size=8.4,gap=6)
heading('6  E5 contribution with the updated policy held fixed')
plot('e5-reader-ablation',160)
note('<b>Figure 4.</b> E5 on/off, same updated parser and EV/UCB policy; 300 requests per set. '
     'Wording 01 gains <b>2.67 accuracy points and 1.07 score points</b>. All six runs have zero wrong early commits. '
     'This does not isolate the UCB contribution. [3]')
heading('7  Validation and operating limits')
body('<b>10/10 local tests passed:</b> five compliance and five adversarial tests, including <b>18 curated language cases</b> '
     'covering contrastives, negation, number/size forms, Devanagari and semantic synonyms. These are regression tests, not a broad zero-shot benchmark. [6]<br/>'
     '<b>Remaining risk:</b> 12 wrong early commits on 9,000 fresh synthetic requests (0.40 per 300); all recovered at finish(). '
     'Four final errors remain across 9,900 fresh requests. [3]',size=8.5,gap=6)
body('<b>Scope:</b> closed catalogue, at most one correction, and cheapest feasible matching. Development sets informed tuning; '
     'fresh data are synthetic. Endpoint escalation and live voice performance are not measured here. '
     'Reported 0.21 ms/word and 7.8 ms/E5 call are component timings, not end-to-end latency. [2, 5]',size=8.2,gap=7)
body(f'<b>Code and evidence:</b> <link href="{REPOSITORY}" color="{TEAL}">github.com/VirusHacks/agentx</link><br/>'
     '<b>Reproduce:</b> <font name="Courier" size="7.4">python3 evaluate.py --agent agent.py --log /tmp/agentx-dev.jsonl</font>',size=7.8,gap=6)
body('<b>Evidence key:</b> [1] docs/STARTER_KIT.md; evaluate.py. [2] agent.py; docs/ARCHITECTURE.md.<br/>'
     '[3] evaluation/final_evaluation/; docs/writeup/evidence/before-summary.json. [4] train/sagemaker/train_e5_distill.py; model/.<br/>'
     '[5] README.md (reported timings). [6] tests/test_adversarial.py; tests/test_compliance.py; write-up test record.',size=7.2,gap=3)
end('Updated E5/UCB snapshot | Qwen endpoint disabled for reported CPU results | Source hashes and test record accompany the report.')

C.save()

# Cross-check all report aggregates against the saved per-request evidence.
totals = {'requests':0,'correct':0,'wrong_commits':0,'searches':0}
fresh = {'requests':0,'correct':0,'wrong_commits':0}
for key,configs in DATA.items():
    rows=[json.loads(line) for line in (SUMMARY.parent/'logs'/f'{key}__agent_reader.jsonl').read_text().splitlines()]
    a=configs['agent_reader']
    assert len(rows)==a['requests']
    n_correct=sum(r['correct'] for r in rows)
    n_wrong=sum(r['wrong_commits'] for r in rows)
    assert n_correct==round(a['accuracy']*a['requests'])
    assert n_wrong==a['wrong_commits']
    assert abs(sum(r['score'] for r in rows)/len(rows)*100-a['score'])<1e-8
    assert sum(r['searches'] for r in rows)==round(a['searches']*a['requests'])
    assert all(r['correct'] for r in rows if r['wrong_commits'])
    for field, value in [('requests',len(rows)),('correct',n_correct),('wrong_commits',n_wrong),('searches',sum(r['searches'] for r in rows))]:
        totals[field]+=value
        if key.startswith('fresh_') and field in fresh:
            fresh[field]+=value
assert (totals['requests'],totals['correct'],totals['wrong_commits'])==(11134,11130,12)
assert (fresh['requests'],fresh['correct'],fresh['wrong_commits'])==(9900,9896,12)
try:
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
except (OSError,subprocess.CalledProcessError):
    revision='unavailable'
paths=['ABSTRACT.md','README.md','agent.py','evaluate.py','search.py','model/hazard.json',
       'evaluation/final_evaluation/summary.json','train/ablation_results.md','train/lambda_sweep_results.md',
       'notebooks/15_final_agent_evaluation.ipynb','docs/writeup/build_pdf.py',
       'docs/writeup/build_figures.py','docs/writeup/assets/plot-data.json','train/lambda_sweep.json',
       'docs/writeup/assets/results-12-datasets.png','docs/writeup/assets/before-after-errors.png',
       'docs/writeup/assets/e5-reader-ablation.png','docs/writeup/assets/architecture-isometric-v2.png',
       'docs/writeup/architecture-isometric-v2-prompt.txt','docs/writeup/evidence/before-summary.json',
       'docs/writeup/evidence/before-provenance.json','train/sagemaker/train_e5_distill.py',
       'model/slot_model.int8.onnx','model/spm_vocab.json','tests/test_adversarial.py','tests/test_compliance.py','docs/writeup/evidence/test-record.json']
manifest={'document':PDF.name,'date':'2026-12-01','git_revision':revision,'page_count':page_number,'repository':REPOSITORY,
          'saved_reader_totals':totals,'fresh_reader_totals':fresh,'layout':layout,
          'sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
          'notes':['Public dev included once in the 12-set total.','Fresh suffixes are seeds, not evaluation dates.',
                   'Updated SageMaker-trained E5 and EV/UCB configuration; optional Qwen endpoint excluded.',
                   'PDF generation verifies all 12-dataset aggregates directly against saved logs.']}
(OUT/'build-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'pdf':str(PDF),'pages':page_number,'totals':totals,'layout':layout},indent=2))
