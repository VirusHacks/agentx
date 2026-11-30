"""Launch the unchanged official evaluator in a clean subprocess."""
from pathlib import Path
import argparse, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
STARTER=ROOT/'evaluation/starter/ps1-anticipatory-commerce'
parser=argparse.ArgumentParser()
parser.add_argument('--mode', choices=['gpu','cpu','baseline'], default='gpu')
parser.add_argument('--limit',type=int)
parser.add_argument('--log',type=Path)
args=parser.parse_args()
agent={'gpu':str(ROOT/'runtime/agent.py'),'cpu':str(ROOT/'fallback/agent.py'),'baseline':'baseline'}[args.mode]
log=(args.log or ROOT/'local_runs'/f'{args.mode}_dev_results.jsonl').resolve()
log.parent.mkdir(parents=True,exist_ok=True)
cmd=[sys.executable,str(STARTER/'evaluate.py'),'--agent',agent,'--log',str(log)]
if args.limit is not None:
    if args.limit<=0:parser.error('--limit must be positive')
    cmd+=['--limit',str(args.limit)]
subprocess.run(cmd,cwd=STARTER,check=True)
