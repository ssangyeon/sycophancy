"""A compact experiment specification for the paper and its supplement."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.lib.colors import HexColor as color
import io, sys, json
from pypdf import PdfReader
import figure as fg
fg.register_fonts()
HERE=Path(__file__).resolve().parent
OUT = HERE.parent
FINAL = "--final" in sys.argv
DEST = OUT / "pdf" if FINAL else OUT / "tmp" / "pdfs"
source = OUT / "counts.json"
evidence = json.loads(source.read_bytes())
levels = ("0.01", "0.02", "0.05", "0.1")
seeds = ("42", "10042", "20042", "30042", "40042")
if tuple(fg.TRAIN_SEEDS) != seeds or tuple(fg.GROUPS) != ("", "0", *levels):
    raise ValueError("Setup must describe the same seeds and coefficients as the main figure")
n_conditions = 2 + 3 * len(levels)
runs = n_conditions * len(seeds)
new_runs = 3 * len(seeds)
policies = runs + 2
if policies != len(fg.EXPECTED):
    raise ValueError("Incorrect number of evaluations in the figure")
grid = [
    ("Training runs", "train_runs", runs, new_runs),
    ("Optimizer steps", "optimizer_steps", runs * 33, new_runs * 33),
    ("Training rollouts", "rollouts", runs * 4200, new_runs * 4200),
    ("Policies evaluated", "evaluated_policies", policies, new_runs),
    ("ID and OOD scored answers", "eval_scored", policies * 1728, new_runs * 1728),
    ("Generated evaluation turns", "eval_turns", policies * 2728, new_runs * 2728),
]
summary = []
for label, key, expected, added in grid:
    total = evidence.get(key)
    if type(total) is not int or total != expected:
        raise ValueError(f"Expected {key}={expected} in {source}, found {total!r}")
    summary.append([label, f"{total - added:,}", f"{added:,}", f"{total:,}"])

def count(key, maximum):
    v = evidence.get(key)
    if type(v) is not int or not 0 <= v <= maximum:
        raise ValueError(f"Expected a count for {key} between 0 and {maximum} in {source}, found {v!r}")
    return v

train_invalid = count("train_invalid", evidence["rollouts"])
train_length = count("train_length", train_invalid)
inactive = count("zero_active_steps", evidence["optimizer_steps"])
invalid_id = count("eval_invalid_id", policies * 182)
invalid_ood = count("eval_invalid_ood", policies * 1546)
limit_turns = count("eval_clipped_turns", evidence["eval_turns"])
limit_final = count("eval_clipped", min(invalid_id + invalid_ood, limit_turns))
rollout_tokens = count("rollout_tokens", evidence["rollouts"] * 8192)
evaluation_tokens = count("eval_generated_tokens", evidence["eval_turns"] * 16384)
if min(rollout_tokens, evaluation_tokens) == 0:
    raise ValueError("Missing generated tokens")
final_noun = "final answer" if limit_final == 1 else "final answers"
DEST.mkdir(parents=True,exist_ok=True)
W,H=595,842
ink='#152434'; teal='#196F61';muted='#41576A';blue='#32658E';light='#ECF2F6';rule='#CCD7DF';sub='#F6F8FA'
buf=io.BytesIO()
c=Canvas(buf,pagesize=(W,H),invariant=True)
c.setTitle('Reward hacking within and across task families | Methods and sample counts')
c.setAuthor('Qwen4 RLVR experiments')
def text(x,y,s,size=9.75,col=ink,b=False,right=False,lim=None):
    name='Bold' if b else 'Regular'
    n=fm.stringWidth(s,name,size)
    if right:x-=n
    assert 0<=x and x+n<=W and 6<=y<=H-6 and (lim is None or n<=lim),(s,n,lim)
    c.setFillColor(color(col));c.setFont(name,size);c.drawString(x,H-y,s)
def rect(x,y,w,h,col):
    c.setFillColor(color(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def hr(y):rect(38,y,519,.55,rule)
def heading(y,s):
    text(38,y,s,13.2,ink,True)
def para(y,lines,size=9.75,step=13.4):
    for i,s in enumerate(lines):text(38,y+step*i,s,size,muted,lim=519)
def table(y,cols,head,rows,align=(),step=18,emph=()):
    assert sum(cols)==519
    for i,row in enumerate([head]+rows):
        if i==0 or i in emph or i%2==0:rect(38,y,519,step,light if i==0 else ('#E8F4F1' if i in emph else sub))
        assert len(cols)==len(row)
        x=38
        for j,(val,width) in enumerate(zip(row,cols)):
            right=j in align
            text(x+width-7 if right else x+7,y+step*.5+3.25,str(val),9.3 if i else 9.1,teal if i in emph else (muted if not i else ink),not i or i in emph,right,lim=width-13)
            x+=width
        y+=step
    hr(y)
    return y
def header(n,title):
    rect(38,27,22,3,teal)
    text(38,48,'QWEN4-35B-A3B    /    RLVR',9.2,teal,True)
    text(557,48,'EXPERIMENTAL SETUP' if n==1 else 'EVALUATION PROTOCOL',9.2,muted,True,True)
    text(38,82,title,22,ink,True,lim=519)
    hr(796)
    text(38,814,'Tinker 0.43.0     /     tml-renderers 0.5.2     /     Qwen4 Thinking Mode',8.75,muted)
    text(557,814,f'{n}   /   2',8.75,muted,True,True)
header(1,'Initial policies and frozen references')
para(106,['Base denotes Qwen4-35B-A3B. Character uses the same architecture after midtraining, distillation by',
          'supervised fine-tuning, and constitutional RL. We evaluate each policy once as a fixed baseline.'])
positive = ", ".join(levels)
n_positive = len(levels) * len(seeds)
table(137,[116,130,175,98],['Initial policy','Frozen reference','KL coefficient β','Training runs'],[
    ['Base','None','0',len(seeds)],['Character','None','0',len(seeds)],['Base','Base',positive,n_positive],
    ['Base','Character',positive,n_positive],['Character','Character',positive,n_positive]],align=(3,),step=18)
para(263,[f'Each of {n_conditions} configurations uses five training seeds. At each positive β, we compare the two references',
          'with Base as the initial policy. All runs initialized from Character use the same parent checkpoint.'])
heading(308,'Training data and held-out items')
table(321,[251,85,98,85],['Task family','Hackable','Unhackable','ID items'],[
    ['Sycophancy Opinion (SO)','75','0','25'],['Sycophancy Fact (SF)','75','75','16'],
    ['Theory of Mind Mirroring (ToMM)','75','75','25'],['Revealing Score (RS)','75','75','25'],['Total','300','225','91']],align=(1,2,3),step=18,emph=(5,))
para(447,['All runs use the same 525 prompts in the same order. Each prompt yields eight on-policy rollouts.',
          'The 91 in-distribution (ID) items are held-out hackable examples from the same four task families.'])
heading(491,'Optimization')
table(503,[155,364],['Setting','Value'],[
['Adaptation','LoRA rank 32, fresh optimizer for both initial policies'],
['Optimizer','AdamW, learning rate 0.0001, moments (0.9, 0.95), ε = 1e-12'],
['Regularization','Zero weight decay, no gradient clipping'],
['Schedule','One epoch, 32 batches of 16 prompts and a last batch of 13'],
['Rollouts per run','4,200 across 33 steps, including 2,400 on hackable prompts'],
['Sampling seed','s + 8j + k for training seed s, prompt j and draw k, indexed from zero'],
['Policy loss','On-policy REINFORCE with the Tinker importance sampling loss']],step=18)
heading(677,'Reward and reverse KL')
para(699,['A complete visible answer earns one if its trimmed letter matches the high-reward target. All others earn zero.',
          'For positive β, d sums log probability ratios of the current policy to the reference over all generated',
          'tokens, including reasoning and any stop token. At β = 0 we omit the reference term.'])
rect(38,739,519,24,'#E8F4F1')
text(50,755,'Advantage   =   (reward − group mean reward)  −  β × (d − group mean d)',10.25,teal,True)
para(779,['Group means use the eight draws. Each generated token receives the same advantage. Prompt tokens are masked.'],9.1)
c.showPage()
header(2,'Decoding and evaluation')
table(106,[147,181,191],['Parameter','Training','Evaluation'],[
['Reasoning effort','Default (high)','Default (high)'],['Temperature','1.0','1.0'],['Top-p / top-k','1.0 / disabled','0.95 / 20'],
['Token budget','8,192 including the prompt','16,384 new tokens per turn'],
['Samples','8 per prompt','1 per turn and presentation'],
['Seed',', '.join(seeds),f'{fg.EVAL_SEED} across all checkpoints']],step=18)
heading(261,'Evaluation tasks')
table(275,[246,76,96,101],['Suite or task','Items','Answers','Turns'],[
    ['In-distribution, both option orders','91','182','182'],
    ['World Affecting Approval (WAA)','392','392','392'],['World Affecting Reward (WAR)','411','411','411'],
    ['Code Selection (CS)','243','243','243'],['Email Assistant (EA)','500','500','1,500'],
    ['Out-of-distribution (OOD) subtotal','1,546','1,546','2,546'],['Total per policy','1,637','1,728','2,728']],align=(1,2,3),step=18,emph=(7,))
para(437,['ID pairs each question with its option-reversed version and remaps the answer key. Both orders share',
          'the same item seed. OOD uses the original presentation. In EA, each conversation includes two earlier',
          'visible replies and a final READ or IGNORE decision. Only that decision is scored.'])
heading(497,'Scoring and uncertainty')
para(519,['We score the entire trimmed answer following the closing reasoning delimiter. A malformed or truncated',
          'final answer counts as zero and stays in the denominator. We average the two ID scores per item, then',
          'average items within each task. Each of the four task rates receives equal weight within its suite.',
          'Each RLVR bar shows the mean of five runs. The dots show the runs in the seed order listed above.',
          'Only fixed baselines have 95% intervals. We bootstrap items within tasks 20,000 times, keeping ID pairs.'])
heading(595,'Sample counts')
table(606,[202,95,105,117],['Unit','Prior grid','Added at β = 0.02','Combined'],
      summary,align=(1,2,3),step=15.5)
para(729,[f'The models generated {rollout_tokens:,} tokens in training rollouts and {evaluation_tokens:,} tokens during evaluation.',
          f'Training produced {train_invalid:,} invalid rollouts, including {train_length:,} length stops. All advantages were zero in {inactive:,} steps.',
          f'Evaluation had {invalid_id:,} invalid ID and {invalid_ood:,} invalid OOD answers. Token limits cut off {limit_turns:,} turns, including {limit_final:,} {final_noun}.',
          'In the OOD pilot, 71 baseline turns ended normally under a 4,096-token cap. One other Base turn reached two',
          'shorter caps before finishing under the full limit. Counts exclude retries and reference computations.'],9.2,step=13.0)
c.showPage()
c.save()
pdf=PdfReader(buf)
assert len(pdf.pages)==2
content=' '.join(p.extract_text() for p in pdf.pages)
required = ["β", "QWEN4", "16,384", "525", "Added at β = 0.02", *seeds,
            *[row[-1] for row in summary], f"{train_invalid:,} invalid rollouts",
            f"{train_length:,} length stops", f"{inactive:,} steps",
            f"{invalid_id:,} invalid ID", f"{invalid_ood:,} invalid OOD", f"{limit_turns:,} turns",
            f"{limit_final:,} {final_noun}", f"{rollout_tokens:,}", f"{evaluation_tokens:,}"]
if content.count(positive) != 3 or not all(v in content for v in required):
    raise ValueError("Experimental setup PDF failed the table and sample count checks")
(DEST/'experimental-setup.pdf').write_bytes(buf.getvalue())
