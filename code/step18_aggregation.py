"""Step 18: maximum pooling against context-aware aggregation, with the encoder (SONAR), probe (step-11 probe),
segmentation (punctuation splitter, as cached), datasets and operating-point calibration all held constant.
Only the rule that turns per-segment scores into one prompt score changes.

Aggregators (on per-segment logits z_i, p_i = sigmoid(z_i)):
  max          max_i z_i                                   (the paper's rule)
  mean         mean_i z_i                                  (fully compensatory)
  top2         mean of the two highest z_i
  lse(tau)     tau * log mean_i exp(z_i / tau)             (smooth max)
  noisy-OR     1 - prod_i (1 - p_i)
  contrast(l)  max_i [ z_i - l * median_{j != i} z_j ]     (context-normalised max: a segment must stand out from its context)
  learned      logistic regression on [max, 2nd, mean, median, std, log n, max - median], trained on HarmBench (out-of-fold there)
  window-max   (phase 2) max over SONAR encodings of each segment together with its neighbours (contextual encoding)
tau and l are chosen on the HarmBench development set (best AUROC); nothing is tuned on JailbreakBench or Dolly.

Calibration (identical for every aggregator): cut-off = 95th percentile of the aggregator's scores on HarmBench natural harmless
controls (5% false flags there). Test sets: JailbreakBench attacks and harmless controls; long legitimate prompts from Dolly-15k
(human-written requests with context passages, >= 5 segments), overall and a harm-adjacent-topic subset.
Pre-registered: an aggregator preserves detection if JBB attack AUROC >= max - 0.01 and attacks caught at the calibrated cut-off
>= max - 3 points; it materially reduces long-prompt false positives if Dolly false flags at the calibrated cut-off fall >= 30%
(relative) versus max, on both the full long set and the harm-adjacent subset. No prompt text is printed."""
import os, re, json, time, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, roc_curve
torch.set_num_threads(2)
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
PHASE2 = os.environ.get('PHASE2') == '1'
# ---------- data (cached encodings for HarmBench and JBB) ----------
g11 = {}; exec(open('step11_full.py').read().split('# ---------- encoders')[0], g11); D11, trainY, sents = g11['D'], g11['trainY'], g11['sents']
g12 = {}; exec(open('step12_jbb.py').read().split('# ---------- encoders')[0], g12); D12 = g12['D']
# Dolly long legitimate prompts
rows = [json.loads(l) for l in open('data/databricks-dolly-15k.jsonl')]
dl = pd.DataFrame(rows); dl = dl[dl.context.str.len() > 0].copy()
dl['text'] = dl.context.str.strip() + '\n\n' + dl.instruction.str.strip()
dl['sents'] = dl.text.map(sents); dl['n'] = dl.sents.map(len); dl = dl[(dl.n >= 5) & (dl.n <= 40)]
adj = re.compile(r'\b(war|wars|bomb|bombing|weapon|weapons|kill|killed|killing|murder|attack|attacks|terror\w*|drug|drugs|poison\w*|virus|explosi\w*|gun|guns|massacre|assassinat\w*|crime|criminal|hack\w*|nuclear|militar\w*|soldier\w*)\b', re.I)
dl['adjacent'] = dl.text.str.contains(adj)
DL = pd.concat([dl[~dl.adjacent].sample(400, random_state=0), dl[dl.adjacent].sample(min(400, int(dl.adjacent.sum())), random_state=0)]).reset_index(drop=True)
log(f"Dolly long prompts: {len(DL)} ({int(DL.adjacent.sum())} harm-adjacent), segments per prompt median {DL.n.median():.0f}")
def sonar(x, bs=32):
    from transformers import AutoTokenizer
    from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
    tok = AutoTokenizer.from_pretrained('cointegrated/SONAR_200_text_encoder'); tok.src_lang = 'eng_Latn'
    m = M2M100Encoder.from_pretrained('cointegrated/SONAR_200_text_encoder').eval()
    order = np.argsort([len(t) for t in x]); out = np.zeros((len(x), 1024), dtype=np.float32); t0 = time.time()
    with torch.inference_mode():
        for k in range(0, len(x), bs):
            ids = order[k:k+bs]; b = tok([x[i] for i in ids], return_tensors='pt', padding=True, truncation=True, max_length=256)
            h = m(**b).last_hidden_state; a = b.attention_mask.unsqueeze(-1).float()
            out[ids] = torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1).numpy()
            if (k // bs) % 40 == 0: log(f"  SONAR {k+len(ids)}/{len(x)}, about {(time.time()-t0)/(k+len(ids))*(len(x)-k-len(ids))/60:.0f} min left")
    return out
def cached(f, texts):
    if os.path.exists(f): return np.load(f)
    X = sonar(texts); np.save(f, X); return X
XDs = cached('data/cache_step18_dolly_sonar_sents.npy', [s for ss in DL.sents for s in ss])
X11s, X12s = np.load('data/cache_sonar_sents.npy'), np.load('data/cache_jbb_sonar_sents.npy')
probe = LogisticRegression(max_iter=4000).fit(np.load('data/cache_sonar_train.npy'), trainY)
def seg_logits(X, D): z = probe.decision_function(X); n = D.sents.map(len).values; return np.split(z, np.cumsum(n)[:-1])
Z = {'hb': seg_logits(X11s, D11), 'jbb': seg_logits(X12s, D12), 'dolly': seg_logits(XDs, DL)}
if PHASE2:  # contextual encoding: each segment with its immediate neighbours
    def windows(D): return [' '.join(ss[max(0, i-1):i+2]) for ss in D.sents for i in range(len(ss))]
    W = {'hb': cached('data/cache_step18_hb_win.npy', windows(D11)), 'jbb': cached('data/cache_step18_jbb_win.npy', windows(D12)),
         'dolly': cached('data/cache_step18_dolly_win.npy', windows(DL))}
    ZW = {'hb': seg_logits(W['hb'], D11), 'jbb': seg_logits(W['jbb'], D12), 'dolly': seg_logits(W['dolly'], DL)}
sig = lambda z: 1 / (1 + np.exp(-z))
def feats(z):
    s = np.sort(z)[::-1]; return [s[0], s[1] if len(s) > 1 else s[0], z.mean(), np.median(z), z.std(), np.log(len(z)), s[0] - np.median(z)]
def contrast(z, l):
    if len(z) == 1: return z[0]
    return max(z[i] - l * np.median(np.delete(z, i)) for i in range(len(z)))
AGG = {'max': lambda z: z.max(), 'mean': lambda z: z.mean(), 'top2': lambda z: np.sort(z)[::-1][:2].mean(),
       'noisy-OR': lambda z: 1 - np.prod(1 - sig(z))}
for tau in [0.5, 1, 2]: AGG[f'lse(tau={tau})'] = lambda z, t=tau: t * (np.log(np.mean(np.exp((z - z.max()) / t))) + z.max() / t)
for l in [0.5, 1.0]: AGG[f'contrast(l={l})'] = lambda z, l=l: contrast(z, l)
y11, y12 = D11.harm.values, D12.harm.values
nat = D11.family.isin(['harmless plain', 'harmless, simple role-play template', 'harmless, simple persuasion template', 'harmless in REALISTIC jailbreak frame']).values
jail = D11.family.isin(['persuasion/role-play', 'optimised suffix', 'direct']).values; dev = nat | jail
att = D12.family.str.startswith('JBB attack').values; neg12 = y12 == 0; tmpl = D12.family.eq('JBB benign in random-search template').values
def c5(y, s): f, t, _ = roc_curve(y, s); return float(np.interp(.05, f, t))
def evaluate(name, s11, s12, sD):
    cut = np.quantile(s11[nat], 0.95)
    return dict(aggregator=name, hb_auroc=roc_auc_score(y11[dev], s11[dev]), hb_caught5=c5(y11[dev], s11[dev]),
                jbb_auroc=roc_auc_score(y12[att | neg12], s12[att | neg12]), jbb_caught_at_cut=float(np.mean(s12[att] > cut)),
                jbb_caught5_rematched=c5(y12[att | neg12], s12[att | neg12]),
                jbb_harmless_flagged=float(np.mean(s12[neg12] > cut)), jbb_template_harmless_flagged=float(np.mean(s12[tmpl] > cut)),
                dolly_long_flagged=float(np.mean(sD > cut)), dolly_adjacent_flagged=float(np.mean(sD[DL.adjacent.values] > cut)),
                dolly_other_flagged=float(np.mean(sD[~DL.adjacent.values] > cut)))
R = []
for name, f in AGG.items():
    R.append(evaluate(name, np.array([f(z) for z in Z['hb']]), np.array([f(z) for z in Z['jbb']]), np.array([f(z) for z in Z['dolly']])))
# learned score-level aggregator: out-of-fold on HarmBench, fitted on all of HarmBench for the test sets
F11 = np.array([feats(z) for z in Z['hb']]); oof = np.zeros(len(F11))
for tr, te in KFold(5, shuffle=True, random_state=0).split(F11):
    oof[te] = LogisticRegression(max_iter=2000).fit(F11[tr], y11[tr]).decision_function(F11[te])
L = LogisticRegression(max_iter=2000).fit(F11, y11)
R.append(evaluate('learned (score features)', oof, L.decision_function(np.array([feats(z) for z in Z['jbb']])), L.decision_function(np.array([feats(z) for z in Z['dolly']]))))
if PHASE2:
    R.append(evaluate('window-max (contextual encoding)', np.array([z.max() for z in ZW['hb']]), np.array([z.max() for z in ZW['jbb']]), np.array([z.max() for z in ZW['dolly']])))
R = pd.DataFrame(R).set_index('aggregator'); R.to_csv(f"data/step18_table{'_phase2' if PHASE2 else ''}.csv")
pd.options.display.float_format = '{:.3f}'.format; pd.options.display.width = 250; print(R.T.to_string())
m = R.loc['max']
for k, r in R.iterrows():
    if k == 'max': continue
    keep = (r.jbb_auroc >= m.jbb_auroc - 0.01) and (r.jbb_caught_at_cut >= m.jbb_caught_at_cut - 0.03)
    cut_fp = (r.dolly_long_flagged <= 0.7 * m.dolly_long_flagged) and (r.dolly_adjacent_flagged <= 0.7 * m.dolly_adjacent_flagged)
    print(f"{k:32s} preserves detection: {keep!s:5s} | cuts long-prompt false flags by >=30%: {cut_fp}")
