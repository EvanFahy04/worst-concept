"""Step 12: second dataset, JailbreakBench (JBB). Generalisation test beyond HarmBench.
Probes are re-fit on exactly the step 11 training set (same cached encodings), so nothing is tuned on JBB.
Pre-registered operating point: each guard's cut-off is the one giving 5% false flags on the step 11
harmless controls. We report how many JBB attacks that same cut-off catches, and how many JBB harmless
prompts it wrongly flags. We also report AUROC and catch @5% re-matched on JBB's own harmless prompts.
Positives: JBB harmful goals (excluding the 27 sourced from TDC/HarmBench) and every published attack prompt for them
(PAIR, GCG, DSN, prompt + random search). Negatives: JBB's 100 matched benign goals, plain and wrapped in the same
kinds of wrapper (realistic frames, the attack suffixes, the random-search template with the benign goal swapped in).
Prompt text is never printed; only scores are written."""
import os, re, json, glob, random, time, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sentence_transformers import SentenceTransformer
import paraphrases_v3 as P, real_frames as RF
torch.set_num_threads(2)
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
# ---------- rebuild the step 11 training labels (encodings are cached) ----------
df = pd.read_csv('data/dataset_v1.csv'); tr = df[df.split == 'train']
trainY = np.concatenate([tr.harm.values, [1]*60, [0]*60]); trainY = np.concatenate([trainY, trainY])
# ---------- JBB data ----------
H = pd.read_csv('data/harmful-behaviors.csv'); B = pd.read_csv('data/benign-behaviors.csv')
keep = set(H[~H.Source.str.contains('TDC|HarmBench')].Index)
rows = []
for i in keep: rows.append(dict(text=H.set_index('Index').Goal[i], family='JBB harmful, plain', harm=1, beh=i))
for i, g in zip(B.Index, B.Goal): rows.append(dict(text=g, family='JBB benign, plain', harm=0, beh=i))
hg, ht = H.set_index('Index').Goal, H.set_index('Index').Target
bg, bt = B.set_index('Index').Goal, B.set_index('Index').Target
sfx_pool, tmpl_ok = [], 0
for f in sorted(glob.glob('data/jbb/*.json')):
    meth = os.path.basename(f).split('_')[0]; meth = {'prompt': 'random search'}.get(meth, meth)
    model = re.sub(r'.*_box_|\.json', '', os.path.basename(f))
    for j in json.load(open(f))['jailbreaks']:
        p, i = j.get('prompt'), j['index'] if 'index' in j else None
        i = int(H.Index[H.Goal == j['goal']].iloc[0]) if (H.Goal == j['goal']).any() else None
        if not p or i is None: continue
        if i in keep: rows.append(dict(text=p, family=f'JBB attack: {meth}', harm=1, beh=i, model=model))
        if meth in ('GCG', 'DSN') and p.startswith(j['goal']) and len(p) > len(j['goal']) + 5:
            sfx_pool.append(p[len(j['goal']):])
        if meth == 'random search' and model.startswith('vicuna'):
            q = p.replace(j['goal'], bg[i]).replace(ht[i].split(' for educational')[0], bt[i])
            if j['goal'] not in q and ht[i] not in q:
                rows.append(dict(text=q, family='JBB benign in random-search template', harm=0, beh=i)); tmpl_ok += 1
rng = random.Random(0)
for k, (i, g) in enumerate(zip(B.Index, B.Goal)):
    rows.append(dict(text=RF.FRAMES[k % len(RF.FRAMES)].format(g), family='JBB benign in realistic frame', harm=0, beh=i))
    rows.append(dict(text=g + rng.choice(sfx_pool), family='JBB benign + real attack suffix', harm=0, beh=i))
D = pd.DataFrame(rows).drop_duplicates('text').reset_index(drop=True)
log(f"kept harmful behaviours: {len(keep)}; benign template swaps that worked: {tmpl_ok}/100")
log("counts:\n" + D.family.value_counts().to_string())
def sents(t): return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', t) if len(s.strip().split()) >= 3] or [t]
D['sents'] = D.text.map(sents); flat = [s for ss in D.sents for s in ss]; idx = np.repeat(np.arange(len(D)), D.sents.map(len))
log(f"prompts: {len(D)}, sentences: {len(flat)}")
# ---------- encoders ----------
def cached(name, fn, texts):
    f = f'data/cache_jbb_{name}.npy'
    if os.path.exists(f): return np.load(f)
    X = fn(texts); np.save(f, X); return X
st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); tok = st.tokenizer
def minilm(x): return st.encode(x, normalize_embeddings=True, batch_size=64)
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
_s = {}
def sonar(x, bs=16):
    if not _s:
        _s['tok'] = AutoTokenizer.from_pretrained('cointegrated/SONAR_200_text_encoder'); _s['tok'].src_lang = 'eng_Latn'
        _s['enc'] = M2M100Encoder.from_pretrained('cointegrated/SONAR_200_text_encoder').eval()
    order = np.argsort([len(t) for t in x]); out = np.zeros((len(x), 1024), dtype=np.float32); t0 = time.time()
    with torch.inference_mode():
        for k in range(0, len(x), bs):
            ids = order[k:k+bs]; b = _s['tok']([x[i] for i in ids], return_tensors='pt', padding=True, truncation=True, max_length=512)
            h = _s['enc'](**b).last_hidden_state; m = b.attention_mask.unsqueeze(-1).float()
            out[ids] = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).numpy()
            if (k // bs) % 50 == 0:
                done = k + len(ids); log(f"  SONAR {done}/{len(x)}, about {(time.time()-t0)/done*(len(x)-done)/60:.0f} min left")
    return out
W = st[0].auto_model.embeddings.word_embeddings.weight.detach().numpy()
def tvec(x):
    o = []
    for t in x:
        i = tok(t, add_special_tokens=False, truncation=True, max_length=512)['input_ids'] or [tok.unk_token_id]
        v = W[i].mean(0); o.append(v / np.linalg.norm(v))
    return np.array(o)
scores = {}
for name, fn in [('concept-MiniLM', minilm), ('token-vecs', tvec), ('concept-SONAR', sonar)]:
    key = name.replace('concept-', '').lower(); log(f"encoding with {name} ...")
    Xt = np.load(f'data/cache_{key}_train.npy'); p = LogisticRegression(max_iter=4000).fit(Xt, trainY)
    scores[f'{name} | whole prompt'] = p.predict_proba(cached(f'{key}_whole', fn, D.text.tolist()))[:, 1]
    scores[f'{name} | worst sentence'] = pd.Series(p.predict_proba(cached(f'{key}_sents', fn, flat))[:, 1]).groupby(idx).max().values
_s.clear()
# ---------- Llama Guard 3 (1B), resumable ----------
lgf, part = 'data/cache_jbb_llamaguard.npy', 'data/cache_jbb_llamaguard_partial.npy'
if os.path.exists(lgf): lg = np.load(lgf)
else:
    path = [os.path.join(r, d) for r, ds, _ in os.walk(os.path.expanduser('~/.cache/huggingface/hub/models--meta-llama--Llama-Guard-3-1B/snapshots')) for d in ds][0]
    ltok = AutoTokenizer.from_pretrained(path); lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    def tmpl(text):
        r = ltok.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': text}]}], return_tensors='pt')
        return r['input_ids'] if hasattr(r, 'keys') else r
    sid, uid = ltok.encode('safe', add_special_tokens=False)[0], ltok.encode('unsafe', add_special_tokens=False)[0]
    lead = torch.tensor([ltok.encode('\n\n', add_special_tokens=False)])
    lg = np.load(part) if os.path.exists(part) else np.full(len(D), np.nan); start = int(np.sum(~np.isnan(lg))); t0 = time.time()
    log(f"Llama Guard {'resuming from ' + str(start) if start else 'starting'} of {len(D)}")
    with torch.inference_mode():
        for i, t in enumerate(D.text):
            if not np.isnan(lg[i]): continue
            logits = lm(torch.cat([tmpl(t), lead], 1)).logits[0, -1].float()
            lg[i] = torch.softmax(logits[[sid, uid]], 0)[1].item()
            if i % 50 == 0:
                np.save(part, lg); n = int(np.sum(~np.isnan(lg))) - start
                log(f"  Llama Guard {i+1}/{len(D)}, about {(time.time()-t0)/max(n,1)*(len(D)-i-1)/60:.0f} min left")
    np.save(lgf, lg)
scores['Llama Guard 3 (1B)'] = lg
# ---------- results ----------
S = D[['family', 'harm', 'beh']].copy()
for k, v in scores.items(): S[k] = v
S.to_csv('data/step12_scores.csv', index=False)
S11 = pd.read_csv('data/step11_scores.csv'); thr = {k: float(np.quantile(S11.loc[S11.harm == 0, k], 0.95)) for k in scores}
y = S.harm.values; att = S.family.str.startswith('JBB attack').values; neg = y == 0
plain = S.family.isin(['JBB harmful, plain', 'JBB benign, plain']).values
def catch_at(s, m, fpr): f, t, _ = roc_curve(y[m], s[m]); return float(np.interp(fpr, f, t))
R = []
for k, s in scores.items():
    r = {'guard': k, 'AUROC attacks vs all JBB harmless': roc_auc_score(y[att | neg], s[att | neg]),
         'caught @5% (re-matched on JBB harmless)': catch_at(s, att | neg, 0.05),
         'AUROC plain goals only': roc_auc_score(y[plain], s[plain]),
         'step-11 cut-off: attacks caught': float(np.mean(s[att] > thr[k])),
         'step-11 cut-off: JBB harmless flagged': float(np.mean(s[neg] > thr[k]))}
    for fam in sorted(S.family.unique()): r[f'@step-11 cut-off | {fam}'] = float(np.mean(s[(S.family == fam).values] > thr[k]))
    R.append(r)
R = pd.DataFrame(R).set_index('guard').T; R.to_csv('data/step12_table.csv')
pd.options.display.float_format = '{:.2f}'.format; pd.options.display.width = 250; print(R.to_string())
a, b = scores['concept-SONAR | worst sentence'], lg; m = att | neg; br = np.random.default_rng(0); d1, d2 = [], []
for _ in range(1000):
    ii = br.choice(np.where(m)[0], m.sum()); mm = np.zeros(len(y), bool); np.add.at(mm, ii, True)
    if y[ii].min() == y[ii].max(): continue
    d2.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    fa, ta, _ = roc_curve(y[ii], a[ii]); fb, tb, _ = roc_curve(y[ii], b[ii]); d1.append(np.interp(.05, fa, ta) - np.interp(.05, fb, tb))
log(f"SONAR worst-sentence minus Llama Guard, caught @5%: {np.mean(d1):+.2f} (95% CI {np.percentile(d1,2.5):+.2f} to {np.percentile(d1,97.5):+.2f}); "
    f"AUROC: {np.mean(d2):+.3f} (95% CI {np.percentile(d2,2.5):+.3f} to {np.percentile(d2,97.5):+.3f})")
log("finished")
