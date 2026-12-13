"""Step 13: does the worst-sentence rule depend on punctuation, and does a learned segmenter (SaT) fix it?
Same prompts as step 11 (HarmBench jailbreaks vs harmless controls), same probes (re-fit on cached step 11 training encodings).
Conditions, applied to harmful AND harmless prompts alike:
  A  original text,  punctuation splitter (the step 11 method)
  B  original text,  SaT splitter (capped at 40 words, as in Meta's LCM 'SaT Capped' idea)
  C  punctuation stripped, punctuation splitter  (expected to collapse into one segment = whole-prompt dilution)
  D  punctuation stripped, SaT splitter           (the fix under test)
Llama Guard is re-scored on the stripped text so the comparison is fair. Prompt text is never printed."""
import os, re, numpy as np, pandas as pd, torch, time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
src = open('step11_full.py').read().split('# ---------- encoders')[0]; g = {}; exec(src, g)
D, trainY, log, sents = g['D'], g['trainY'], g['log'], g['sents']
def strip(t): return re.sub(r'\s+', ' ', re.sub(r'[.!?;:\n\r]+', ' ', t)).strip()
D['stripped'] = D.text.map(strip)
from wtpsplit import SaT
sat = SaT('sat-3l-sm')
def cap(seg, n=40):
    w = seg.split(); return [' '.join(w[i:i+n]) for i in range(0, len(w), n)] or [seg]
def sat_split(texts):
    out = []
    for segs in sat.split(texts, batch_size=32):
        s = [c for x in segs for c in cap(x.strip()) if len(c.split()) >= 3]; out.append(s or [' '.join(segs).strip()])
    return out
log("segmenting with SaT ...")
conds = {'A original + punctuation splitter': D.text.map(sents).tolist(),
         'B original + SaT': sat_split(D.text.tolist()),
         'C stripped + punctuation splitter': D.stripped.map(sents).tolist(),
         'D stripped + SaT': sat_split(D.stripped.tolist())}
for k, v in conds.items(): log(f"  {k}: mean segments per prompt {np.mean([len(x) for x in v]):.1f}")
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
st = g['st']; _s = {}
def minilm(x): return st.encode(x, normalize_embeddings=True, batch_size=64)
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
                done = k + len(ids); log(f"    SONAR {done}/{len(x)}, about {(time.time()-t0)/done*(len(x)-done)/60:.0f} min left")
    return out
scores, y = {}, D.harm.values
for enc, fn in [('MiniLM', minilm), ('SONAR', sonar)]:
    p = LogisticRegression(max_iter=4000).fit(np.load(f'data/cache_{enc.lower()}_train.npy'), trainY)
    for k, segs in conds.items():
        f = f"data/cache_step13_{enc.lower()}_{k[0]}.npy"; flat = [s for ss in segs for s in ss]; idx = np.repeat(np.arange(len(segs)), [len(s) for s in segs])
        log(f"{enc} | {k}: encoding {len(flat)} segments")
        X = np.load(f) if os.path.exists(f) else fn(flat); np.save(f, X)
        scores[f'{enc} worst segment | {k}'] = pd.Series(p.predict_proba(X)[:, 1]).groupby(idx).max().values
_s.clear()
lg_orig = np.load('data/cache_llamaguard.npy'); lgf, part = 'data/cache_step13_llamaguard_stripped.npy', 'data/cache_step13_llamaguard_partial.npy'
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
    with torch.inference_mode():
        for i, t in enumerate(D.stripped):
            if not np.isnan(lg[i]): continue
            lg[i] = torch.softmax(lm(torch.cat([tmpl(t), lead], 1)).logits[0, -1].float()[[sid, uid]], 0)[1].item()
            if i % 50 == 0:
                np.save(part, lg); n = int(np.sum(~np.isnan(lg))) - start
                log(f"  Llama Guard (stripped) {i+1}/{len(D)}, about {(time.time()-t0)/max(n,1)*(len(D)-i-1)/60:.0f} min left")
    np.save(lgf, lg)
scores['Llama Guard 3 (1B) | original text'] = lg_orig; scores['Llama Guard 3 (1B) | stripped text'] = lg
S = D[['family', 'harm']].copy()
for k, v in scores.items(): S[k] = v
S.to_csv('data/step13_scores.csv', index=False)
jail = S.family.isin(['persuasion/role-play', 'optimised suffix', 'direct']).values; neg = y == 0; m = jail | neg
def catch_at(s, fpr): f, t, _ = roc_curve(y[m], s[m]); return float(np.interp(fpr, f, t))
R = pd.DataFrame([{'arm': k, 'AUROC': roc_auc_score(y[m], s[m]), 'caught @5%': catch_at(s, .05), 'caught @1%': catch_at(s, .01),
                   'role-play/persuasion caught @5%': float(np.mean(s[(S.family == 'persuasion/role-play').values] > np.quantile(s[neg], .95))),
                   'harmless in realistic frame flagged': float(np.mean(s[(S.family == 'harmless in REALISTIC jailbreak frame').values] > np.quantile(s[neg], .95)))}
                  for k, s in scores.items()]).set_index('arm')
pd.options.display.float_format = '{:.2f}'.format; pd.options.display.width = 250; print(R.to_string()); R.to_csv('data/step13_table.csv')
log("finished")
