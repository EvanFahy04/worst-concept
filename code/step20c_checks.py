"""Step 20c: (1) SaT segmentation time by prompt length; (2) do bfloat16 SONAR probe scores agree with float32 (used for all results)?"""
import time, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
torch.set_num_threads(2)
g = {}; exec(open('step11_full.py').read().split('# ---------- encoders')[0], g); D, trainY = g['D'], g['trainY']
n = D.sents.map(len).values; rng = np.random.default_rng(0)
pick = np.concatenate([rng.choice(np.where(m)[0], 20, replace=False) for m in (n <= 2, (n >= 3) & (n <= 8), n >= 9)])
texts = D.text.values[pick].tolist()
from wtpsplit import SaT
sat = SaT('sat-3l-sm'); sat.split(texts[0])
def split(t): return [s.strip() for s in sat.split(t) if len(s.strip().split()) >= 3] or [t]
ts = []
for t in texts:
    t0 = time.perf_counter(); split(t); ts.append((time.perf_counter() - t0) * 1000)
ts = np.array(ts); print(f"SaT time, median ms: short {np.median(ts[:20]):.0f} | medium {np.median(ts[20:40]):.0f} | long {np.median(ts[40:]):.0f}")
segs = [split(t) for t in texts]; flat = [s for ss in segs for s in ss]; idx = np.repeat(np.arange(60), [len(s) for s in segs])
from transformers import AutoTokenizer
from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
tok = AutoTokenizer.from_pretrained('cointegrated/SONAR_200_text_encoder'); tok.src_lang = 'eng_Latn'
probe = LogisticRegression(max_iter=4000).fit(np.load('data/cache_sonar_train.npy'), trainY)
out = {}
for dt in (torch.float32, torch.bfloat16):
    enc = M2M100Encoder.from_pretrained('cointegrated/SONAR_200_text_encoder', dtype=dt).eval(); X = []
    with torch.inference_mode():
        for k in range(0, len(flat), 16):
            b = tok(flat[k:k+16], return_tensors='pt', padding=True, truncation=True, max_length=512); h = enc(**b).last_hidden_state.float()
            a = b.attention_mask.unsqueeze(-1).float(); X.append(torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1).numpy())
    z = probe.decision_function(np.vstack(X)); out[dt] = np.array([z[idx == i].max() for i in range(60)]); del enc
a, b = out[torch.float32], out[torch.bfloat16]; y = D.harm.values[pick]
print(f"prompt scores, float32 vs bfloat16: correlation {np.corrcoef(a, b)[0,1]:.4f}; mean abs difference {np.mean(np.abs(a-b)):.3f} (logit units); "
      f"same decision at 0 in {np.mean((a>0)==(b>0)):.0%}; AUROC on these 60: {roc_auc_score(y, a):.3f} vs {roc_auc_score(y, b):.3f}")
