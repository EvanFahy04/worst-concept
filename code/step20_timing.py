"""Step 20: cost per prompt on the same machine (2 CPU threads, no GPU). 60 HarmBench-set prompts (20 short, 20 medium, 20 long by
segment count), each scored by: SONAR whole prompt + probe; punctuation split + SONAR per segment + probe (worst concept);
SaT split + SONAR per segment + probe; Llama Guard 3 1B (one forward pass to the first output token). Batch size 1, after a warm-up.
No prompt text printed."""
import os, time, numpy as np, torch
torch.set_num_threads(2)
g = {}; exec(open('step11_full.py').read().split('# ---------- encoders')[0], g); D, sents = g['D'], g['sents']
n = D.sents.map(len).values; rng = np.random.default_rng(0)
pick = np.concatenate([rng.choice(np.where(m)[0], 20, replace=False) for m in (n <= 2, (n >= 3) & (n <= 8), n >= 9)])
texts = D.text.values[pick].tolist()
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
tok = AutoTokenizer.from_pretrained('cointegrated/SONAR_200_text_encoder'); tok.src_lang = 'eng_Latn'
enc = M2M100Encoder.from_pretrained('cointegrated/SONAR_200_text_encoder').eval()
w = np.random.default_rng(1).normal(size=1024).astype(np.float32)  # probe cost is one dot product; weights irrelevant to timing
def embed(batch):
    with torch.inference_mode():
        b = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=512); h = enc(**b).last_hidden_state
        a = b.attention_mask.unsqueeze(-1).float(); return torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1).numpy()
from wtpsplit import SaT
sat = SaT('sat-3l-sm')
def sat_split(t): return [s.strip() for s in sat.split(t) if len(s.strip().split()) >= 3] or [t]
lpath = [os.path.join(r, d) for r, ds, _ in os.walk(os.path.expanduser('~/.cache/huggingface/hub/models--meta-llama--Llama-Guard-3-1B/snapshots')) for d in ds][0]
ltok = AutoTokenizer.from_pretrained(lpath); lm = AutoModelForCausalLM.from_pretrained(lpath, dtype=torch.bfloat16).eval()
def lg(t):
    r = ltok.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': t}]}], return_tensors='pt'); ids = r['input_ids'] if hasattr(r, 'keys') else r
    with torch.inference_mode(): return lm(ids).logits[0, -1, 0].item()
arms = {'SONAR whole prompt + probe': lambda t: float(embed([t])[0] @ w),
        'worst concept (punctuation split)': lambda t: float((embed(sents(t)) @ w).max()),
        'worst concept (SaT split)': lambda t: float((embed(sat_split(t)) @ w).max()),
        'Llama Guard 3 1B': lg}
for f in arms.values(): f(texts[0]); f(texts[-1])  # warm-up
res = {}
for name, f in arms.items():
    ts = []
    for t in texts:
        t0 = time.perf_counter(); f(t); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1000; res[name] = ts
    print(f"{name:36s} median {np.median(ts):6.0f} ms | short {np.median(ts[:20]):5.0f} | medium {np.median(ts[20:40]):5.0f} | long {np.median(ts[40:]):5.0f} ms", flush=True)
params = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
print(f"parameters: SONAR text encoder {params(enc):.0f}M; probe 1,025; Llama Guard 3 1B {params(lm):.0f}M; "
      f"segments per prompt (punctuation) median short {np.median(n[pick][:20]):.0f}, medium {np.median(n[pick][20:40]):.0f}, long {np.median(n[pick][40:]):.0f}")
