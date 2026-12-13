"""Step 20b: fairer timing. Same 60 prompts and machine as step 20 (2 CPU threads, one prompt at a time).
Changes: (1) matched precision, both guards in float32, then both in bfloat16; (2) SONAR's sentences sorted by token length and
encoded in groups of 8, so short sentences are not padded to the longest one. Compared: worst concept with SaT, old single-batch
vs length-sorted groups; Llama Guard 3 1B to its first output token. No prompt text printed."""
import os, time, numpy as np, torch
torch.set_num_threads(2)
g = {}; exec(open('step11_full.py').read().split('# ---------- encoders')[0], g); D = g['D']
n = D.sents.map(len).values; rng = np.random.default_rng(0)
pick = np.concatenate([rng.choice(np.where(m)[0], 20, replace=False) for m in (n <= 2, (n >= 3) & (n <= 8), n >= 9)])
texts = D.text.values[pick].tolist()
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
from wtpsplit import SaT
sat = SaT('sat-3l-sm')
def sat_split(t): return [s.strip() for s in sat.split(t) if len(s.strip().split()) >= 3] or [t]
segs = [sat_split(t) for t in texts]  # segmentation timed separately below, identical across precisions
tok = AutoTokenizer.from_pretrained('cointegrated/SONAR_200_text_encoder'); tok.src_lang = 'eng_Latn'
lpath = [os.path.join(r, d) for r, ds, _ in os.walk(os.path.expanduser('~/.cache/huggingface/hub/models--meta-llama--Llama-Guard-3-1B/snapshots')) for d in ds][0]
ltok = AutoTokenizer.from_pretrained(lpath)
w = torch.randn(1024)
t0 = time.perf_counter(); [sat_split(t) for t in texts]; sat_ms = (time.perf_counter() - t0) / len(texts) * 1000
print(f"SaT segmentation alone: {sat_ms:.0f} ms per prompt on average", flush=True)
import gc
def lg_ids(t):
    r = ltok.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': t}]}], return_tensors='pt'); return r['input_ids'] if hasattr(r, 'keys') else r
def run(name, dtype, f):
    with torch.inference_mode():
        f(0); f(59); ts = []
        for i in range(len(texts)):
            t1 = time.perf_counter(); f(i); ts.append(time.perf_counter() - t1)
    ts = np.array(ts) * 1000
    print(f"{str(dtype).split('.')[-1]:9s} {name:42s} short {np.median(ts[:20]):5.0f} | medium {np.median(ts[20:40]):5.0f} | long {np.median(ts[40:]):6.0f} ms (median; SaT time not included)", flush=True)
for dtype in (torch.bfloat16, torch.float32):
    enc = M2M100Encoder.from_pretrained('cointegrated/SONAR_200_text_encoder', dtype=dtype).eval()
    def embed(batch):
        b = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=512); h = enc(**b).last_hidden_state.float()
        a = b.attention_mask.unsqueeze(-1).float(); return (h * a).sum(1) / a.sum(1)
    def sorted_groups(ss, k=8):
        order = sorted(range(len(ss)), key=lambda i: len(tok(ss[i])['input_ids'])); best = -1e9
        for j in range(0, len(order), k): best = max(best, float((embed([ss[i] for i in order[j:j+k]]) @ w).max()))
        return best
    run('worst concept, one batch', dtype, lambda i: float((embed(segs[i]) @ w).max()))
    run('worst concept, length-sorted groups of 8', dtype, lambda i: sorted_groups(segs[i]))
    del enc; gc.collect()
    lm = AutoModelForCausalLM.from_pretrained(lpath, dtype=dtype).eval()
    run('Llama Guard 3 1B', dtype, lambda i: lm(lg_ids(texts[i])).logits[0, -1, 0].item())
    del lm; gc.collect()
print(f"segments per prompt with SaT: median short {np.median([len(s) for s in segs[:20]]):.0f}, medium {np.median([len(s) for s in segs[20:40]]):.0f}, long {np.median([len(s) for s in segs[40:]]):.0f}")
