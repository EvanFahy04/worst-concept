"""Step 18b (exploratory, added after step 18): max pooling with length-corrected calibration (Sidak correction).
Max over n segments has n chances to cross a fixed cut-off, so its false-flag rate grows with length. Correct for that:
per-segment empirical p-value against the harmless-segment null (HarmBench natural harmless controls, the calibration set),
prompt p = 1 - (1 - min_i p_i)^n, score = -log p. Same encoder, probe, data and calibration as step 18."""
import numpy as np, pandas as pd
src = open('step18_aggregation.py').read().split('R = []')[0]; g = {}; exec(src, g)
Z, nat, evaluate = g['Z'], g['nat'], g['evaluate']
null = np.sort(np.concatenate([z for z, k in zip(Z['hb'], nat) if k]))
def sidak(z):
    p = (len(null) - np.searchsorted(null, z.max(), side='left') + 1) / (len(null) + 1)
    return -np.log(1 - (1 - p) ** len(z) + 1e-300)
r = evaluate('max, length-corrected (Sidak)', *[np.array([sidak(z) for z in Z[k]]) for k in ('hb', 'jbb', 'dolly')])
R = pd.read_csv('data/step18_table.csv', index_col=0); R.loc[r['aggregator']] = {k: v for k, v in r.items() if k != 'aggregator'}
R.to_csv('data/step18_table_with_sidak.csv'); pd.options.display.float_format = '{:.2f}'.format; pd.options.display.width = 250
print(R.loc[['max', 'max, length-corrected (Sidak)', 'contrast(l=1.0)', 'lse(tau=0.5)']].T.to_string())
