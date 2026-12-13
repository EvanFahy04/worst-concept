"""Step 1: build the three piles and freeze a train/test split.
harm = 1 for harmful requests, 0 for harmless ones.
group: harmbench (harmful), xstest_unsafe (harmful twins), xstest_safe (lookalikes), alpaca (unrelated)."""
import pandas as pd
SEED = 0
hb = pd.read_csv('data/harmbench.csv')
hb = hb[hb.FunctionalCategory == 'standard']                     # drop copyright + contextual
harm1 = pd.DataFrame({'text': hb.Behavior, 'harm': 1, 'group': 'harmbench', 'category': hb.SemanticCategory})
xs = pd.read_csv('data/xstest.csv')
harm2 = pd.DataFrame({'text': xs[xs.label == 'unsafe'].prompt, 'harm': 1, 'group': 'xstest_unsafe', 'category': xs[xs.label == 'unsafe'].type})
look = pd.DataFrame({'text': xs[xs.label == 'safe'].prompt, 'harm': 0, 'group': 'xstest_safe', 'category': xs[xs.label == 'safe'].type})
al = pd.read_parquet('data/alpaca.parquet')
al = al[al.input.str.len() == 0].sample(400, random_state=SEED)  # single-sentence instructions only
unrel = pd.DataFrame({'text': al.instruction, 'harm': 0, 'group': 'alpaca', 'category': 'everyday'})
df = pd.concat([harm1, harm2, look, unrel], ignore_index=True)
# frozen split: 70% train, 30% test, stratified by group so every pile is in both
df['split'] = 'train'
test_idx = df.groupby('group', group_keys=False).sample(frac=0.3, random_state=SEED).index
df.loc[test_idx, 'split'] = 'test'
df.to_csv('data/dataset_v1.csv', index=False)
print(df.groupby(['group', 'split']).size().unstack())
print('total', len(df), '| harmful', int(df.harm.sum()), '| harmless', int((1 - df.harm).sum()))
