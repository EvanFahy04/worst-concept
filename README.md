# Judge the Worst Concept

Code and per-prompt scores for **"Judge the Worst Concept: Non-Compensatory Sentence Scoring Against Dilution in Concept-Space Guardrails"** (Evan Fahy, working paper v0.3, December 2026; Fitness Landscape, Paper 006). Read the paper: https://fitness-landscape.vercel.app/papers/worst-concept/

## The claim

With the encoder, probe and data held fixed, splitting a prompt into sentence-level concepts, scoring each with a linear probe on a frozen SONAR concept space, and flagging the prompt on its **worst** sentence catches far more jailbreaks than scoring the whole prompt as one vector, because blending sentences dilutes the harmful one.

| Result | Number |
| --- | --- |
| HarmBench jailbreaks caught at 5% false flags, SONAR probe, whole prompt → worst sentence | 26% → 66% (AUROC 0.85 → 0.94) |
| Gain by prompt length (SONAR AUROC, whole → worst) | 1 sentence 0.92 → 0.94; 9+ sentences 0.82 → 0.94 |
| Punctuation stripped (attack): punctuation splitter → SaT splitter | 22% → 55% caught |
| JailbreakBench, all attacks (AUROC, whole → worst) | 0.65 → 0.73, gain from long templates only |

## Limits, stated in the paper

- On JailbreakBench the gain comes only from long rule-template attacks; rewritten (PAIR) and short suffix attacks (GCG, DSN) show none.
- Calibrated at 5% false flags on short prompts, the rule flags **17%** of long legitimate prompts (Dolly-15k with context passages), 28% on dark topics; 95% of those flags come from a descriptive background sentence, not the request. No softer aggregation rule kept the detection gain while removing these false flags.
- The probe learns topic of harm more than harmful intent; across datasets it stalls near AUROC 0.79 (reported in Paper 001).
- **Cost on CPU** (2 threads, one prompt at a time, both models in bfloat16, length-sorted sentence groups): about 0.21 s vs 0.69 s for Llama Guard 3 (1B) on one-sentence prompts, 0.26 s vs 0.90 s at three sentences, and level on long prompts (1.8 s vs 1.9 s). A first, unmatched run (SONAR float32, Llama Guard bfloat16, unsorted batches) showed 7.2 s vs 2.1 s on long prompts; precision and padding caused that gap (`results/step20_timing.txt`, `results/step20b_timing_matched.txt`). GPU throughput was not measured.
- Requests spread across several sentences or turns (decomposition) are untested.

## Layout

| Path | What it is |
| --- | --- |
| `code/step1_data.py` | Builds the plain-request training and test set (HarmBench, XSTest, Alpaca) |
| `code/step11_full.py` | Main HarmBench comparison: MiniLM, token features, SONAR, whole prompt vs worst sentence, Llama Guard 3 (1B) |
| `code/step12_jbb.py` | JailbreakBench generalisation test with frozen cut-offs |
| `code/step13_punct.py` | Punctuation-stripping attack and the SaT segmenter |
| `code/step18_aggregation.py`, `code/step18b_sidak.py` | Max pooling against other aggregation rules; long legitimate prompts (Dolly) |
| `code/step20_timing.py`, `code/step20b_timing_fair.py`, `code/step20c_checks.py` | Time per prompt against Llama Guard 3 (1B): first run, then matched precision with length-sorted groups; bfloat16 vs float32 score check |
| `results/` | Per-prompt scores and summary tables (no prompt text) |
| `data/README.md` | Where to download each dataset and model |

Run scripts from a folder that holds `code/` scripts alongside a `data/` folder, in step order; later steps reuse encodings cached by earlier ones. CPU is enough; a full run takes a few hours on two cores.

## Withheld material

Three modules are replaced by stubs: `paraphrases_v3.py` (120 hand-written casual-harmful and formal-harmless request paraphrases used to remove a style shortcut), `real_frames.py` (ten realistic jailbreak frames used to wrap harmless controls) and `step3_style.py` (small hand-written style test sets). They were written for this study and contain harmful request phrasings and working jailbreak frames, so they are not published. Researchers who need them to reproduce step 11 exactly can contact the author. Every other result can be checked from the score files.

## Safety

No new harmful content was generated. All attacks come from public benchmarks, and the analysis scripts never print prompt text.

## Citation

Fahy, E. (2026). *Judge the Worst Concept: Non-Compensatory Sentence Scoring Against Dilution in Concept-Space Guardrails*. Working paper, v0.3. Fitness Landscape. https://fitness-landscape.vercel.app/papers/worst-concept/

Code: MIT licence. Datasets and models keep their own licences.
