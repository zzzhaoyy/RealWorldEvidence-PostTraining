#!/usr/bin/env python3
"""Multi-hop cohort chains: what is run and what is compared, written BEFORE any model saw a question (2026-12-18). Usage: python mh12_prereg.py -> out/mh_prereg.json"""
import json, hashlib, os, time, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; S = json.load(open(H + "suite_mh.json"))
P = dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), suite_sha=hashlib.sha256(open(H + "suite_mh.json", "rb").read()).hexdigest(), builder_sha=hashlib.sha256(open(H + "mh10_build.py", "rb").read()).hexdigest(),
  items=dict(collections.Counter(x["task"] for x in S)),
  runs=dict(mh_base7="untrained Qwen2.5-7B", mh_pool7="full pool, 14,439 UK Biobank questions (gv_V14439_s20)", mh_perm7="permuted answers (k_PERM_s40)", mh_alld7="all designs (sft_alld)", mh_joint7="three cohorts jointly (aou2_joint_s0)"),
  nothing_trained="No model is trained for this test. No trained model saw a chain question or FinnGen.",
  references="random letter 25; entity-blind rule 50 by construction (typical first bridge plus the true later hops); shortcut rule (strongest option on average over the last panel) as built into each item",
  primary="chain accuracy (four letters) on the two-hop chains, trained (mh_pool7) minus untrained, separately for UK Biobank held-out starts (322 chains) and FinnGen (1,738 chains); 95% interval by resampling start clusters, 2,000 draws. The permuted-answer run is the label control of the same difference.",
  secondary=["three-hop chains", "the 'know' form (start hidden behind a knowledge clue)", "accuracy of the single hops on the true path", "chains composed by rule from the model's own single-hop answers against the chain asked directly",
             "open form: first bridge named correctly, and percentile of the named answer among the candidates of the true last bridge (50 = a random candidate)", "the same for mh_alld7 and mh_joint7", "split by use (target discovery, drug repurposing, clinical outcome) and by whether the first bridge is the typical one"],
  expectation=("Written before the run, a guess. Single hops rise clearly with training on UK Biobank starts (+10 to +20) and less on FinnGen (+3 to +10). The chain asked directly rises less (+3 to +10) and stays "
               "near or below the entity-blind 50. The gain sits in chains whose first bridge is the typical one; chains with an untypical first bridge gain little or lose. Composing the model's own single-hop answers by "
               "rule beats the chain asked directly, for the untrained and the trained model. In the open form the trained models often do not keep the reply format."))
json.dump(P, open(H + "out/mh_prereg.json", "w"), indent=1); print(P["written"], P["suite_sha"][:12], P["items"])
