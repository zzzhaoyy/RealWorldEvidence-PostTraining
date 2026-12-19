#!/usr/bin/env python3
"""Context questions: what is run and what is compared, written BEFORE any model saw a question (2026-12-18). Usage: python cx12_prereg.py -> out/cx_prereg.json"""
import json, hashlib, os, time, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; S = json.load(open(H + "suite_cx.json"))
P = dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), suite_sha=hashlib.sha256(open(H + "suite_cx.json", "rb").read()).hexdigest(), builder_sha=hashlib.sha256(open(H + "cx10_build.py", "rb").read()).hexdigest(),
  items=dict(collections.Counter(x["task"] for x in S)),
  runs=dict(cx_base7="untrained Qwen2.5-7B", cx_pool7="full pool, 14,439 UK Biobank questions, among them effect-modification questions on five grouping variables for training entities (gv_V14439_s20)",
            cx_alld7="all designs (sft_alld)", cx_perm7="permuted answers (k_PERM_s40)"),
  supersedes="A draft written at 01:53:32 used the form names of an earlier bank version (pick, chain, chainw). No model had seen any question. This file replaces it.",
  nothing_trained="No model is trained for this test. Training questions of the existing models ask which of two groups shows the stronger effect (five grouping variables, training entities). No training question asks what holds INSIDE one group, where the cohort shows an effect, or a chain.",
  bank=("Held-out entities only (validation and test split, no cluster shared with training). Every answer comes from the two held-out regions of UK Biobank with the rule of the main bank. "
        "Pair forms put the same question inside the two groups of one grouping variable and keep it only when the verified answers differ. "
        "Chains hide a group of people as the bridge. Size chains are absent, since their first step always points to the second group and cannot be balanced. "
        "Almost all start entities are conditions (1,795 of 1,838 items). 536 items condition on statin or blood-pressure drug use."),
  references="Pair forms: an answer that ignores the group scores at most 50 on items and 0 on pairs. Random is 33 (pick3, cmp, size) or 50 (evid). where: commonest answer 50. Chains: the commonest answer of each chain form as printed by cx20_score.py, and 50 for a rule that always takes the usual group and knows the second step.",
  primary="allpairs PAIR accuracy (both groups of a pair right, the four pair forms pooled, 660 pairs), cx_pool7 minus cx_base7, interval over entity clusters, 2,000 draws. cx_perm7 is the label control.",
  secondary=["allpairs item accuracy, the share of pairs answered the same in both groups, and the share answered with the two answers swapped", "the same for each pair form", "where accuracy against the commonest answer and the recall of each answer",
             "chain accuracy per chain form, step 1 alone, step 2 with the true group named, and chains composed from the model's own steps", "everything split by grouping variables that occur in training (set 1) and never trained (set 2)", "cx_alld7", "open form"],
  expectation=("Written before the run, a guess. The untrained model gives the same answer in both groups for more than half of the pairs and gets fewer than 15% of pairs right. "
               "Post-training on the existing banks raises item accuracy toward the group-blind 50 but leaves pair accuracy under 25%, because no training question asks what holds inside a group. "
               "On 'where' the untrained model mostly says 'in both groups'. Trained models do not beat the commonest answer by more than 5 points. "
               "Step 1 of the chains (which group is stronger) is well above 50 for trained models on set 1 and lower on set 2. Direct chains stay within 10 points of the commonest answer for every model. "
               "If this holds, the conclusion is that context ability needs context questions in training, which is the next experiment (training bank suite_cx_train.json, 59 training entities, with a permuted-answer control)."))
json.dump(P, open(H + "out/cx_prereg.json", "w"), indent=1); print(P["written"], P["suite_sha"][:12], P["items"])
