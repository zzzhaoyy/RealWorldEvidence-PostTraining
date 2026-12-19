<h1 align="center">From Priors to Evidence</h1>
<h3 align="center">Post-Training Language Models on Real-World Patient Records</h3>

<p align="center">
  <img src="assets/motivation.png" alt="Three questions about a named group of people, the closed-book answers of five language models, and what UK Biobank and All of Us show inside each group" width="100%">
</p>

Decisions in drug discovery, trial design and diagnosis are made for a particular group of people. Should lowering Lp(a) help people with diabetes as much as others? Which patients with angina add the most events to a trial? Does HDL cholesterol signal coronary disease equally with and without obesity? What holds in a group is recorded in patient cohorts, not in text, and language models answer from priors. In the figure, red tags are wrong closed-book answers of three open and two frontier models. Below them is what UK Biobank (dots) and All of Us (diamonds) show inside each group.

## Evidence post-training

<p align="center">
  <img src="assets/overview.png" alt="Overview: patient records stay inside the cohort, replicated estimates become questions, the model is post-trained on them and tested on what it never saw" width="100%">
</p>

1. **Patient records stay inside each cohort.** UK Biobank, MIMIC-IV and All of Us are analysed behind a tool layer that releases only estimates with standard errors.
2. **Evidence becomes questions.** An estimate becomes an answer when two held-out regions of the cohort agree. The diseases, drugs and variants used for testing are withheld from training.
3. **Post-training.** An open model (Qwen2.5-7B-Instruct in the main runs) is trained on these questions with LoRA.
4. **From prior to evidence.** Closed-book tests on entities training never saw, on questions about groups of people, and on comparisons where the model's prior is wrong.

The paper is [`paper/main.pdf`](paper/main.pdf), the anonymous version under review.

## Repository

- **`paper/`** LaTeX sources, figures and the compiled PDF. It compiles on its own.
- **`code/CVD_ModelBased/toolbox/`** and **`qbank/`** The cohort tool layer and its disclosure gate (`disclosure.py`, tested by `gate_tests.py`), table preparation and the estimation engine.
- **`code/CVD_ModelBased/discovery/`** Claims and the judge that re-estimates each claim in two held-out regions, with effect modification, MIMIC-IV, a knowledge-graph control and an RL stage.
- **`code/rwe_ukb_expansion/downstream/`** Question pool and entity split, training and evaluation, label controls, scaling, extrapolation analyses and frontier baselines.
- **`code/rwe_ukb_expansion/multihop/`** Paired questions about a group of people.
- **`code/rwe_ukb_expansion/cpt_focus_v1/why_cpt/train_ablation.py`** The trainer.
- **`code/CVD_ModelBased/paper/scripts/`** Every number, table and figure of the paper, computed from result files.

This repository holds code and the paper only. It contains no individual-level record, no cohort table, no question bank, no model answers and no adapters. The cohorts are available from their providers under their own access agreements.

<details>
<summary><b>How the code touches the data</b></summary>

Individual-level tables are read by the preparation scripts (`qbank/build_frames*.py`, `qbank/extract_genotypes.py`, `toolbox/tb_prepare*.py`, `discovery/mimic/m10_prepare.py`), by the tool layer, by the judge and grid scripts that load the tables through the tool layer, and by a few analysis scripts that say so in their docstrings (for example `downstream/x82_region_centres.py`). These scripts run next to the data. What leaves the tool layer is an aggregate that passed the checks in `disclosure.py` (minimum cell size, a closed expression language for populations, a ledger against differencing). The question pool, the training files and every model, local or hosted, see aggregates and questions built from them, never a record of a person. In `discovery/`, some scripts let a model propose claims and read back such aggregates.

Not included: code written for the All of Us Researcher Workbench (`paper/scripts/pt2_numbers.py` imports `pt2_aou.py`, which is left out), the FinnGen questions named in the paper's reproducibility statement, the scripts of the companion paper on causal structure, earlier question banks the paper does not report, shell and SLURM files, and third-party benchmark code or data.
</details>

<details>
<summary><b>Running the code</b></summary>

The scripts are research code, released as they were run. Each states its purpose, inputs and usage in its docstring. Training uses `transformers`, `peft` and `trl` with LoRA adapters on Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct and Qwen3-14B. Evaluation reads the answer from the option scores at the answer position. Closed-book answers of the Claude models were collected with the Claude Code command line client without tools, memory or project files (`code/cli_helpers/`).

A typical path through the code:

1. `qbank/build_frames*.py` and `toolbox/tb_prepare*.py` prepare the cohort tables. `toolbox/` estimates effects and releases aggregates through the disclosure gate.
2. `discovery/dv_*` states each effect as a formal claim and keeps it when two held-out regions agree.
3. `downstream/g*` builds the question pool with test entities withheld from training.
4. `cpt_focus_v1/why_cpt/train_ablation.py` trains an adapter. `downstream/d10_eval.py` and `drugbench/db_eval.py` score it.
5. `paper/scripts/pt2_*.py` turn result files into the numbers, tables and figures in `paper/generated/` and `paper/figures/`.

The folders `CVD_ModelBased/` and `rwe_ukb_expansion/` keep the layout of the working trees, so imports between scripts resolve. Machine-specific paths were replaced by placeholders.

| Placeholder | Meaning |
|---|---|
| `/path/to/workspace` | project root that holds `CVD_ModelBased/` and `rwe_ukb_expansion_20261130/` |
| `/path/to/cohort_tables`, `/path/to/genotypes`, `/path/to/mimic_events` | access-controlled cohort data |
| `/path/to/scratch` | base models and adapters |
| `/path/to/shared` | shared read-only inputs |
| `/path/to/cli_helpers` | the folder `code/cli_helpers/` and public trial registry records next to it |
| `/path/to/knowledge_graph` | the knowledge graph of the control in `discovery/kgx/` |
| `/path/to/home` | home folder of the account |

To compile the paper, run `pdflatex main`, `bibtex main`, then `pdflatex main` three more times (the review style needs the extra passes for line numbers).
</details>
