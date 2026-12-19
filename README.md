# From Priors to Evidence: Post-Training Language Models on Real-World Patient Records

This repository holds the paper and the research code of *evidence post-training*: effects estimated in patient cohorts are turned into questions whose answers are replicated in held-out data, and a language model is trained on them. The test asks whether the model then answers questions about diseases, drugs and variants it was never trained on, including questions about a named group of people.

The paper is under review. The PDF is the anonymous submission version.

## What is here

| Path | Content |
|---|---|
| `paper/` | LaTeX project of the paper (`main.tex`, `sections/`, `generated/` numbers and tables, `figures/`) and the compiled `main.pdf`. The files in `generated/` hold the numbers the paper prints. The project compiles on its own with `pdflatex` and `bibtex` |
| `code/CVD_ModelBased/qbank/` | Preparation of the cohort tables the tools read (`build_frames*.py`, `extract_genotypes.py`), the estimation engine (`engine.py`) and the cohort description shown with questions (`data_card.py`) |
| `code/CVD_ModelBased/toolbox/` | Cohort tool layer (`toolbox.py`, `toolbox2.py`). `disclosure.py` enforces the release rules in code (minimum cell size, a closed expression language for populations, a ledger against differencing) and `gate_tests.py` tests them. The `gq*` and `mh_common.py` files are shared definitions that later scripts import |
| `code/CVD_ModelBased/discovery/` | Formal claims and the judge that re-estimates each claim in two held-out regions (`dv_*`), with sub-projects for effect modification (`subgroup/`), MIMIC-IV (`mimic/`), a knowledge-graph control (`kgx/`) and a reinforcement-learning stage (`rl/`) |
| `code/CVD_ModelBased/paper/scripts/` | Scripts that compute every number, table and figure of the paper from result files (`pt2_*.py`) and fetch the references |
| `code/rwe_ukb_expansion/downstream/` | Main experiments: question pool and entity split (`g*`), training and evaluation (`d10_eval.py`, `h10_scale_run.py`), label controls, scaling, selection rules, extrapolation analyses (`xp/`), frontier-model baselines |
| `code/rwe_ukb_expansion/multihop/` | Paired questions about a group of people (`cx*`): bank construction, the entity-blind group rule, training on flip and stable pairs, joint training with the pool, reports |
| `code/rwe_ukb_expansion/cpt_focus_v1/` | Trainer (`why_cpt/train_ablation.py`) and the continued-pretraining comparison |
| `code/rwe_ukb_expansion/drugbench/` | Evaluator used for the group questions (`db_eval.py`) and scoring on third-party drug-discovery benchmarks |
| `code/rwe_ukb_expansion/graded/`, `compose/`, `reason/` | Additional designs reported in the appendix |
| `code/cli_helpers/` | Two small modules that call the Claude command line client without tools, memory or project files |

The two folders `CVD_ModelBased/` and `rwe_ukb_expansion/` keep the layout of the working trees the scripts were written in, so imports between scripts still resolve.

## What is not here

- **No data.** No individual-level record of UK Biobank, MIMIC-IV or All of Us, no cohort table, no aggregate estimate file.
- **No question banks, model answers, training files, adapters, logs or caches.** They are derived from the cohorts and are not part of this release. This includes the FinnGen questions named in the paper's reproducibility statement, which are not part of this first release.
- **No code written for the All of Us Researcher Workbench.** `paper/scripts/pt2_numbers.py` imports `pt2_aou.py`, which is not included.
- **No scripts of the companion paper on causal structure**, and none of the earlier question banks and agent experiments that this paper does not report.
- **No shell, queue or SLURM files** and no third-party benchmark code or data.

The cohorts are available from their providers under their own access agreements.

## How the code touches the data

Individual-level tables are read by the preparation scripts (`qbank/build_frames*.py`, `qbank/extract_genotypes.py`, `toolbox/tb_prepare*.py`, `discovery/mimic/m10_prepare.py`), by the tool layer, by the judge and grid scripts that load the tables through the tool layer, and by a few analysis scripts that say so in their docstrings (for example `downstream/x82_region_centres.py`). These scripts run next to the data. What leaves the tool layer is an aggregate that passed the checks in `disclosure.py`. The question pool, the training files and every model, local or hosted, see aggregates and questions built from them, never a record of a person. In `discovery/`, some scripts let a model propose claims and read back such aggregates.

## Running the code

The scripts are research code and are released as they were run. Machine-specific paths were replaced by placeholders:

| Placeholder | Meaning |
|---|---|
| `/path/to/workspace` | project root that holds `CVD_ModelBased/` and `rwe_ukb_expansion_20261130/` |
| `/path/to/cohort_tables` | prepared cohort tables (access-controlled) |
| `/path/to/genotypes` | genotype files (access-controlled) |
| `/path/to/mimic_events` | MIMIC-IV event files (access-controlled) |
| `/path/to/scratch` | storage for base models and adapters |
| `/path/to/shared` | shared read-only inputs |
| `/path/to/cli_helpers` | the folder `code/cli_helpers/` and files of public trial registry records next to it |
| `/path/to/knowledge_graph` | a knowledge graph used by the control in `discovery/kgx/` |
| `/path/to/home` | home folder of the account |

Each Python script states its purpose, inputs and usage in its docstring. Training uses `transformers`, `peft` and `trl` with LoRA adapters on Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct and Qwen3-14B. Evaluation reads the answer from the option scores at the answer position. Closed-book answers of the Claude models were collected with the Claude Code command line client without tools.

A typical path through the code:

1. `qbank/build_frames*.py` and `toolbox/tb_prepare*.py` prepare the cohort tables. `toolbox/` estimates effects and releases aggregates through the disclosure gate.
2. `discovery/dv_*` states each effect as a formal claim and keeps it when two held-out regions agree.
3. `downstream/g*` builds the question pool with test entities withheld from training.
4. `cpt_focus_v1/why_cpt/train_ablation.py` trains an adapter, `downstream/d10_eval.py` and `drugbench/db_eval.py` score it.
5. `paper/scripts/pt2_*.py` turn result files into the numbers, tables and figures in `paper/generated/` and `paper/figures/`.

To compile the paper: `pdflatex main`, `bibtex main`, then `pdflatex main` until the references settle (the review style needs three passes).
