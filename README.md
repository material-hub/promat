# PROMAT

PROMAT is a text-based crystal generator: the Gemma 4 12B language model, fine-tuned with low-rank adapters on 110,728 Materials Project crystals, writes a crystal as lattice parameters, elements and fractional coordinates. This repository holds the code, the notebooks, the adapters and the structures of the paper's solar-absorber search.

## Framework

```
Materials Project crystals (110,728)
   |
   v
Gemma 4 12B -> supervised LoRA -> expert iteration -> preference optimization = PROMAT
   |
   v
polymorph and family prompts -> 21,539 crystals decoded -> 14,928 valid
   |
   v  EquFlashV2 relaxation, E_hull <= 0.05 eV/atom
1,805 near-hull crystals
   |
   v  absent from Materials Project, LeMat-Bulk, Alexandria PBE/PBEsol, OQMD
354 new structures
   |
   v  PBEsol relaxation
23 candidates
   |
   v  PBEsol gap 0.4-1.0 eV, E_hull <= 0.1 eV/atom, HSE06 gaps
6 absorbers
   |
   v  PBEsol phonons
3 stable: SrZrS3, BaCu2SnS4, BaZrAg2Se4 -> defects, elastic tensors, molecular dynamics
```

Counts per prompt set are in Fig. 2a of the paper; the `screening_funnel` notebook reproduces the totals.

## Repository layout

```
promat/
|-- README.md
|-- LICENSE
|-- requirements-llm.txt            fine-tuning and generation
|-- requirements-mlip.txt           EquFlashV2 notebooks
|-- promat/                         formatb.py (crystal <-> text), data.py (training rows)
|-- scripts/                        sft_lora.py, dpo_lora.py, generate_vllm.py, merge_lora.py
|-- notebooks/                      eight notebooks, committed with outputs
`-- data/
    |-- generated_answers.jsonl.gz  all 21,568 answers
    |-- new_354/  new_354.csv       the 354 new structures
    |-- candidates_23/  candidates_23.csv   PBEsol structures of the 23 candidates
    |-- phonons_pbesol_6.csv  elastic_3.csv  native_defects_3.csv
    |-- defects_dft_vs_equflash.csv  md_3.csv   data behind the figures
    `-- structure_matching/         reference crystals
```

The adapters are attached to release v1.0 (see Model).

## Notebooks

The first six form a chain: run them from `notebooks/` in this order, each one reads the `results/` folder of the one before. `structure_matching` and `screening_funnel` read only `data/`. All are committed with the outputs of one run.

| Notebook | What it does |
|---|---|
| `mp_training_data` | Materials Project release of 25 September 2025 to training rows (40 sites or fewer, E_hull ≤ 0.1 eV/atom, ordered) |
| `finetune_lora` | LoRA fine-tuning of Gemma 4 12B (r = 16, α = 32, learning rate 2e-4) |
| `generate_crystals` | Polymorph prompts, sampling (T = 1.0, p = 0.9, eight answers) and decoding |
| `equflash_hull` | EquFlashV2 relaxation and energy above hull |
| `candidates_23` | Structure matching, the 23 PBEsol candidates, the screening rule and the HSE06 gaps |
| `phonons_elastic_md` | PBEsol phonons, EquFlashV2 elastic tensor, defect formation energies and molecular dynamics |
| `structure_matching` | The six screened candidates against the Materials Project, Alex-MP-20, LeMat-Bulk, Alexandria, OQMD and NOMAD |
| `screening_funnel` | All 21,568 answers of the paper: decoding, the counts of the screening flow and the 354 new structures |

`finetune_lora` and `generate_crystals` need a GPU with 40 GB, `equflash_hull` and `phonons_elastic_md` need a GPU for EquFlashV2, and the others run on a CPU.

## Data

- `data/generated_answers.jsonl.gz`: all 21,568 answers of the two prompt sets, one JSON row each, with the prompt and its seed, the answer text, validity, the EquFlashV2 energy above hull and relaxed cell, and a flag for the 354 new structures.
- `data/new_354/` and `data/new_354.csv`: the 354 generated structures absent from the five databases, as EquFlashV2-relaxed cells, with formula, prompt set, class (new polymorph or new prototype), space group at 0.1 Å, EquFlashV2 E_hull and the id of the PBEsol candidate where one exists.
- `data/candidates_23/` and `data/candidates_23.csv`: PBEsol structures of the 23 candidates (Quantum ESPRESSO 7.4.1, PseudoDojo norm-conserving pseudopotentials) with PBEsol E_hull and gap, and the HSE06 gaps of the six that pass the screening rule.
- `data/phonons_pbesol_6.csv`, `elastic_3.csv`, `native_defects_3.csv`, `defects_dft_vs_equflash.csv` and `md_3.csv`: the phonon, elastic, defect and molecular-dynamics results behind the figures.
- `data/structure_matching/references_6.json`: the reference crystals of the `structure_matching` notebook.

A structure absent from these databases can have an earlier report: Cmcm SrZrS₃ matches two NOMAD entries (Supplementary Note 6 of the paper).

## Model

The model of the paper is Gemma 4 12B (instruction-tuned) with three adapters, each merged before the next one is applied. The adapters are attached to release v1.0 of this repository.

| File | Training stage | Base |
|---|---|---|
| `adapter_1_supervised.tar` | supervised fine-tuning, step 4,200 | Gemma 4 12B |
| `adapter_2_expert_iteration.tar` | expert iteration, step 238 | model merged with adapter 1 |
| `adapter_3_preference.tar` | direct preference optimization, step 30 | model merged with adapters 1 and 2 |

`python scripts/merge_lora.py --base <model> --lora <adapter folder> --out <merged model>` merges one adapter, so three calls give the model of the paper (23 GB).

## Reproducing the paper

| Result | Where |
|---|---|
| Training data and supervised fine-tuning | `mp_training_data`, `finetune_lora`, `scripts/sft_lora.py` |
| Direct preference optimization | `scripts/dpo_lora.py` |
| The model of the paper | adapters of release v1.0, `scripts/merge_lora.py` |
| The generated answers | `scripts/generate_vllm.py` with the prompts and seeds of `data/generated_answers.jsonl.gz` (T = 1.0, p = 0.9), `generate_crystals` |
| Screening flow and the 354 new structures (Fig. 2a) | `screening_funnel`, `equflash_hull`, `data/new_354.csv` |
| The 23 PBEsol candidates (Table S4) and the six of Table I | `candidates_23`, `data/candidates_23.csv` |
| Structure matching (Supplementary Note 6) | `structure_matching` |
| Phonons, elastic tensors, native defects and molecular dynamics of the three stable compounds | `phonons_elastic_md` and the files in `data/` |

## Environments

- **llm** (`finetune_lora`, `generate_crystals`, `scripts/`): `requirements-llm.txt`; `scripts/generate_vllm.py` also needs `vllm`.
- **mlip** (the other notebooks): `requirements-mlip.txt` and the EquFlashV2 environment of GGNN (https://github.com/SamsungDS/GGNN).

Model paths are read from the environment variables `PROMAT_BASE` (Gemma 4 12B), `PROMAT_MODEL` (the merged model), `PROMAT_ADAPTER` (an optional adapter) and `EQUFLASH_HOME` (folder with `GGNN/` and `ckpt/equflashv2-45M-oam.pt`). The Materials Project data come from its public release files, with no API key.

## Licence

The code and the adapters are released under the Apache License 2.0 (`LICENSE`), the licence of Gemma 4. The files in `data/` are released under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
