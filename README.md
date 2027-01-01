# PROMAT: crystal structure generation with a fine-tuned Gemma language model

PROMAT is a Gemma 4 12B large language model (LLM) fine-tuned to generate crystal structures. Given a chemical formula and a space group, it writes the crystal as text: lattice parameters, elements and fractional coordinates.

[![tests](https://github.com/material-hub/promat/actions/workflows/tests.yml/badge.svg)](https://github.com/material-hub/promat/actions/workflows/tests.yml)
[![adapters](https://img.shields.io/badge/adapters-v1.0-0891B2)](https://github.com/material-hub/promat/releases/tag/v1.0)
[![model](https://img.shields.io/badge/model-Hugging%20Face-0891B2)](https://huggingface.co/Habibur1003266/PROMAT)
[![demo](https://img.shields.io/badge/demo-Hugging%20Face%20Space-0891B2)](https://huggingface.co/spaces/Habibur1003266/PROMAT)
[![license](https://img.shields.io/badge/license-Apache--2.0-15803D)](LICENSE)

**Live demo:** https://huggingface.co/spaces/Habibur1003266/PROMAT. Enter a formula and a space group, and PROMAT writes the crystal in the browser.

**Project page:** https://material-hub.github.io/promat/

<p align="center"><img src="docs/demo.webp" width="900" alt="PROMAT demo page: the formula BaZrS3 and the space group Pnma are entered, the language model writes four crystal structures, and the page draws and checks each one"></p>

The demo page in use. BaZrS₃ in space group Pnma is entered, PROMAT writes four answers, and the page draws each crystal and checks its formula, space group and shortest distance. The answers are those of the live model, and the wait for the GPU, about 40 s, is cut short in the recording.

PROMAT is fine-tuned with low-rank adapters (LoRA) on 110,728 Materials Project crystals. In the paper's search for solar absorbers, 354 of its 21,568 answers lie near the hull and are absent from five crystal databases, six of them meet the PBEsol and HSE06 criteria, and three are dynamically stable. This repository holds the code, the notebooks, the adapters and the structures of that search. The merged model is on [Hugging Face](https://huggingface.co/Habibur1003266/PROMAT).

<p align="center">
<a href="docs/parts/a_prompt.gif"><b>a Prompt</b></a> &nbsp;|&nbsp;
<a href="docs/parts/b_answer.gif"><b>b Answer as text</b></a> &nbsp;|&nbsp;
<a href="docs/parts/c_crystal.gif"><b>c Crystal</b></a> &nbsp;|&nbsp;
<a href="docs/parts/d_relaxation.gif"><b>d Relaxation</b></a> &nbsp;|&nbsp;
<a href="docs/parts/e_results.gif"><b>e Results</b></a> &nbsp;|&nbsp;
<a href="docs/parts/f_counts.gif"><b>f Counts</b></a>
</p>

<p align="center"><img src="docs/animation.gif" width="900" alt="PROMAT writes post-perovskite SrZrS3 in space group Cmcm: the prompt, the answer as text, the crystal read from it, its EquFlashV2 relaxation, its DFT results and the counts over all answers"></p>

(a) The prompt for SrZrS₃ in space group Cmcm (`polymorph_02726` in `data/generated_answers.jsonl.gz`). (b) PROMAT writes the answer as text, 230 tokens. (c) The crystal read from the text: post-perovskite ZrS₆ layers with Sr between them. (d) EquFlashV2 relaxes the atoms and the cell in 47 FIRE steps to 0.011 eV/atom above the hull. (e) Its database check, PBEsol stability and HSE06 band gap. (f) Counts over all answers, from 21,539 decoded crystals to three dynamically stable compounds. Each link above the animation opens one panel.

## Install

```bash
git clone https://github.com/material-hub/promat && cd promat
pip install -e ".[test]"    # the promat package, pymatgen and pytest
pytest                      # a few seconds on a CPU
```

The tests cover the crystal text format (`promat/formatb.py`), the training rows (`promat/data.py`) and the released data: the counts 21,568, 21,539, 14,928, 1,805 and 354 of the paper, the 354 structure files, the six absorbers and the three dynamically stable compounds. GitHub Actions runs them with Python 3.11, 3.12 and 3.13 on every push. Generation also needs `pip install -r requirements-llm.txt` and a GPU with 40 GB.

## Generate a crystal structure

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from promat.data import ASK
from promat.formatb import to_structure

MODEL = "Habibur1003266/PROMAT"                            # 23 GB, downloaded from Hugging Face on first use
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda:0")

prompt = f"Write a crystal structure with the composition SrZrS3. Space group Cmcm (number 63). {ASK}"
text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
out = model.generate(**ids, do_sample=True, temperature=1.0, top_p=0.9, max_new_tokens=1024)
answer = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
to_structure(answer).to(filename="SrZrS3.cif")             # raises ValueError if the text is not a crystal
```

- A prompt names a composition or a set of elements, and a space group. It can add the number of atoms in the cell, a band gap window and a density, as in `promat/data.py`.
- Sampling gives a different answer each time. The `generate_crystals` notebook draws eight answers per prompt for ZnSiP₂ and CuBiS₂ and keeps those with the prompted formula and space group and no atoms closer than 0.5 Å.

## Workflow: crystal generation and solar absorber screening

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
354 structures in none of the five
   |
   v  PBEsol relaxation
23 candidates
   |
   v  PBEsol gap 0.4-1.0 eV, E_hull <= 0.1 eV/atom, HSE06 gaps
6 absorbers
   |
   v  PBEsol phonons
3 stable: SrZrS3, Cu2BaSnS4, Ag2BaZrSe4 -> defects, elastic tensors, molecular dynamics
```

Counts per prompt set are in Fig. 2a of the paper; the `screening_funnel` notebook reproduces the totals. The data files keep the formula order of pymatgen, where Cu2BaSnS4 is BaCu2SnS4 and Ag2BaZrSe4 is BaZrAg2Se4 or BaZr(AgSe2)2.

## Repository layout

```
promat/
|-- README.md
|-- LICENSE
|-- CITATION.cff                    citation of the software and the paper
|-- pyproject.toml                  the promat package and the test settings
|-- requirements-llm.txt            fine-tuning and generation
|-- requirements-mlip.txt           EquFlashV2 notebooks
|-- .github/workflows/tests.yml     runs the tests on every push
|-- promat/                         formatb.py (crystal <-> text), data.py (training rows)
|-- tests/                          unit tests of the code, the released data and the benchmark
|-- scripts/                        sft_lora.py, dpo_lora.py, generate_vllm.py, merge_lora.py
|-- notebooks/                      eight notebooks, committed with outputs
|-- benchmark/                      the absorber prompts as a benchmark: answers of three generators, score.py
|-- docs/                           animation.gif, parts/ (one GIF per panel) demo.webp (the demo page) and index.html (the project page)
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

<details>
<summary>The eight notebooks and their order</summary>

The first six notebooks run from `notebooks/` in the order listed. After the first notebook, each reads the previous notebook's `results/` folder. `structure_matching` and `screening_funnel` read only `data/`. All are committed with the outputs of one run.

| Notebook | What it does |
|---|---|
| `mp_training_data` | Materials Project release of 25 September 2025 to training rows (40 sites or fewer, E_hull ≤ 0.1 eV/atom, ordered) |
| `finetune_lora` | LoRA fine-tuning of Gemma 4 12B (r = 16, α = 32, learning rate 2e-4) |
| `generate_crystals` | Polymorph prompts, sampling (T = 1.0, p = 0.9, eight answers) and decoding |
| `equflash_hull` | EquFlashV2 relaxation and energy above hull |
| `candidates_23` | Structure matching, the 23 PBEsol candidates, the screening criteria and the HSE06 gaps |
| `phonons_elastic_md` | PBEsol phonons, EquFlashV2 elastic tensor, defect formation energies and molecular dynamics |
| `structure_matching` | The six screened candidates against the Materials Project, Alex-MP-20, LeMat-Bulk, Alexandria, OQMD and NOMAD |
| `screening_funnel` | All 21,568 answers of the paper: decoding, the counts of the screening flow and the 354 new structures |

`finetune_lora` and `generate_crystals` need a GPU with 40 GB, `equflash_hull` and `phonons_elastic_md` need a GPU for EquFlashV2, and the others run on a CPU.

</details>

## Data: generated crystal structures

- `data/generated_answers.jsonl.gz`: all 21,568 answers of the two prompt sets, one JSON row each, with the prompt and its seed, the answer text, validity, the EquFlashV2 energy above hull and relaxed cell, and a flag for the 354 new structures.
- `data/new_354/` and `data/new_354.csv`: the 354 generated structures absent from the five databases, as EquFlashV2-relaxed cells, with formula, prompt set, class (new polymorph or new prototype), space group at 0.1 Å, EquFlashV2 E_hull and the id of the PBEsol candidate where one exists.
- `data/candidates_23/` and `data/candidates_23.csv`: PBEsol structures of the 23 candidates (Quantum ESPRESSO 7.4.1, PseudoDojo norm-conserving pseudopotentials) with PBEsol E_hull and gap, and the HSE06 gaps of the six that meet the screening criteria.
- `data/phonons_pbesol_6.csv`, `elastic_3.csv`, `native_defects_3.csv`, `defects_dft_vs_equflash.csv` and `md_3.csv`: the phonon, elastic, defect and molecular-dynamics results behind the figures.
- `data/structure_matching/references_6.json`: the reference crystals of the `structure_matching` notebook.

A structure absent from these databases can have an earlier report: Cmcm SrZrS₃ matches two NOMAD entries (Supplementary Note 6 of the paper).

## Benchmark: the same prompts for other generators

`benchmark/` holds the 21,568 prompts with their seeds, the answers of two other generators and the screening table of each, and `benchmark/score.py` counts every stage. The paper compares the three generators in Table I and Supplementary Note 12.

| Generator | Valid | Within 0.05 eV/atom of the hull | New polymorphs and prototypes |
|---|---:|---:|---:|
| PROMAT (final model) | 14,928 | 1,805 | 354 |
| SFT checkpoint, before expert iteration | 12,029 | 1,298 | 249 |
| Prototype substitution from Materials Project | 15,981 | 2,024 | 364 |

Prototype substitution gives mostly new compositions on known frameworks, PROMAT gives more new prototypes (185 against 145), and the two sets of new structures share 43 chemical formulas. `benchmark/README.md` describes the files and how to score another generator.

## Model and LoRA adapters

The model of the paper is Gemma 4 12B (instruction-tuned) with three adapters, each merged before the next one is applied. The merged model is at https://huggingface.co/Habibur1003266/PROMAT. The adapters are attached to release v1.0 of this repository.

<details>
<summary>The three adapters and how to merge them</summary>

| File | Training stage | Base |
|---|---|---|
| `adapter_1_supervised.tar` | supervised fine-tuning, step 4,200 | Gemma 4 12B |
| `adapter_2_expert_iteration.tar` | expert iteration, step 238 | model merged with adapter 1 |
| `adapter_3_preference.tar` | direct preference optimization, step 30 | model merged with adapters 1 and 2 |

`python scripts/merge_lora.py --base <model> --lora <adapter folder> --out <merged model>` merges one adapter. Three calls produce the paper's model (23 GB).

</details>

## Reproducing the paper

<details>
<summary>Where each result of the paper is computed</summary>

| Result | Where |
|---|---|
| Training data and supervised fine-tuning | `mp_training_data`, `finetune_lora`, `scripts/sft_lora.py` |
| Direct preference optimization | `scripts/dpo_lora.py` |
| The model of the paper | adapters of release v1.0, `scripts/merge_lora.py` |
| The generated answers | `scripts/generate_vllm.py` with the prompts and seeds of `data/generated_answers.jsonl.gz` (T = 1.0, p = 0.9), `generate_crystals` |
| Screening flow and the 354 new structures (Fig. 2a) | `screening_funnel`, `equflash_hull`, `data/new_354.csv` |
| Comparison of three generators (Table I, Table S12) | `benchmark/score.py`, `benchmark/README.md` |
| The 23 PBEsol candidates (Table S4) and the six of Table II | `candidates_23`, `data/candidates_23.csv` |
| Structure matching (Supplementary Note 6) | `structure_matching` |
| Phonons, elastic tensors, native defects and molecular dynamics of the three stable compounds | `phonons_elastic_md` and the files in `data/` |

</details>

## Environments

- **llm** (`finetune_lora`, `generate_crystals`, `scripts/`): `requirements-llm.txt`; `scripts/generate_vllm.py` also needs `vllm`.
- **mlip** (the other notebooks): `requirements-mlip.txt` and the EquFlashV2 environment of GGNN (https://github.com/SamsungDS/GGNN).

Model paths are read from the environment variables `PROMAT_BASE` (Gemma 4 12B), `PROMAT_MODEL` (the merged model), `PROMAT_ADAPTER` (an optional adapter) and `EQUFLASH_HOME` (folder with `GGNN/` and `ckpt/equflashv2-45M-oam.pt`). The Materials Project data come from its public release files, with no API key.

## Citation

`CITATION.cff` gives the citation of this repository and of the paper.

## References

<details>
<summary>Databases</summary>

- **Materials Project**
  - A. Jain, S. P. Ong, G. Hautier, W. Chen, W. D. Richards, S. Dacek et al., Commentary: The Materials Project: A materials genome approach to accelerating materials innovation, APL Mater. 1, 011002 (2013). https://doi.org/10.1063/1.4812323
- **OQMD**
  - J. E. Saal, S. Kirklin, M. Aykol et al., Materials design and discovery with high-throughput density functional theory: The Open Quantum Materials Database (OQMD), JOM 65, 1501 (2013). https://doi.org/10.1007/s11837-013-0755-4
  - S. Kirklin, J. E. Saal, B. Meredig et al., The Open Quantum Materials Database (OQMD): assessing the accuracy of DFT formation energies, npj Comput. Mater. 1, 15010 (2015). https://doi.org/10.1038/npjcompumats.2015.10
- **Alexandria**
  - J. Schmidt, N. Hoffmann, H.-C. Wang, P. Borlido, P. J. M. A. Carriço, T. F. T. Cerqueira et al., Machine-Learning-Assisted Determination of the Global Zero-Temperature Phase Diagram of Materials, Adv. Mater. 35, 2210788 (2023). https://doi.org/10.1002/adma.202210788
- **LeMat-Bulk**
  - M. Siron, I. Djafar, A. Ramlaoui et al., LeMat-Bulk: aggregating, and de-duplicating quantum chemistry materials databases, arXiv:2511.05178 (2025).
- **NOMAD**
  - M. Scheidgen, L. Himanen, A. N. Ladines, D. Sikter, M. Nakhaee, Á. Fekete et al., NOMAD: A distributed web-based platform for managing materials science research data, J. Open Source Softw. 8, 5388 (2023). https://doi.org/10.21105/joss.05388

</details>

<details>
<summary>Language model and training</summary>

- **Gemma 4**
  - Gemma Team, Gemma 4 technical report, arXiv:2607.02770 (2026).
  - Google DeepMind, Gemma 4 model card (2026). https://ai.google.dev/gemma/docs/core/model_card_4
- **LoRA**
  - E. J. Hu, Y. Shen, P. Wallis et al., LoRA: Low-rank adaptation of large language models, International Conference on Learning Representations (2022).
- **Expert iteration (ReST)**
  - C. Gulcehre, T. L. Paine, S. Srinivasan et al., Reinforced self-training (ReST) for language modeling, arXiv:2308.08998 (2023).
- **Direct preference optimization**
  - R. Rafailov, A. Sharma, E. Mitchell et al., Direct preference optimization: Your language model is secretly a reward model, Advances in Neural Information Processing Systems 36, 53728–53741 (2023). https://doi.org/10.52202/075280-2338
- **Transformers**
  - T. Wolf, L. Debut, V. Sanh et al., Transformers: State-of-the-art natural language processing, Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, 38–45 (2020). https://doi.org/10.18653/v1/2020.emnlp-demos.6
- **TRL**
  - L. von Werra et al., TRL: Transformers Reinforcement Learning (2020). https://github.com/huggingface/trl
- **PyTorch**
  - A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan et al., PyTorch: An Imperative Style, High-Performance Deep Learning Library, Advances in Neural Information Processing Systems 32 (2019).
- **vLLM**
  - W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu et al., Efficient memory management for large language model serving with PagedAttention, Proceedings of the 29th Symposium on Operating Systems Principles, 611–626 (2023). https://doi.org/10.1145/3600006.3613165

</details>

<details>
<summary>Machine-learned interatomic potentials</summary>

- **EquFlashV2 (GGNN)**
  - H. Cho, G. Kim, H. Kim, H. Lee, S. Song, J. Jang et al., GGNN: geometric graph neural network force fields with the EquFlash and EquFlashV2 models (2026). https://github.com/SamsungDS/GGNN
  - S. Y. Lee, H. Kim, Y. Park, D. Jeong, S. Han, Y. Park et al., FlashTP: Fused, Sparsity-Aware Tensor Product for Machine Learning Interatomic Potentials, Proceedings of the 42nd International Conference on Machine Learning 267, 33143–33156 (2025).
- **Training data of EquFlashV2: OMat24 and MPtrj**
  - L. Barroso-Luque, M. Shuaibi, X. Fu, B. M. Wood, M. Dzamba, M. Gao et al., Open Materials 2024 (OMat24) Inorganic Materials Dataset and Models, arXiv:2410.12771 (2024). https://doi.org/10.48550/arXiv.2410.12771
  - B. Deng, P. Zhong, K. Jun, J. Riebesell, K. Han, C. J. Bartel et al., CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling, Nat. Mach. Intell. 5, 1031–1041 (2023). https://doi.org/10.1038/s42256-023-00716-3
- **UMA and OC20**
  - B. M. Wood, M. Dzamba, X. Fu, M. Gao, M. Shuaibi, L. Barroso-Luque et al., UMA: A Family of Universal Models for Atoms, arXiv:2506.23971 (2025). https://doi.org/10.48550/arxiv.2506.23971
  - L. Chanussot, A. Das, S. Goyal et al., Open Catalyst 2020 (OC20) dataset and community challenges, ACS Catal. 11, 6059 (2021). https://doi.org/10.1021/acscatal.0c04525

</details>

<details>
<summary>DFT</summary>

- **Quantum ESPRESSO**
  - P. Giannozzi, S. Baroni, N. Bonini, M. Calandra et al., QUANTUM ESPRESSO: a modular and open-source software project for quantum simulations of materials, J. Phys.: Condens. Matter 21, 395502 (2009). https://doi.org/10.1088/0953-8984/21/39/395502
  - P. Giannozzi et al., Advanced capabilities for materials modelling with Quantum ESPRESSO, J. Phys.: Condens. Matter 29, 465901 (2017). https://doi.org/10.1088/1361-648X/aa8f79
- **PBEsol**
  - J. P. Perdew, A. Ruzsinszky, G. I. Csonka, O. A. Vydrov, G. E. Scuseria, L. A. Constantin et al., Restoring the Density-Gradient Expansion for Exchange in Solids and Surfaces, Phys. Rev. Lett. 100, 136406 (2008). https://doi.org/10.1103/physrevlett.100.136406
- **HSE06**
  - J. Heyd, G. E. Scuseria and M. Ernzerhof, Hybrid functionals based on a screened Coulomb potential, J. Chem. Phys. 118, 8207 (2003). https://doi.org/10.1063/1.1564060
  - A. V. Krukau, O. A. Vydrov, A. F. Izmaylov and G. E. Scuseria, Influence of the exchange screening parameter on the performance of screened hybrid functionals, J. Chem. Phys. 125, 224106 (2006). https://doi.org/10.1063/1.2404663
- **ONCV pseudopotentials and PseudoDojo**
  - D. R. Hamann, Optimized norm-conserving Vanderbilt pseudopotentials, Phys. Rev. B 88, 085117 (2013). https://doi.org/10.1103/PhysRevB.88.085117
  - M. J. van Setten, M. Giantomassi, E. Bousquet, M. J. Verstraete, D. R. Hamann, X. Gonze et al., The PseudoDojo: Training and grading a 85 element optimized norm-conserving pseudopotential table, Comput. Phys. Commun. 226, 39 (2018). https://doi.org/10.1016/j.cpc.2018.01.012
- **Marzari–Vanderbilt smearing**
  - N. Marzari, D. Vanderbilt, A. De Vita and M. C. Payne, Thermal contraction and disordering of the Al(110) surface, Phys. Rev. Lett. 82, 3296 (1999). https://doi.org/10.1103/PhysRevLett.82.3296

</details>

<details>
<summary>Analysis software</summary>

- **pymatgen**
  - S. P. Ong, W. D. Richards, A. Jain et al., Python Materials Genomics (pymatgen): A robust, open-source python library for materials analysis, Comput. Mater. Sci. 68, 314 (2013). https://doi.org/10.1016/j.commatsci.2012.10.028
  - S. P. Ong, L. Wang, B. Kang and G. Ceder, Li–Fe–P–O2 phase diagram from first principles calculations, Chem. Mater. 20, 1798 (2008). https://doi.org/10.1021/cm702327g
- **ASE**
  - A. Hjorth Larsen, J. J. Mortensen, J. Blomqvist, I. E. Castelli, R. Christensen, M. Dulak et al., The atomic simulation environment–a Python library for working with atoms, J. Phys.: Condens. Matter 29, 273002 (2017). https://doi.org/10.1088/1361-648x/aa680e
- **Phonopy and phono3py**
  - A. Togo, L. Chaput, T. Tadano and I. Tanaka, Implementation strategies in phonopy and phono3py, J. Phys.: Condens. Matter 35, 353001 (2023). https://doi.org/10.1088/1361-648X/acd831
- **doped**
  - S. R. Kavanagh, A. G. Squires, A. Nicolson, I. Mosquera-Lois, A. M. Ganose, B. Zhu et al., doped: Python toolkit for robust and repeatable charged defect supercell calculations, J. Open Source Softw. 9, 6433 (2024). https://doi.org/10.21105/joss.06433
- **ShakeNBreak**
  - I. Mosquera-Lois, S. R. Kavanagh, A. Walsh and D. O. Scanlon, ShakeNBreak: Navigating the defect configurational landscape, J. Open Source Softw. 7, 4817 (2022). https://doi.org/10.21105/joss.04817
- **sumo**
  - A. M. Ganose, A. J. Jackson and D. O. Scanlon, sumo: Command-line tools for plotting and analysis of periodic ab initio calculations, J. Open Source Softw. 3, 717 (2018). https://doi.org/10.21105/joss.00717
- **LeMat-GenBench**
  - S. Betala, S. P. Gleason, A. Ramlaoui et al., LeMat-GenBench: A unified evaluation framework for crystal generative models, arXiv:2512.04562 (2025).

</details>

<details>
<summary>Computing</summary>

- **Polaris, Argonne Leadership Computing Facility**
  - Argonne Leadership Computing Facility, Polaris machine overview (2026). https://docs.alcf.anl.gov/polaris/

</details>

## Licence

The code and the adapters are released under the Apache License 2.0 (`LICENSE`), the licence of Gemma 4. The files in `data/` are released under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
