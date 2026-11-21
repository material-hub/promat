# PROMAT

PROMAT is a text-based crystal generator: the Gemma 4 12B language model, fine-tuned with low-rank adapters on 110,728 Materials Project crystals, writes a crystal as lattice parameters, elements and fractional coordinates. This repository holds the code and the worked notebooks of the paper's absorber search, and the PBEsol structures of its 23 absorber candidates.

## Screening flow

The absorber search runs as one funnel, with EquFlashV2 as the only machine-learned interatomic potential (Fig. 2a of the paper):

| Step | Polymorph prompts | Family prompts | Total |
|---|---|---|---|
| Answers decoded into crystals | 4,477 | 17,062 | 21,539 |
| Valid crystals | 3,346 | 11,582 | 14,928 |
| EquFlashV2 E_hull ≤ 0.05 eV/atom | 451 | 1,354 | 1,805 |
| Absent from five databases: unique, no match in the Materials Project, LeMat-Bulk, Alexandria PBE, Alexandria PBEsol and OQMD (after structure matching against MP and Alex-MP-20) | 141 | 213 | 354 |
| PBEsol relaxation | 13 | 10 | 23 |
| Screening rule (PBEsol gap 0.4–1.0 eV, PBEsol E_hull ≤ 0.1 eV/atom), HSE06 gaps | 4 | 2 | 6 |
| Experimentally unreported: no synthesis of the bulk phase reported | 4 | 2 | 6 |
| Dynamically stable (no PBEsol frequency below −0.1 THz) | 2 | 1 | 3 |

The six that pass the screening rule go through PBEsol phonons. The three with no PBEsol frequency below −0.1 THz, SrZrS₃, BaCu₂SnS₄ and BaZrAg₂Se₄, go on to EquFlashV2 elastic tensors (Born criterion), neutral native point defects with spin-polarized PBEsol defect formation energies, and molecular dynamics at 300 and 600 K:

```
21,539 decoded answers → EquFlashV2 hull → 354 absent from five databases → 23 PBEsol → screening rule → 6 (HSE06 gaps)
    → PBEsol phonons → 3 dynamically stable → elastic tensor, native defects (PBEsol), molecular dynamics
```

## Notebooks

The six notebooks form one chain. Each one reads the `results/` folder written by the one before it, so run them from the `notebooks/` folder in the order of the table below.

| Notebook | What it does | Reads | Writes |
|---|---|---|---|
| `mp_training_data` | Downloads the Materials Project release of 25 September 2025 from its public S3 bucket, applies the selection rule (40 sites or fewer, E_hull ≤ 0.1 eV/atom, ordered), splits by chemical system and writes the prompt and answer rows | — | `results/01_mp_raw/`, `01_mp_index.csv`, `01_training_data/` |
| `finetune_lora` | LoRA fine-tuning of Gemma 4 12B on a sample of the rows with the paper's settings (r = 16, α = 32, learning rate 2e-4) | `01_training_data/` | `results/02_lora_sample/` |
| `generate_crystals` | Polymorph prompts in space groups MP does not hold, sampling with the paper's checkpoint (T = 1.0, p = 0.9, eight answers), decoding and a first validity test, with MatterViz views | `01_mp_index.csv` | `results/03_generated/` |
| `equflash_hull` | EquFlashV2 relaxation of the answers and of the MP reference phases, energy above hull, novelty against MP | `03_generated/`, `01_mp_raw/` | `results/04_relaxed/`, `04_hull.csv` |
| `candidates_23` | The EquFlashV2 hull and structure matching of the strict flow on the answers of the `equflash_hull` notebook, the 23 PBEsol candidates of Table S3, the screening rule (PBEsol gap 0.4–1.0 eV, E_hull ≤ 0.1 eV/atom) that gives the six of Table II, their HSE06 gaps and structures | `04_hull.csv`, `data/` | `results/05_screened_6.csv` |
| `phonons_elastic_md` | PBEsol phonons of the six and the three dynamically stable compounds, then the EquFlashV2 elastic tensor with the Born criterion and Langevin molecular dynamics of Cmcm SrZrS₃, the elastic, PBEsol defect formation energy and molecular-dynamics results of all three, and a comparison with the paper | `05_screened_6.csv`, `data/` | `results/06_stable_3.csv`, `06_SrZrS3/` |

A separate notebook, `structure_matching`, repeats the structure matching of the paper for the six candidates of Table II: each PBEsol structure is compared with pymatgen `StructureMatcher` at the default tolerances (ltol 0.2, stol 0.3, angle 5°) and the loose tolerances (ltol 0.3, stol 0.5, angle 10°) with every crystal of its formula in the Materials Project, Alex-MP-20, LeMat-Bulk, Alexandria PBE, Alexandria PBEsol and OQMD (none matches) and in NOMAD (two entries match Cmcm SrZrS₃), with pictures of each candidate next to a crystal of the same formula. The reference crystals are in `data/structure_matching/references_6.json`.

The `finetune_lora` and `generate_crystals` notebooks need a GPU with 40 GB; `equflash_hull` and `phonons_elastic_md` need a GPU for EquFlashV2; `mp_training_data`, `candidates_23` and `structure_matching` run on a CPU. The default paths point to ALCF Eagle, where the notebooks run on Polaris with one A100 each. The notebooks are committed with the outputs of one run on Polaris, so each one shows its tables and plots without being run again.

## Data

`data/candidates_23.csv` has one row per candidate of Table S3 of the paper, in its order: `id`, `formula`, prompt `set`, novelty `class` (new polymorph or new prototype: no match in the Materials Project, Alex-MP-20, LeMat-Bulk, Alexandria and OQMD, which does not by itself exclude an earlier report; Cmcm SrZrS₃ matches two NOMAD entries, and its Cmc2₁ variant was computed by Brehm et al., J. Chem. Phys. 140, 224703 (2014), as in Supplementary Note 6 of the paper), `space_group` of the PBEsol structure at 0.1 Å, `natoms_conventional` (atoms of its conventional cell at 0.1 Å, as in the tables of the paper), `natoms` (atoms of the PBEsol cell), `gap_sentence_in_prompt`, `pbesol_ehull_eV_atom` (against the 263 Materials Project phases of these chemical systems computed with PBEsol, a lower bound since further Materials Project phases of these systems lie outside this set), `pbesol_gap_eV`, `passes_screening_rule`, `hse06_gap_eV` (the six that pass) and `cif`. `data/candidates_23/` holds the PBEsol structures (Quantum ESPRESSO 7.4.1, PseudoDojo norm-conserving pseudopotentials, 100/400 Ry, cell and positions relaxed).

Five smaller files hold the results that the `phonons_elastic_md` notebook reads:

- `data/phonons_pbesol_6.csv`: lowest PBEsol phonon frequency on the band path and on the 24×24×24 mesh, highest frequency and dynamical stability (no frequency below −0.1 THz) of the six.
- `data/elastic_3.csv`: lowest eigenvalue of the relaxed-ion EquFlashV2 elastic tensor and the Voigt–Reuss–Hill bulk, shear and Young moduli of the three stable compounds, with the space group of the EquFlashV2 cell at a tolerance of 0.1 Å.
- `data/native_defects_3.csv`: neutral EquFlashV2 formation energy of every native vacancy, antisite and interstitial of the three (site with the lowest mean), as minimum, maximum and mean over the vertices of the stability region of its EquFlashV2 decomposition products (the known phase of the same formula for SrZrS₃ and BaCu₂SnS₄, BaZrSe₃ and Ag₂Se for BaZrAg₂Se₄).
- `data/defects_dft_vs_equflash.csv`: neutral defect formation energies of 25 defects relaxed with spin-polarized PBEsol (the Zr and S interstitials, Zr and S on the Sr site, Sr and S on the Zr site and the S, Sr and Zr vacancies in SrZrS₃; the S and Cu interstitials, the Cu and S vacancies, Sn and S on the Cu site and Cu on the Sn and Ba sites in BaCu₂SnS₄; the Se and Ag interstitials, Se on the Ag and Zr sites, Ba on the Ag site, Ag on the Zr and Ba sites and the Ag vacancy in BaZrAg₂Se₄), from PBEsol and from EquFlashV2, both at the elemental chemical potentials of each method (Fig. 5a of the paper).
- `data/md_3.csv`: EquFlashV2 molecular dynamics of the three at 300 and 600 K over 100 ps, as the root-mean-square and largest distance of the time-averaged positions from the relaxed sites.

## Code

- `promat/formatb.py` encodes a crystal as answer text and decodes it back (`encode`, `decode`, `to_structure`, `to_cif`).
- `promat/data.py` holds the chemical-system split and the prompt and answer rows of the training set.
- `scripts/sft_lora.py` is the full fine-tuning run (4 GPUs, 64 rows per step).

## Environments

Two Python environments are used, because EquFlashV2 and the language-model stack pin different versions of PyTorch.

- **llm** (the `finetune_lora` and `generate_crystals` notebooks): Python 3.12, `torch`, `transformers` ≥ 5.12, `peft`, `trl`, `datasets`, `pymatgen`, `pymatviz`, `matplotlib`.
- **mlip** (the `mp_training_data`, `equflash_hull`, `candidates_23` and `phonons_elastic_md` notebooks): Python 3.12 with the EquFlashV2 environment of GGNN, plus `pymatgen`, `phonopy`, `seekpath`, `pandas`, `pymatviz`, `matplotlib`.

Paths to the models are read from environment variables, with the Eagle paths as defaults:

| Variable | Meaning |
|---|---|
| `PROMAT_BASE` | Gemma 4 12B instruction model (base of the `finetune_lora` notebook) |
| `PROMAT_MODEL` | the fine-tuned checkpoint used for the absorber search (merged adapter after 30 preference steps) |
| `PROMAT_ADAPTER` | optional adapter on top of `PROMAT_MODEL`, e.g. `../results/02_lora_sample` |
| `EQUFLASH_HOME` | folder with `GGNN/` (https://github.com/SamsungDS/GGNN) and `ckpt/equflashv2-45M-oam.pt` |

The fine-tuned checkpoint (23 GB) is not part of this repository. No notebook needs a Materials Project API key; the MP data come from the public release files.
