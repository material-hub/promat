# Generator benchmark: solar absorber prompts

This folder turns the absorber search of the paper into a benchmark for crystal generators. Every generator answers the same 21,568 prompts, and every answer passes through the same screening. The paper compares three generators (Table I, Supplementary Note 12 and Table S12).

| Stage | Final model | SFT checkpoint | Prototype substitution |
|---|---:|---:|---:|
| Structures | 21,539 | 21,558 | 17,622 |
| Valid | 14,928 | 12,029 | 15,981 |
| Within 0.05 eV/atom of the EquFlashV2 hull | 1,805 | 1,298 | 2,024 |
| Absent from Materials Project, Alex-MP-20 and LeMat-Bulk | 1,112 | 803 | 1,522 |
| Absent from Alexandria and OQMD as well | 694 | 488 | 1,238 |
| Unique | 464 | 341 | 967 |
| New compositions on known frameworks | 110 | 92 | 603 |
| New polymorphs | 169 | 129 | 219 |
| New prototypes | 185 | 120 | 145 |
| New polymorphs and prototypes | 354 | 249 | 364 |
| Chemical formulas of the new polymorphs and prototypes | 167 | 132 | 210 |

- **Final model**: PROMAT after supervised fine-tuning, expert iteration and preference optimization (release v1.0).
- **SFT checkpoint**: the supervised checkpoint at step 4,200, which started expert iteration, sampled with the settings and seeds of the final model.
- **Prototype substitution**: the prompted elements placed into Materials Project crystals of the prompted space group (rule below).

The new polymorphs and prototypes of the final model share 78 chemical formulas with those of the SFT checkpoint and 43 with those of prototype substitution. All three generators give *Cmcm* SrZrS₃ (`polymorph_02726`, `polymorph_02722` and `polymorph_02717` in the three answer files). Each generator was sampled once, so the counts carry no estimate of the variation between runs.

## Files

| File | Content |
|---|---|
| `prompts.jsonl.gz` | The 21,568 prompts: `id`, `set` (polymorph or family), `prompt_row`, `family`, `chemsys`, `prompt`, `seed` (eight seeds per prompt) and `gap_sentence_in_prompt` |
| `../data/generated_answers.jsonl.gz` | Answers of the final model |
| `answers_sft.jsonl.gz` | Answers of the SFT checkpoint: `answer` (the text), `decoded`, `valid`, `formula`, `equflash_ehull_eV_atom`, `equflash_relaxed_cif` and `new` |
| `answers_substitution.jsonl.gz` | Prototype substitution: `template_mp_id`, `template_formula` and `element_assignment`, then the same columns |
| `screening_final.csv`, `screening_sft.csv`, `screening_substitution.csv` | One row per structure within 0.05 eV/atom of the EquFlashV2 hull: the two database flags, `follows_prompt`, `unique`, `class` and `duplicate_of` |
| `results.csv` | The table above |
| `score.py` | Counts every row of the table from these files |

```
python benchmark/score.py
```

## Scoring another generator

1. Answer every row of `prompts.jsonl.gz` once. The rows repeat each prompt with eight seeds.
2. Relax each valid structure with EquFlashV2 and compute its energy above the hull, as in the `equflash_hull` notebook.
3. For the structures within 0.05 eV/atom of the hull, match against Materials Project, Alex-MP-20, LeMat-Bulk, Alexandria and OQMD, group the duplicates and assign the class, as in the Methods of the paper and the `structure_matching` notebook. Write the columns of `screening_final.csv`.
4. Add the column to the table:

```
python benchmark/score.py mymodel=my_answers.jsonl.gz,my_screening.csv
```

## Prototype substitution rule

For each prompt, the templates are the ordered Materials Project crystals (database version 2025-09-25) of the prompted space group with at most 40 sites. A prompt that states a composition takes templates of the same anonymous formula, and a prompt that states an element set takes templates with the same number of elements. The prompted elements replace the template elements through the assignment with the smallest summed difference in Mendeleev number. The templates are ranked by this sum, then by their energy above the hull. Templates with the prompted chemistry and repeated frameworks are left out. Each of the eight attempts of a prompt takes the next template when one remains, and the cell volume is the sum of the elemental atomic volumes. The templates come from the Materials Project (CC BY 4.0), and each row names its template.
