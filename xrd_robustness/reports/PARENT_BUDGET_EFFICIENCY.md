# Parent-Structure Sample Efficiency Study

This supplementary study evaluates how Dynamic JS (`λ = 60`) compares to Dynamic ERM across four nested training-set sizes drawn from the 14,060-structure seven-crystal-system benchmark (`9,842` Train / `2,109` Validation / `2,109` simulated Test).

![Simulated data-efficiency comparison across training parent-crystal budgets](../figures/figure_5_parent_budget_efficiency.png)

## Experimental Setup

- **Training budgets:** Four stratified nested Train subsets of **984**, **2,460**, **4,921**, and **9,842** unique parent crystals (`manifests/parent_budget_efficiency/parent_subsets.v1.json`, selection seed `20261013`).
- **Matched training:** At each budget and across **5 training seeds** (`20260711`–`20260715`, 40 runs total), Dynamic ERM and Dynamic JS share initial weights, batch order, and the same two perturbed simulated views per optimizer step (`49,280` steps, batch size `16`, AdamW `lr = 1e-4`, `wd = 1e-4`).
- **Primary metric:** Mean Macro-F1 across six single-factor simulated OOD profiles averaged over three fixed evaluation seeds. Because the simulated Test split was also used in the main study, this is a post-main supplementary analysis rather than an untouched confirmatory test.

## Main Results

| Train parents | Seeds | Dynamic ERM OOD Macro-F1 | Dynamic JS OOD Macro-F1 | Paired Δ (JS − ERM) | 95% paired CI | Positive pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 984 | 5 | 0.4316 ± 0.0044 | 0.4876 ± 0.0039 | +0.0561 ± 0.0069 | [0.0509, 0.0615] | 5 / 5 |
| 2,460 | 5 | 0.5193 ± 0.0036 | 0.5710 ± 0.0080 | +0.0517 ± 0.0074 | [0.0458, 0.0573] | 5 / 5 |
| 4,921 | 5 | 0.5935 ± 0.0041 | 0.6361 ± 0.0059 | +0.0426 ± 0.0066 | [0.0370, 0.0476] | 5 / 5 |
| 9,842 | 5 | 0.6459 ± 0.0065 | 0.6999 ± 0.0050 | +0.0540 ± 0.0085 | [0.0477, 0.0603] | 5 / 5 |

## Interpretation & Limitations

- Dynamic JS outperforms Dynamic ERM at every training-set size (`5/5` seeds positive at all four budgets, with `+4.26` to `+5.61 pp` paired OOD Macro-F1 gains).
- **Caution on data-saving claims:** Although 50% Dynamic JS (`0.6361`) approaches 100% Dynamic ERM (`0.6459`), strict paired uncertainty testing does not establish a formal parent-structure reduction claim (`no_supported_parent_saving`). Same-budget gains should be reported separately from measured structure savings.

## Machine-Readable Data & Configuration

- Config: [`../configs/parent_budget_efficiency.v1.json`](../configs/parent_budget_efficiency.v1.json)
- Aggregated results: [`parent_budget_efficiency/results.json`](parent_budget_efficiency/results.json)
- Paired seed deltas: [`parent_budget_efficiency/paired_deltas.csv`](parent_budget_efficiency/paired_deltas.csv)
- Per-seed metrics: [`parent_budget_efficiency/per_seed_metrics.csv`](parent_budget_efficiency/per_seed_metrics.csv)
