# V11 HPO-Lite 4×2: local prelaunch acceptance (2026-12-05)

> **Historical scope notice (2026-12-05):** Any training budget, launch instruction or receipt described below belongs to its original configuration. The active [380-only paired plan](CURRENT_STATE.md) supersedes it; no reuse as authorization or Stage 0 for the paired schedule. Engineering and frozen historical evidence remain valid within their original scope.


**Result:** the isolated Gen 2 / HPO-Lite integration passed the source-bound local RTX 4060 Laptop Stage 0. The formal 480-epoch campaign was not started. This is an engineering receipt summary, not a PXRD accuracy result or an execution authorization.

## Frozen training design

- Eight candidates: architectures A0–A3 at both the matched anchor λ = 25.7305 and λ = 12. Rank at the exact 10-, 20-, and 50-epoch checkpoints using unrounded mean Macro-F1 on the same six frozen simulated Validation profiles; break exact ties by fixed candidate ID.
- HPO budget: `8×10 + 4×(20−10) + 2×(50−20) = 180` parent epochs. Final budget: three fresh 100-epoch seeds (20261106, 20261107, 20261108), for 480 total. Prior pilot credit: 0 epochs.
- Training and preparation did not access or score the held-out synthetic Test or RRUFF-Cu1011 sets.

## Verified evidence

| Check | Result |
| --- | --- |
| CPU tests for the new path | 19 passed. Covered equal-exposure advancement, exact-rung scoring, resume accounting, checkpoint and evidence identity, and refusal of absent or invalid authorization. |
| Existing regression subset after the changes | 58 passed; 2 skipped with CUDA masked. |
| Actual target smoke and resume | Two bounded GPU processes on the same RTX 4060 Laptop completed optimizer steps 8 and 16 under the same checkpoint contract, using the full six-profile simulated Validation set (23,245 parents per profile). |
| Formal launch gate | The actual entry refused to start without explicit approval and Stage 0 evidence; it did not create a formal study. The training CLI rejected an attempted holdout input argument. |
| Budget estimate | 33.6–39.3 hours including 30% reserve for the 180+300 training epochs and in-training Validation, using the previously measured per-architecture Gen 2 rates. This is not a measured 480-epoch runtime and excludes final Test/RRUFF scoring. |

The local Stage 0 receipt passed an independent readback of its underlying logs and current source fingerprint. The unpublished receipt SHA-256 is `923a9074c6d3a0e737a05fa0f4fc65c27ccfd12281b78b1312d5d3023edd547d`; its isolated source identity is `b1960b5f332f044483c318821dbc0f382f428cfe71f5c62d51c25cd148ffd512`. Raw device metadata, logs, checkpoints, and local paths are not published.

**Repository boundary:** this note records acceptance for the specific isolated local source above. It does not merge the implementation or promote the generated research state on `main`. Formal execution remains deferred pending a separate, explicit bounded campaign approval. No formal HPO trials, final-training runs, or held-out scores are reported here.
