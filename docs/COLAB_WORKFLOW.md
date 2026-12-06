# Historical training and inference source (not a clean-run pipeline)

The original Colab workflow is retained in `colab_workflow/`. Its code is unchanged; notebook outputs and unnecessary cells are removed. Standalone scripts may depend on earlier notebook globals; do not run every script alphabetically.

## Prerequisites and original sequence

- Mount Google Drive and create a separate working directory at the original path `/content/drive/MyDrive/SRCNN_CARN` (do not overwrite a prior run). Original code also uses temporary `/content/` paths.
- Obtain official DIV2K train and validation HR and bicubic x4 LR archives using the original download scripts. Do not include raw dataset archives in Git.
- Use CARN commit `40d3514f81cccd680d846cd5ab07af35f2c8e0e2` and checkpoint SHA-256 `85a9dd798c164f7fc1d2c303de3b5780dbb732097144f9560f1ccb5105f67cbc`. The project recorded the commit and digest; the exact remote commit URL was not independently opened in the final verification. See evidence/CARN_Provenance.md.
- The ten-image initial training and continuation are retained because the selected subset checkpoint initializes full training. The original two-epoch model also initializes the historical development cache used by later analyses.
- Original full training reached eight epochs; the supplied notebook contains cells for epochs 1, 2 and 3, not a verified reconstruction of epochs 4–8. The preserved generic train_srcnn_full_epoch.py supports advancing a completed epoch; using it to recreate epochs 4–8 is a candidate procedure, not a verified replay. Exact archived checkpoints (especially selected epoch 7) are required to resume with the recorded hashes. The subsequent stability run starts from epoch 7 and trains ten more epochs with LR 1e-4.
- The final SRCNN file is `checkpoints/stability_epoch7_lr1e4_v1/best.pt`; SHA-256 `2db99d179185190fcd5b20686c30e7aba034313616d177dae7b54c85a94f8431`. These files were absent from the first source archive but recovered and verified from a separate Drive archive on 2026-12-06. See ASSET_VERIFICATION.md. Guards intentionally reject mismatched hashes.
- Retained boundary checks generate the 6/96-pixel evaluation mask record. The earlier development oracle/blend scripts create the development cache and five-fold manifest consumed by later code. These are prerequisites, not new final results.
- Run the stability development oracle (LR32, LR16, pixel), fixed blend and Sobel cross-validation, freeze settings, run evaluator checks, prepare final data and evaluate. Keep the 40 rule-search images separate from the 60 final images.
- Historical median-rule analysis and exploratory spatial blending are separate from the frozen final evaluation. FSRCNN exploration is excluded.
- The supplementary Sobel re-analysis uses the separate root script `scripts/Analyze_Sobel_Error_Association.py`, with the official LR archive and original evidence ZIP.

## Verification scope

The preserved GPU code was syntax-checked, not rerun. Original archived GPU environment: Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0 (as recorded in run_environment.json). Checkpoint-dependent steps cannot be validated without the original assets. Do not describe this as end-to-end reproducible. The repository-root CPU reproduction is independently tested.


**Asset update (2026-12-06):** the original SRCNN and CARN checkpoints were recovered and verified against the frozen hashes. They remain separate from this code-only repository; see docs/ASSET_VERIFICATION.md (or ASSET_VERIFICATION.md within docs).

**Training-history update:** the three original split manifests, subset selection, epochs 1–8 validation and selection, and original development cache manifest have been recovered and verified. See docs/TRAINING_HISTORY_VERIFICATION.md (or TRAINING_HISTORY_VERIFICATION.md within docs). The initial full/checkpoint_selection.json is still not supplied; this does not affect the archived-result reproduction.
