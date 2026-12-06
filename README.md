# Selective Fusion of Super-Resolved Images Based on Low-Resolution Patch Features and Its Performance Analysis

Research code and archived result reproduction for an undergraduate thesis on SRCNN and CARN (DIV2K bicubic x4).

## Main results (final 60 images)

| Method | Mean Y-PSNR gain over CARN (dB) |
|---|---:|
| Practical Sobel rule | 0.000000 |
| Fixed blend (3:97) | +0.000770 |
| LR32 binary oracle (HR-informed) | +0.004156 |
| LR32 convex oracle (HR-informed) | +0.021707 |

The investigated LR Sobel rule did not exploit the available local complementarity under the evaluated conditions. The oracle results are diagnostic, not deployable methods.

## Repository layout

- `scripts/`, `evidence/`: validated manuscript-result reproduction on CPU.
- `colab_workflow/`: selected original training, inference and evaluation source; historical archive, not an independently verified end-to-end pipeline.
- `docs/COLAB_WORKFLOW.md`: original GPU workflow, required assets and known gaps.
- `docs/CODE_SELECTION.tsv`: retained/excluded source inventory.

## Reproduce the reported results

This public reproduction package reproduces Tables II–IV, Figures 1, 2, 4 and 5, and the lowest-decile analysis from archived numerical outputs for the DIV2K bicubic ×4 experiment. It includes the dated experiment plan, frozen settings, split and fold manifests, development oracle summaries, image and patch SSEs for both masks, and the Sobel patch CSV archive. Image-derived visual evidence is not distributed. Figure 3 is optional and requires a separately obtained, rights-authorized local copy of the original archived PDF.

From the extracted folder, install the listed Python dependencies and run the scripts:

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_tables.py
python scripts/render_figures_1_2_3_5.py
python scripts/render_figure_4.py
python scripts/Analyze_Complementarity.py evidence/final_evidence.zip generated/complementarity.json
```

The commands write tables, figures, and the retrospective lowest-decile comparison under `generated/`. Table III uses the original paired image resamples. Table IV recalculates both coefficient estimates and both image-clustered intervals for each outcome. Table II uses full-precision values under both masks. The default figures use the saved development gains, the Sobel CSV, and archived convex and binary oracle results. To render Figure 3 only if you have the relevant permission and original archived PDF, run `python scripts/render_figures_1_2_3_5.py --fig3-source /path/to/0843_oracle_context_contrast.pdf`. Display rounding in the Word tables can differ from the CSV.

To verify the contents in a shell with GNU coreutils, run `sha256sum -c SHA256SUMS` from the extracted folder.

The aggregate analysis above runs on CPU and starts from stored predictions' error statistics. It does not train SRCNN or rerun CARN. To recompute patch Sobel values from LR PNGs, install PyTorch separately, obtain the original official DIV2K bicubic ×4 validation archive, and run:

```bash
python scripts/Analyze_Sobel_Error_Association.py evidence/final_evidence.zip /path/to/DIV2K_valid_LR_bicubic_X4.zip --out generated/sobel_from_lr
```

The command verifies each LR PNG against the frozen manifest. The original training and inference workflow is archived in the project materials. Re-running that workflow requires the official DIV2K files and the matching checkpoint assets.

## Publication and third-party materials

Official dataset: https://data.vision.ee.ethz.ch/cvl/DIV2K/
Official CARN source: https://github.com/nmhkahn/CARN-pytorch

This package contains numerical analysis records and original research code, not dataset images, archived image-derived visual evidence, or model checkpoints. DIV2K is provided for academic research; image copyright remains with the original owners. The upstream CARN software has its own MIT license. Obtain external assets from the official sources and observe applicable terms. No third-party license is granted by this README.


**Asset update (2026-12-06):** the original SRCNN and CARN checkpoints were recovered and verified against the frozen hashes. They remain separate from this code-only repository; see docs/ASSET_VERIFICATION.md (or ASSET_VERIFICATION.md within docs).

**Training-history update:** the three original split manifests, subset selection, epochs 1–8 validation and selection, and original development cache manifest have been recovered and verified. See docs/TRAINING_HISTORY_VERIFICATION.md (or TRAINING_HISTORY_VERIFICATION.md within docs). The initial full/checkpoint_selection.json is still not supplied. The recovered subset selection identifies epoch 100, but the actual full epoch-1 checkpoint records 1,100 initial updates and a different initialization hash; the exact initial weight file is not recovered. This does not affect the archived-result reproduction.
