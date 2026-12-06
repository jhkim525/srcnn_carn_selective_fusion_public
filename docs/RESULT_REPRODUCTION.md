# SRCNN and CARN thesis reproduction materials

This public reproduction package reproduces Tables II–IV, Figures 1, 2, 4 and 5, and the lowest-decile analysis from archived numerical outputs for the DIV2K bicubic ×4 experiment. It includes the dated experiment plan, frozen settings, split and fold manifests, development oracle summaries, image and patch SSEs for both masks, and the Sobel patch CSV archive. Image-derived visual evidence is not distributed. Figure 3 is optional and requires a separately obtained, rights-authorized local copy of the original archived PDF.

From the extracted folder, install the listed Python dependencies and run the scripts:

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_tables.py
python scripts/render_figures_1_2_3_5.py
python scripts/render_figure_4.py
```

The commands write tables, figures, and the retrospective lowest-decile comparison under `generated/`. Table III uses the original paired image resamples. Table IV recalculates both coefficient estimates and both image-clustered intervals for each outcome. Table II uses full-precision values under both masks. The default figures use the saved development gains, the Sobel CSV, and archived convex and binary oracle results. To render Figure 3 only if you have the relevant permission and original archived PDF, run `python scripts/render_figures_1_2_3_5.py --fig3-source /path/to/0843_oracle_context_contrast.pdf`. Display rounding in the Word tables can differ from the CSV.

To verify the contents in a shell with GNU coreutils, run `sha256sum -c SHA256SUMS` from the extracted folder.

The aggregate analysis above runs on CPU and starts from stored predictions' error statistics. It does not train SRCNN or rerun CARN. To recompute patch Sobel values from LR PNGs, install PyTorch separately, obtain the original official DIV2K bicubic ×4 validation archive, and run:

```bash
python scripts/Analyze_Sobel_Error_Association.py evidence/final_evidence.zip /path/to/DIV2K_valid_LR_bicubic_X4.zip --out generated/sobel_from_lr
```

The command verifies each LR PNG against the frozen manifest. The original training and inference workflow is archived in the project materials. Re-running that workflow requires the official DIV2K files and the matching checkpoint assets.
