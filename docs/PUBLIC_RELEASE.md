# Public reproduction package

All archived raster images and PDFs were conservatively excluded from the public package, including nested ZIP copies. Numerical records are unchanged. All five figures and Tables II–IV are reproduced by default. Revised Figure 3 uses only archived coordinates and patch SSE. No data or checkpoint binaries are included. The historical checksum list is retained only for provenance and is not the public-package manifest.

Removed files:
- `evidence/Sobel_Error_Association_Results.zip::sobel_bin_win_rate.png`
- `evidence/Sobel_Error_Association_Results.zip::sobel_relative_error.png`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/0841_boundary_profile.pdf`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/0841_boundary_profile.png`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/0843_oracle_context_contrast.pdf`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/0843_oracle_context_contrast.png`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/0843_oracle_opportunity.pdf`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/0843_oracle_opportunity.png`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/final60_gains_ci.pdf`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/final60_gains_ci.png`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/final60_mean_psnr.pdf`
- `evidence/final_evidence.zip::outputs/final_stability_v1/figures/final60_mean_psnr.png`
- `evidence/final_evidence.zip::outputs/stability_epoch7_lr1e4_v1/training_validation_curves.pdf`
- `evidence/final_evidence.zip::outputs/stability_epoch7_lr1e4_v1/training_validation_curves.png`
- `evidence/outputs/final_stability_v1/figures/0841_boundary_profile.pdf`
- `evidence/outputs/final_stability_v1/figures/0841_boundary_profile.png`
- `evidence/outputs/final_stability_v1/figures/0843_oracle_context_contrast.pdf`
- `evidence/outputs/final_stability_v1/figures/0843_oracle_context_contrast.png`
- `evidence/outputs/final_stability_v1/figures/0843_oracle_opportunity.pdf`
- `evidence/outputs/final_stability_v1/figures/0843_oracle_opportunity.png`
- `evidence/outputs/final_stability_v1/figures/final60_gains_ci.pdf`
- `evidence/outputs/final_stability_v1/figures/final60_gains_ci.png`
- `evidence/outputs/final_stability_v1/figures/final60_mean_psnr.pdf`
- `evidence/outputs/final_stability_v1/figures/final60_mean_psnr.png`
- `evidence/outputs/stability_epoch7_lr1e4_v1/training_validation_curves.pdf`
- `evidence/outputs/stability_epoch7_lr1e4_v1/training_validation_curves.png`

Verification: all four default reproduction commands executed successfully. Tables II–IV and lowest_decile.json match the locally supplied generated archive byte-for-byte; complementarity JSON values match the archived analysis. Figures 1, 2, 4 and 5 regenerated; rendering on a different platform may change raster pixels. The initial public run omitted Figure 3; the revised public version replaces it with numerical-only visualization. No GPU inference or training was repeated.

Revised Figure 3: selected patch LR box [32,320,64,352], CARN SSE 0.04761928013393718, SRCNN SSE 0.002221860992463409; maximal absolute saving 0.04539741914147377 (95.33% reduction).

Revised package verification: default commands regenerated all five figures and all three reported result tables. Tables and lowest-decile JSON match the user-provided files byte-for-byte; complementarity values match; Figures 1, 2, 4, 5 match the previous verification renders pixel-for-pixel. Figure 3 uses patch coordinates and numerical SSE only.
