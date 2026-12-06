# Package verification

- 52 of 80 original Python scripts retained in colab_workflow/scripts, byte-for-byte identical.
- 55 of 93 original notebook code cells retained, source unchanged; outputs and metadata removed.
- All included Python files and retained code cells parsed by Python AST.
- Both archived evidence ZIPs passed CRC checks.
- Root reproduction scripts executed: Table II–IV and lowest-decile JSON identical to the previously verified supplement outputs; five regenerated PNG figures pixel-identical.
- Analyze_Complementarity.py run on evidence/final_evidence.zip; JSON identical to the archived complementarity analysis.
- Common personal path and credential pattern scan found no matches in included text files or text entries of the two evidence ZIPs. This is not a guarantee of absence of all private content.
- No GPU training or inference was rerun. At initial verification the checkpoints and DIV2K archives were not supplied. Checkpoints have since been recovered; see ASSET_VERIFICATION.md.
- Original research project, manuscript and poster unchanged.


**Asset update (2026-12-06):** the original SRCNN and CARN checkpoints were recovered and verified against the frozen hashes. They remain separate from this code-only repository; see docs/ASSET_VERIFICATION.md (or ASSET_VERIFICATION.md within docs).

Historical tests above refer to the private full archive, not this public subset. Public package excludes archived image/PDF files including nested copies; The revised Fig. 3 is rendered from numerical patch records without image assets. See PUBLIC_RELEASE.md.
