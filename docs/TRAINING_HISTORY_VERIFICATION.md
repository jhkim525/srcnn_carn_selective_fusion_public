# Training-history verification (2026-12-06)

Seven additional original JSON records were recovered. The 10-image training subset is 0001–0010; the 780-image full training split is 0001–0780; both use 0781–0800 for checkpoint selection. The development set is 0801–0840, excluding the final 0841–0900 set. All IDs match the recorded assignments.

Recomputed mean Y-PSNR from the per-image SSE and baseline valid-pixel counts: subset checkpoint epoch 100, 28.899676868604608 dB (best of 11 candidates); full training epoch 7, 29.12721329523323 dB (best of eight candidates); gain over epoch 2, 0.09113959893051415 dB. All eight full-epoch file hashes match the validation records, and the two selected checkpoint copies match their source hashes. The historical development cache uses the epoch 2 checkpoint (not the final checkpoint), and its SRCNN and CARN hashes match the recovered models and development split.

The historical full/checkpoint_selection.json itself was not supplied; the epoch-2 weights and their validation record were verified independently. The supplied checkpoint_selection.json belongs to subset_10, not full. Cached tensors were not supplied, so their recorded individual hashes cannot be independently verified. The final model, final configuration and aggregate analysis remain unchanged. No GPU inference or retraining was performed.

The original JSON files are preserved under evidence/data and evidence/outputs. No dataset archives, cached tensors, or model weights are added to this code package.

Additional provenance check: the full epoch-1 checkpoint records an initial SHA-256 of 85481a88b623f27e7b3dfd1ae27c2e9bcfb2a24977cff50f7cb2c8a84bd8110e and 1,100 updates, whereas the recovered subset selected copy matches epoch 100 (SHA-256 4a107c350be3f98b1eca98ecdaaf6b8328220c1a2c50aa54aa348ca560e67545). No supplied checkpoint matches the recorded initial hash. These are distinct records; exact initialization is unverified. Final model hashes and numerical results are unaffected.
