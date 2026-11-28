# Official DID code (unmodified)

Everything in this folder is copied **verbatim** from the official implementation of
*A Difference-in-Difference Approach to Detecting AI-Generated Images* (CVPR 2026):

- Repo: https://github.com/Qixinyi1122-lucky/DID
- Commit: `317b36fc99b5d6b2c22f1854a393b9a757c8bdc7`
- Source paths:
  - `reconstruct/guided_diffusion/` → `official_did/guided_diffusion/`: the diffusion reconstruction
  - `common/` → `official_did/common/`: the detector's dataset/transforms, metrics, ResNet-50, early stopping
- `LICENSE` and `THIRD_PARTY_NOTICES.md` are theirs too. The code is OpenAI guided-diffusion (MIT), modified by the DID authors.

`project/` calls the following functions from `common/` directly:
- `datasets.create_dataloader`
- `eval.get_val_cfg`, `eval.validate`, `eval.metrics`
- `utils.get_network`
- `earlystop.EarlyStopping`

`common/config.py` is included only for reference. It parses `sys.argv` at import time, so `project/` never imports it; `tests/test_classifier.py` checks that our configs match its defaults.

Do not edit these files. The DID authors' changes to OpenAI guided-diffusion are:
- the `real_step` argument in the DDIM loops;
- a torch-only `dist_util`;
- `load_data_for_reverse`.

The reconstruction errors depend on these changes, and the byte-identical check depends on the files staying untouched.

My own code is in `project/`. Importing `project` puts this folder on `sys.path`, so these packages import as `guided_diffusion` and `common`.
