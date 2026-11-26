# Official DID code (unmodified)

Everything in this folder is copied **verbatim** from the official implementation of
*A Difference-in-Difference Approach to Detecting AI-Generated Images* (CVPR 2026):

- Repo: https://github.com/Qixinyi1122-lucky/DID
- Commit: `317b36fc99b5d6b2c22f1854a393b9a757c8bdc7`
- Source path: `reconstruct/guided_diffusion/` → `official_did/guided_diffusion/`
- `LICENSE` and `THIRD_PARTY_NOTICES.md` are theirs too. The code is OpenAI guided-diffusion (MIT), modified by the DID authors.

Do not edit these files. The DID authors' changes to OpenAI guided-diffusion are:
- the `real_step` argument in the DDIM loops;
- a torch-only `dist_util`;
- `load_data_for_reverse`.

The reconstruction errors depend on these changes, and the byte-identical check depends on the files staying untouched.

My own code is in `project/`, and it imports this package as `guided_diffusion`.
