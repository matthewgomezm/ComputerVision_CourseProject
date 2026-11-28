"""Reproduction of DID (Qi et al., CVPR 2026) + custom classifiers.

Importing this package puts ``official_did/`` on ``sys.path`` so the unmodified
official packages are importable as ``guided_diffusion`` and ``common``.
"""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
OFFICIAL_DID = os.path.join(REPO_ROOT, "official_did")
if OFFICIAL_DID not in sys.path:
    sys.path.insert(0, OFFICIAL_DID)
