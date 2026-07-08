"""Make the repository root importable during test collection.

The numpy-only CI job (``.github/workflows/ci.yml``) runs the assembly
tests without ``pip install``-ing borgonovo, and invokes the bare
``pytest`` console script (which, unlike ``python -m pytest``, does not
put the working directory on ``sys.path``). Without the package on the
path every test errors at collection with ``No module named
'borgonovo'``. pytest imports this top-level conftest before collecting
any test module, so inserting the repo root here fixes the import for
both the source-tree checkout in CI and local runs, while installing
nothing (the numpy-only invariant is preserved). An installed borgonovo
still shadows this via the normal import machinery.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
