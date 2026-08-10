"""Provenance keys for the artifacts borgonovo writes.

A profile ``.npz`` used to record what the spectra were and nothing about
what produced them: not the backend, not the checkpoint, not the config,
not the code version. That is a real problem on a host carrying six
near-identical 577 MB checkpoints and two live borgonovo checkouts --
the published seven-protein panel table turned out to have come from a
*nested, untracked* clone, and the only reason that was discoverable is
the ``Executed Command:`` line in a log file that sits beside the data
and is trivially separated from it.

This module builds a flat ``str -> str`` record that any backend can
splash into its output. Everything is a plain string because
:func:`borgonovo.assembly.load_profiles` opens profiles with
``allow_pickle=False``; it reads its keys by name and never validates the
key set, so extra keys are both backward- and forward-compatible -- an
older reader simply ignores them.

Identify inputs by **content**, not by path: ``model_sha256`` is the point
of the exercise, since six checkpoints differ in name and not much else.
"""

from __future__ import annotations

import hashlib
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, Mapping, Optional

#: Bumped if the meaning of a key changes. Readers should tolerate any
#: value, including one they do not know.
SCHEMA = "1"

PREFIX = "prov_"

#: Environment variables a container runtime sets to name itself.
_IMAGE_ENV = (
    "BORGONOVO_IMAGE",
    "APPTAINER_NAME",
    "SINGULARITY_NAME",
    "SINGULARITY_CONTAINER",
)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    """Content hash of a file, or ``""`` if it cannot be read.

    Streamed: checkpoints here are ~577 MB and hashing one costs about a
    second, which is nothing next to a profiling run.
    """
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(chunk), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return ""


def git_commit(path: str) -> str:
    """Commit of the work tree containing ``path``, ``""`` if unknown.

    Appends ``+dirty`` when the tree has uncommitted changes, because a
    commit id that silently ignores local edits is worse than no id.
    """
    try:
        d = path if os.path.isdir(path) else os.path.dirname(path)
        rev = subprocess.run(
            ["git", "-C", d or ".", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if rev.returncode != 0:
            return ""
        commit = rev.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", d or ".", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            commit += "+dirty"
        return commit
    except (OSError, subprocess.SubprocessError):
        return ""


def _image() -> str:
    for var in _IMAGE_ENV:
        val = os.environ.get(var)
        if val:
            return f"{var}={val}"
    return ""


def record(
    *,
    backend: str,
    model: Optional[str] = None,
    config: Optional[str] = None,
    max_charge: Optional[int] = None,
    extra: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Provenance for one artifact, as ``prov_``-prefixed strings.

    ``max_charge`` should be the value that was actually *in force*, not
    the one the user asked for: a backend may override the flag from its
    own environment, and the effective value is what a reader needs.
    """
    from . import __version__

    here = os.path.dirname(os.path.abspath(__file__))
    out = {
        "schema": SCHEMA,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "borgonovo_version": __version__,
        "borgonovo_commit": git_commit(here),
        "borgonovo_path": here,
        "backend": backend,
        # The command line has until now been the only provenance that
        # existed, and it lived in a separate log file. Put it in the
        # artifact, where it cannot be separated from the data.
        "argv": " ".join(sys.argv),
        "image": _image(),
    }
    if model:
        out["model_path"] = str(model)
        out["model_sha256"] = sha256_file(str(model))
    if config:
        out["config_path"] = str(config)
        out["config_sha256"] = sha256_file(str(config))
    if max_charge is not None:
        out["max_charge_effective"] = str(max_charge)
    for k, v in (extra or {}).items():
        out[k] = str(v)
    return {PREFIX + k: str(v) for k, v in out.items()}


def read(npz) -> Dict[str, str]:
    """Provenance carried by an open ``.npz`` (or a path), ``{}`` if none.

    Accepts anything with ``.files``/``__getitem__``, so it works on an
    ``NpzFile`` as well as a path.
    """
    import numpy as np

    close = False
    if isinstance(npz, (str, os.PathLike)):
        npz = np.load(npz, allow_pickle=False)
        close = True
    try:
        return {
            k[len(PREFIX) :]: str(npz[k])
            for k in npz.files
            if k.startswith(PREFIX)
        }
    finally:
        if close:
            npz.close()
