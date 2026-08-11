#!/usr/bin/env python
"""Information-parity ablation (protocol section 8).

borgonovo consumes a full per-step softmax over the token vocabulary plus
precursor mass. ALPS's input format carries an argmax residue string, one
scalar confidence per residue, and no mass field at all. Any accuracy
margin could therefore be a richer-interface effect rather than a better
assembly algorithm.

This script rebuilds each profile as the ALPS-EQUIVALENT reconstruction:

    p(argmax residue) = conf
    remaining (1 - conf) spread UNIFORMLY over the other residue tokens

which is literally the information ALPS was handed. Re-running borgonovo
unchanged on the degraded profiles splits the margin:

    full softmax - degraded  = share from the richer input
    degraded     - ALPS      = share from the assembly algorithm

Usage:
    python degrade_profiles.py IN.npz OUT.npz
"""
from __future__ import annotations

import argparse

import numpy as np

PER_READ = (
    "lengths", "peak_file", "scan_id", "precursor_mz",
    "precursor_charge", "precursor_mass",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("in_npz")
    ap.add_argument("out_npz")
    ap.add_argument("--keep-mass", action="store_true",
                    help="keep precursor mass (default keeps it; use "
                         "--drop-mass to also blind borgonovo to mass)")
    ap.add_argument("--drop-mass", action="store_true",
                    help="also zero the precursor mass, matching ALPS's "
                         "complete blindness to it")
    args = ap.parse_args()

    d = np.load(args.in_npz, allow_pickle=False)
    P = d["profiles_concat"].astype(np.float64)
    vocab = [str(t) for t in d["vocab_tokens"]]

    # Residue tokens are those whose label starts with an upper-case letter;
    # stop/pad and standalone N-term modifications are not residues and must
    # not receive probability mass.
    is_res = np.array([bool(t) and t[0].isalpha() and t[0].isupper()
                       for t in vocab])
    n_res = int(is_res.sum())
    if n_res < 2:
        raise ValueError("could not identify residue tokens in vocab")

    arg = P.argmax(axis=1)
    conf = P.max(axis=1)

    Q = np.zeros_like(P)
    # Spread the residual uniformly over the OTHER residue tokens only.
    spread = (1.0 - conf) / (n_res - 1)
    Q[:, is_res] = spread[:, None]
    rows = np.arange(P.shape[0])
    Q[rows, arg] = conf
    # Non-residue columns stay at zero; renormalise defensively.
    Q /= Q.sum(axis=1, keepdims=True)

    out = {k: d[k] for k in d.files if k != "profiles_concat"}
    out["profiles_concat"] = Q.astype(P.dtype)
    if args.drop_mass:
        out["precursor_mass"] = np.zeros_like(d["precursor_mass"])

    np.savez_compressed(args.out_npz, **out)
    print(f"{args.in_npz}: degraded {P.shape[0]} steps, "
          f"{n_res} residue tokens, mass "
          f"{'dropped' if args.drop_mass else 'kept'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
