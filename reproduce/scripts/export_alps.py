#!/usr/bin/env python
"""Export borgonovo profile ``.npz`` reads to the ALPS input CSV format.

ALPS (Tran et al. 2016, Sci Rep srep31730) parses its input POSITIONALLY,
discarding the header line:

    col0  scan id
    col1  peptide (mods in parentheses, e.g. ``M(+15.99)``)
    col2  space-separated per-residue confidence, one token per residue
    col3  intensity/area (must be non-empty)

The critical design point is the confidence encoding. Measured on ALPS's
own 2016 input (``Data_Human_Light/peptides_0.csv``, 370256 residues) the
PEAKS local-confidence distribution has min 5, ZERO residues at 0 and
ZERO at <=2. ALPS weights each k-mer by a geometric mean of per-residue
confidence, which a single near-zero factor annihilates, while raw
softmax routinely emits ~1e-9. Feeding raw softmax is therefore out of
regime and cripples ALPS for reasons unrelated to its assembly
algorithm. See ``paper/protocols/alps_baseline.md`` section 4.

Usage:
    python export_alps.py OUT.csv PROFILE.npz [PROFILE.npz ...] \
        --conf-scale alc-floor5 --max-charge 4 --manifest OUT.manifest.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from typing import List, Sequence

import numpy as np

from borgonovo.assembly import _base_residue, load_profiles

CONF_SCALES = ("alc-floor5", "alc-floor1", "alc-raw", "alc-quantile", "unit")
INTENSITIES = ("one", "meanconf", "sumconf")


def peaks_alc_quantiles(reference_csv: str) -> np.ndarray:
    """Sorted per-residue ALC values from a real PEAKS export, used as the
    target distribution for ``--conf-scale alc-quantile``."""
    vals: List[int] = []
    with open(reference_csv, newline="") as fh:
        rdr = csv.reader(fh)
        next(rdr, None)
        for row in rdr:
            if len(row) > 2 and row[2].strip():
                vals.extend(int(x) for x in row[2].split())
    if not vals:
        raise ValueError(f"no confidence values parsed from {reference_csv}")
    return np.sort(np.asarray(vals, dtype=np.float64))


def encode_conf(
    conf: np.ndarray, scale: str, target: np.ndarray | None
) -> np.ndarray:
    """Map softmax confidence in [0,1] onto ALPS's integer ALC column."""
    if scale == "alc-floor5":
        return np.clip(np.rint(100.0 * conf), 5, 100).astype(int)
    if scale == "alc-floor1":
        return np.clip(np.rint(100.0 * conf), 1, 100).astype(int)
    if scale == "alc-raw":
        return np.clip(np.rint(100.0 * conf), 0, 100).astype(int)
    if scale == "unit":
        # Uniform rescale of alc-floor5. ALPS's k-mer weight is
        # geometric-mean(conf) x intensity, so this must be exactly
        # invariant; the byte-identical diff is control 7(e).
        return np.clip(np.rint(10.0 * conf), 1, 10).astype(int)
    if scale == "alc-quantile":
        if target is None:
            raise ValueError("alc-quantile requires --alc-reference")
        # Rank-map each confidence onto the empirical PEAKS ALC quantile.
        ranks = np.argsort(np.argsort(conf))
        pos = (ranks + 0.5) / max(len(conf), 1)
        idx = np.clip((pos * len(target)).astype(int), 0, len(target) - 1)
        return np.rint(target[idx]).astype(int)
    raise ValueError(f"unknown --conf-scale {scale}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_csv")
    ap.add_argument("profiles", nargs="+")
    ap.add_argument("--conf-scale", default="alc-floor5", choices=CONF_SCALES)
    ap.add_argument("--intensity", default="one", choices=INTENSITIES)
    ap.add_argument("--alc-reference", default=None)
    ap.add_argument("--max-charge", type=int, default=4)
    ap.add_argument("--min-alc", type=int, default=0,
                    help="drop reads whose MEAN encoded ALC is below this")
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--shuffle-conf", action="store_true",
                    help="control 7(d): permute confidences within each read")
    ap.add_argument("--conf-multiply", type=float, default=1.0,
                    help="control 7(e): scale every encoded confidence by "
                         "this exact factor. ALPS weights k-mers by a "
                         "NORMALISED weighted geometric mean "
                         "(B.java:181-204), so w -> alpha*w for every edge "
                         "and the greedy argmax is unchanged; output must "
                         "be byte-identical.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args(argv)

    target = (
        peaks_alc_quantiles(args.alc_reference)
        if args.conf_scale == "alc-quantile"
        else None
    )

    reads, meta = load_profiles(args.profiles, max_charge=args.max_charge)
    vocab = [str(t) for t in meta["vocab"]]
    residues = [_base_residue(t) for t in vocab]

    stop_int = int(meta["stop_int"])
    rng = np.random.default_rng(args.seed)
    n_read = len(reads)
    dropped: Counter = Counter()
    skipped_mod_tokens = 0
    rows = 0

    with open(args.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Scan", "Peptide", "local confidence (%)", "Area"])
        for rd in reads:
            prof = rd.profile
            toks = prof.argmax(axis=1)
            conf = prof.max(axis=1)

            # Truncate at the STOP token. Tokens with no base residue that
            # are not the stop are standalone N-terminal modifications
            # (e.g. '+229.163' TMT, '+42.011' acetyl); they carry no
            # residue and must be SKIPPED, not treated as a terminator.
            # Breaking on them instead discarded 19.5% of reads outright
            # (every read whose first token is an N-term mod), which would
            # have starved ALPS of a fifth of its input.
            seq_chars: List[str] = []
            kept_idx: List[int] = []
            for pos, t in enumerate(toks):
                if int(t) == stop_int:
                    break
                r = residues[t]
                if not r:
                    skipped_mod_tokens += 1
                    continue
                seq_chars.append(r)
                kept_idx.append(pos)
            keep = len(seq_chars)
            if keep < args.min_len:
                dropped["too_short"] += 1
                continue
            pep = "".join(seq_chars)
            if "X" in pep:
                # The v3ft35 vocab carries an X token that _base_residue
                # passes through; ALPS has no X and it would poison k-mers.
                dropped["contains_X"] += 1
                continue

            c = conf[np.asarray(kept_idx, dtype=int)]
            if args.shuffle_conf:
                c = c[rng.permutation(len(c))]
            alc = encode_conf(c, args.conf_scale, target)
            if args.conf_multiply != 1.0:
                alc = np.rint(alc * args.conf_multiply).astype(int)
            if args.min_alc and float(alc.mean()) < args.min_alc:
                dropped["below_min_alc"] += 1
                continue

            if args.intensity == "one":
                area = "1"
            elif args.intensity == "meanconf":
                area = f"{float(c.mean()):.6f}"
            else:
                area = f"{float(c.sum()):.6f}"

            assert len(alc) == len(pep), "conf/peptide length mismatch"
            w.writerow([rd.src, pep, " ".join(str(int(v)) for v in alc), area])
            rows += 1

    total_dropped = sum(dropped.values())
    assert rows + total_dropped == n_read, (
        f"accounting: {rows} written + {total_dropped} dropped != {n_read}"
    )

    sha = hashlib.sha256(open(args.out_csv, "rb").read()).hexdigest()
    manifest = dict(
        out_csv=args.out_csv,
        sha256=sha,
        profiles=list(args.profiles),
        conf_scale=args.conf_scale,
        intensity=args.intensity,
        max_charge=args.max_charge,
        min_alc=args.min_alc,
        min_len=args.min_len,
        shuffle_conf=bool(args.shuffle_conf),
        reads_in=n_read,
        rows_written=rows,
        dropped=dict(dropped),
        skipped_mod_tokens=skipped_mod_tokens,
    )
    if args.manifest:
        with open(args.manifest, "w") as fh:
            json.dump(manifest, fh, indent=2)
    json.dump(manifest, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
