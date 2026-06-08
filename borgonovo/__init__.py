"""borgonovo — reference-free antibody sequence assembly on top of
Casanovo de novo peptide sequencing.

Only the (numpy-only) assembly API is re-exported here, so ``import
borgonovo`` does not pull in casanovo/torch. The model-facing pieces are
imported explicitly where needed:

    from borgonovo.runner import BorgonovoRunner
    from borgonovo.decode import decode_profiles, decode_with_priors
"""

__version__ = "0.1.0"

from .assembly import (  # noqa: F401
    Assembly,
    assembly_sequences,
    best_align,
    build_assembly,
    filter_by_closure,
    gapped_align,
    load_assembly,
    load_profiles,
    mass_align,
    mass_block_accuracy,
    save_assembly,
)
