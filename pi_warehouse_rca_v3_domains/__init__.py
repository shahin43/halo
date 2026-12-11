"""Training-only extra 8-table warehouse domains for Pi-Warehouse-RCA v3.

Kept strictly outside `pi_warehouse_rca_v2/` so the frozen v2 grader fingerprint
(`code_sha256 == "87816166bfea0523"`) remains completely untouched.
"""

from __future__ import annotations

import random

from pi_warehouse_rca_v2.domains.base import BaseWarehouseDomain, TRAINING_DOMAINS
from pi_warehouse_rca_v3_domains.cloud_metering import CloudMeteringDomain
from pi_warehouse_rca_v3_domains.logistics_fleet import LogisticsFleetDomain

V3_EXTRA_TRAINING_DOMAINS: tuple[str, ...] = (
    "logistics_fleet",
    "cloud_metering",
)


def register_v3_training_domains() -> dict[str, BaseWarehouseDomain]:
    """Idempotently register the v3 training-only domains into v2's runtime registry.

    - Initializes `pi_warehouse_rca_v2.domains._DOMAINS_CACHE` via `get_all_domains()`
      and injects `LogisticsFleetDomain()` and `CloudMeteringDomain()`.
    - Wraps `pi_warehouse_rca_v2.skills._select_distractor_domain_ids` at runtime so
      v3 domains sample 2 distractors strictly from the training domain pool (never
      exposing held-out `subscription_billing`, `pharmacy`, or `industrial`), while
      leaving all original v2 domains' distractor selection 100% unchanged.
    """
    import pi_warehouse_rca_v2.domains as domains_mod
    import pi_warehouse_rca_v2.skills as skills_mod

    # Ensure _DOMAINS_CACHE is populated with all frozen v2 domains first.
    domains_mod.get_all_domains()
    assert domains_mod._DOMAINS_CACHE is not None

    if "logistics_fleet" not in domains_mod._DOMAINS_CACHE:
        domains_mod._DOMAINS_CACHE["logistics_fleet"] = LogisticsFleetDomain()
    if "cloud_metering" not in domains_mod._DOMAINS_CACHE:
        domains_mod._DOMAINS_CACHE["cloud_metering"] = CloudMeteringDomain()

    # Idempotently extend distractor selection for v3 training domains without editing v2 files.
    current_selector = skills_mod._select_distractor_domain_ids
    if not getattr(current_selector, "_v3_domains_wrapped", False):
        orig_selector = current_selector
        training_pool = tuple((*TRAINING_DOMAINS, *V3_EXTRA_TRAINING_DOMAINS))

        def _v3_select_distractor_domain_ids(
            domain_id: str,
            rng: random.Random,
        ) -> tuple[str, str]:
            if domain_id in V3_EXTRA_TRAINING_DOMAINS:
                candidates = [d for d in training_pool if d != domain_id]
                chosen = rng.sample(candidates, 2)
                return (chosen[0], chosen[1])
            return orig_selector(domain_id, rng)

        _v3_select_distractor_domain_ids._v3_domains_wrapped = True  # type: ignore[attr-defined]
        skills_mod._select_distractor_domain_ids = _v3_select_distractor_domain_ids

    return domains_mod.get_all_domains()


__all__ = [
    "CloudMeteringDomain",
    "LogisticsFleetDomain",
    "V3_EXTRA_TRAINING_DOMAINS",
    "register_v3_training_domains",
]
