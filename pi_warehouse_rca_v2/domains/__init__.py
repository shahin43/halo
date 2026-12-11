"""Domain registry for Pi-Warehouse-RCA v2."""

from __future__ import annotations

from pi_warehouse_rca_v2.domains.base import BaseWarehouseDomain

_DOMAINS_CACHE: dict[str, BaseWarehouseDomain] | None = None


def get_all_domains() -> dict[str, BaseWarehouseDomain]:
    """Return mapping of domain_id -> BaseWarehouseDomain for all v2 domains."""
    global _DOMAINS_CACHE
    if _DOMAINS_CACHE is None:
        from pi_warehouse_rca_v2.domains.benefits import EmployeeBenefitsDomain
        from pi_warehouse_rca_v2.domains.marketing import MarketingAttributionDomain
        from pi_warehouse_rca_v2.domains.retail import create_retail_domains
        from pi_warehouse_rca_v2.domains.subscription import SubscriptionBillingDomain

        registry: dict[str, BaseWarehouseDomain] = {}
        retail_domains = create_retail_domains()
        if isinstance(retail_domains, dict):
            registry.update(retail_domains)
        else:
            for dom in retail_domains:
                registry[dom.domain_id] = dom

        for dom in (
            MarketingAttributionDomain(),
            EmployeeBenefitsDomain(),
            SubscriptionBillingDomain(),
        ):
            registry[dom.domain_id] = dom

        _DOMAINS_CACHE = registry
    return dict(_DOMAINS_CACHE)


def get_domain(domain_id: str) -> BaseWarehouseDomain:
    """Return the BaseWarehouseDomain instance for `domain_id`."""
    domains = get_all_domains()
    if domain_id not in domains:
        raise ValueError(
            f"Unknown domain_id '{domain_id}'. Valid domains: {sorted(domains)}"
        )
    return domains[domain_id]


__all__ = [
    "get_all_domains",
    "get_domain",
]
