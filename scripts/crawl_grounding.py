#!/usr/bin/env python3
"""Resumable Firecrawl complaint & SQL warehouse bug grounder for Pi-Warehouse-RCA.

Pure Python stdlib implementation (zero third-party pip dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_dotenv_from_root(repo_root: Path = REPO_ROOT) -> None:
    """Load key=value pairs from repo .env into os.environ without overwriting existing keys."""
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key not in os.environ and val != "":
            os.environ[key] = val


FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v1/search"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"

CURATED_SEARCH_QUERIES: tuple[dict[str, str], ...] = (
    {
        "scenario_type": "basket_fanout_revenue_inflation",
        "query": "ecommerce SQL join orders order_items fan out double counting shipping discount revenue",
    },
    {
        "scenario_type": "inventory_reserved_mismatch",
        "query": "warehouse inventory on hand vs reserved available to promise overselling cancellation complaint",
    },
    {
        "scenario_type": "historical_vs_catalog_price_drift",
        "query": "SQL revenue report using current product catalog price instead of historical purchase unit price",
    },
    {
        "scenario_type": "cancelled_returned_item_leak",
        "query": "ecommerce warehouse analytics cancelled returned orders inflating net revenue report",
    },
    {
        "scenario_type": "supply_duplicate_receipt_inflation",
        "query": "warehouse receiving duplicate ASN shipment ingestion inflating stock replenishment SQL",
    },
    {
        "scenario_type": "null_promo_discount_propagation",
        "query": "SQL NULL discount propagation arithmetic order total NULL without COALESCE",
    },
    {
        "scenario_type": "missing_index_non_sargable_scan",
        "query": "SQLite SQL non sargable strftime date function preventing index usage slow table scan",
    },
    {
        "scenario_type": "cross_table_backorder_reconciliation",
        "query": "warehouse backorder reconciliation negative ATP stock vs open purchase orders SQL",
    },
)

SEED_PUBLIC_URLS: tuple[dict[str, str], ...] = (
    {
        "scenario_type": "basket_fanout_revenue_inflation",
        "url": "https://docs.getdbt.com/blog/sql-fanout-traps",
    },
    {
        "scenario_type": "missing_index_non_sargable_scan",
        "url": "https://www.sqlite.org/queryplanner.html",
    },
    {
        "scenario_type": "null_promo_discount_propagation",
        "url": "https://www.sqlite.org/lang_expr.html",
    },
    {
        "scenario_type": "inventory_reserved_mismatch",
        "url": "https://use-the-index-luke.com/sql/where-clause/functions",
    },
)

DRY_RUN_EXCERPTS: tuple[dict[str, str], ...] = (
    {
        "id": "dry_01",
        "source_url": "https://example.test/complaints/retail-revenue-fanout-01",
        "scenario_type": "basket_fanout_revenue_inflation",
        "complaint_style": "finance_escalation",
        "title": "Monthly net revenue dashboard inflated by 2.4x on multi-item orders",
        "markdown": (
            "Finance flagged that January gross and shipping revenue for WH-NYC-01 jumped 2.4x "
            "compared to Stripe settlements. Our reporting query joins fact_basket_orders directly "
            "to fact_basket_items and sums o.shipping_cents and o.promo_discount_cents per line item, "
            "causing order-level amounts to multiply by the number of basket lines."
        ),
    },
    {
        "id": "dry_02",
        "source_url": "https://example.test/complaints/inventory-oversell-atp-02",
        "scenario_type": "inventory_reserved_mismatch",
        "complaint_style": "ops_incident",
        "title": "Customers able to buy out-of-stock footwear due to on_hand vs ATP confusion",
        "markdown": (
            "Fulfillment ops had 38 forced order cancellations yesterday at WH-CHI-02. The storefront "
            "feed checks on_hand_qty > 0 instead of available-to-promise (on_hand_qty - reserved_qty - damaged_qty). "
            "Reserved allocations for pending shipments were counted as sellable stock."
        ),
    },
    {
        "id": "dry_03",
        "source_url": "https://example.test/complaints/catalog-price-drift-03",
        "scenario_type": "historical_vs_catalog_price_drift",
        "complaint_style": "merchandising_ticket",
        "title": "February Footwear historical revenue changed overnight after spring price hike",
        "markdown": (
            "Merchandising updated unit_price_cents on dim_products on March 5 and suddenly "
            "February historical revenue rose by 45%. The SQL report multiplies i.quantity * p.unit_price_cents "
            "from the current dimension table instead of i.unit_price_at_purchase_cents."
        ),
    },
    {
        "id": "dry_04",
        "source_url": "https://example.test/complaints/cancelled-leak-04",
        "scenario_type": "cancelled_returned_item_leak",
        "complaint_style": "audit_finding",
        "title": "Cancelled orders and returned line items still included in net sales KPI",
        "markdown": (
            "External audit caught $42k of cancelled and refunded orders still inside the daily net sales "
            "export. The query omits filters for o.status IN ('completed', 'shipped') and "
            "i.item_status = 'fulfilled', leaking cancelled headers and returned items into net revenue."
        ),
    },
    {
        "id": "dry_05",
        "source_url": "https://example.test/complaints/supply-dup-asn-05",
        "scenario_type": "supply_duplicate_receipt_inflation",
        "complaint_style": "wms_bug_report",
        "title": "WMS webhook retries created duplicate ASN receipts doubling replenishment totals",
        "markdown": (
            "When the warehouse scanner timed out, the EDI ingest pipeline inserted the same supply_ref "
            "two or three times into fact_supply. Summing received_qty without deduplicating by supply_ref "
            "and filtering receipt_status = 'received' falsely shows double incoming inventory."
        ),
    },
    {
        "id": "dry_06",
        "source_url": "https://example.test/complaints/null-promo-drop-06",
        "scenario_type": "null_promo_discount_propagation",
        "complaint_style": "analytics_bug",
        "title": "Full-price orders disappearing from net revenue sum due to NULL promo_discount_cents",
        "markdown": (
            "Non-promo orders have NULL in promo_discount_cents and discount_cents. Because the SQL computes "
            "(line_gross - i.discount_cents - o.promo_discount_cents) without COALESCE(..., 0), SQL evaluates "
            "the entire row net amount to NULL and SUM() silently drops 65% of valid orders."
        ),
    },
    {
        "id": "dry_07",
        "source_url": "https://example.test/complaints/non-sargable-date-07",
        "scenario_type": "missing_index_non_sargable_scan",
        "complaint_style": "dba_alert",
        "title": "SLA query timing out due to strftime() wrapping indexed transaction_date",
        "markdown": (
            "The SLA query filters WHERE strftime('%Y-%m', o.transaction_date) = '2026-01', forcing SQLite "
            "to do a full SCAN on fact_basket_orders despite idx_fact_basket_orders_tx_date. Rewriting to "
            "half-open range predicates (>= '2026-01-01' AND < '2026-02-01') restores SEARCH USING INDEX."
        ),
    },
    {
        "id": "dry_08",
        "source_url": "https://example.test/complaints/backorder-reconcile-08",
        "scenario_type": "cross_table_backorder_reconciliation",
        "complaint_style": "supply_chain_escalation",
        "title": "Backorder shortage report ignores deduplicated in-transit vendor shipments",
        "markdown": (
            "Procurement is ordering emergency stock because the backorder query compares reserved_qty against "
            "on_hand_qty without netting deduplicated open/in-transit supply_ref shipments from fact_supply. "
            "Duplicate ingest rows and missing status filters distort net projected shortage."
        ),
    },
    {
        "id": "dry_09",
        "source_url": "https://example.test/complaints/fanout-shipping-dup-09",
        "scenario_type": "basket_fanout_revenue_inflation",
        "complaint_style": "customer_support_pattern",
        "title": "Multi-SKU basket orders overstate promo discounts in warehouse P&L",
        "markdown": (
            "Orders containing 4 SKUs show 4x the actual promo discount in our warehouse P&L report. "
            "Pre-aggregating line items by order_id in a CTE before joining to order-level shipping and "
            "promo_discount_cents eliminates the one-to-many fan-out."
        ),
    },
    {
        "id": "dry_10",
        "source_url": "https://example.test/complaints/inventory-damaged-atp-10",
        "scenario_type": "inventory_reserved_mismatch",
        "complaint_style": "warehouse_manager_note",
        "title": "Damaged and reserved units counted toward available warehouse inventory",
        "markdown": (
            "Warehouse managers report stockouts on items the dashboard claims have 25 units available. "
            "The SQL fails to subtract both reserved_qty and damaged_qty from on_hand_qty, causing "
            "backorders and missed SLA commitments."
        ),
    },
)

SCENARIO_KEYWORDS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "basket_fanout_revenue_inflation",
        ("fan-out", "fanout", "fan out", "double count", "shipping", "multi-item", "multi-sku", "pre-aggregat"),
        "Joining order-header rows directly to line-item rows before summing header-level shipping or promo amounts.",
    ),
    (
        "inventory_reserved_mismatch",
        ("reserved", "on_hand", "on-hand", "available-to-promise", "atp", "oversell", "damaged_qty"),
        "Treating raw on_hand_qty as sellable stock without subtracting reserved_qty and damaged_qty.",
    ),
    (
        "historical_vs_catalog_price_drift",
        ("catalog price", "unit_price_cents", "price_at_purchase", "price hike", "price drift", "historical"),
        "Multiplying quantity by mutable catalog unit_price_cents instead of historical unit_price_at_purchase_cents.",
    ),
    (
        "cancelled_returned_item_leak",
        ("cancelled", "returned", "refunded", "item_status", "net sales"),
        "Omitting order status and line item_status filters so cancelled/returned rows leak into net revenue.",
    ),
    (
        "supply_duplicate_receipt_inflation",
        ("duplicate", "supply_ref", "asn", "edi", "received_qty", "replenishment"),
        "Summing supply ingest rows without deduplicating repeated supply_ref events or filtering receipt_status.",
    ),
    (
        "null_promo_discount_propagation",
        ("null", "coalesce", "promo_discount", "discount_cents", "silently drops"),
        "Subtracting nullable discount columns without COALESCE(..., 0), turning non-promo rows into NULL.",
    ),
    (
        "missing_index_non_sargable_scan",
        ("strftime", "non-sargable", "non sargable", "index", "full scan", "explain query plan"),
        "Wrapping indexed transaction_date in strftime()/date functions instead of sargable range predicates.",
    ),
    (
        "cross_table_backorder_reconciliation",
        ("backorder", "in-transit", "shortage", "procurement", "reconcil"),
        "Computing stock deficit without combining ATP inventory with deduplicated in-transit supply shipments.",
    ),
)


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: int = 45,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return json.loads(body)


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.is_file():
        return cached
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ckey = rec.get("cache_key")
        if isinstance(ckey, str) and ckey:
            cached[ckey] = rec
    return cached


def _append_cache(cache_path: Path, record: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def _detect_llm_config(provider_arg: str | None, model_arg: str | None) -> tuple[str, str, str, str] | None:
    """Return (provider, api_key, base_url, model) if an OpenAI-compatible key is present."""
    candidates = [
        ("nebius", "NEBIUS_API_KEY", "NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1", "Qwen/Qwen3-32B"),
        ("baseten", "BASETEN_API_KEY", "BASETEN_BASE_URL", "https://inference.baseten.co/v1", "Qwen/Qwen3-32B"),
        ("openai", "OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1", "gpt-4o-mini"),
    ]
    if provider_arg:
        candidates = [c for c in candidates if c[0] == provider_arg] + [c for c in candidates if c[0] != provider_arg]
    for prov, key_env, url_env, default_url, default_model in candidates:
        api_key = os.environ.get(key_env, "").strip()
        if api_key:
            base_url = os.environ.get(url_env, default_url).strip().rstrip("/")
            model = model_arg or default_model
            return prov, api_key, base_url, model
    return None


_BOILERPLATE_MARKERS = (
    "sign in",
    "sign up",
    "sitemap",
    "skip to content",
    "open in app",
    "collectives",
    "forgot your password",
    "cookie",
    "privacy policy",
    "llms.txt",
    "register now",
    "subscribe",
    "request quote",
    "contact us",
    "continue with google",
)


def _extract_clean_prose(markdown: str, title: str, fallback: str) -> str:
    """Strip markdown nav/image/link boilerplate and pull the first real prose snippet."""
    cleaned_lines: list[str] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Remove images and replace markdown links [label](url) -> label
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"https?://\S+", " ", line)
        line = re.sub(r"^#+\s*", "", line)
        line = re.sub(r"^[-*•\d.]+\s+", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 55:
            continue
        low = line.lower()
        if any(m in low for m in _BOILERPLATE_MARKERS):
            continue
        alpha_ratio = sum(ch.isalpha() or ch.isspace() for ch in line) / max(1, len(line))
        if alpha_ratio < 0.72:
            continue
        cleaned_lines.append(line)
        if len(" ".join(cleaned_lines)) >= 240:
            break

    if cleaned_lines:
        text = " ".join(cleaned_lines)
        return (text[:300].rstrip() + "...") if len(text) > 300 else text
    if title and len(title) >= 20:
        return f"Real-world escalation pattern grounded in '{title}': {fallback}"
    return fallback


def _classify_scenario_deterministic(text: str, hint_type: str | None = None) -> tuple[str, str]:
    if hint_type:
        for stype, _, antipattern in SCENARIO_KEYWORDS:
            if stype == hint_type:
                return hint_type, antipattern
    lowered = text.lower()
    best_type = hint_type or "basket_fanout_revenue_inflation"
    best_anti = "Unspecified warehouse SQL aggregation or filtering mismatch."
    best_hits = 0
    for stype, kws, antipattern in SCENARIO_KEYWORDS:
        hits = sum(1 for kw in kws if kw in lowered)
        if hits > best_hits:
            best_hits = hits
            best_type = stype
            best_anti = antipattern
    return best_type, best_anti


def _distill_deterministic(raw_item: dict[str, Any]) -> dict[str, Any]:
    source_url = str(raw_item.get("source_url") or raw_item.get("url") or "https://example.test/unknown")
    title = str(raw_item.get("title") or "").strip()
    markdown = str(raw_item.get("markdown") or raw_item.get("content") or "").strip()
    combined = f"{title}\n{markdown}".strip()
    hint_type = raw_item.get("scenario_type")
    scenario_type, default_antipattern = _classify_scenario_deterministic(combined, hint_type=hint_type)

    symptom_phrase = title if len(title) >= 15 else f"Reported {scenario_type.replace('_', ' ')} discrepancy"
    if len(symptom_phrase) > 200:
        symptom_phrase = symptom_phrase[:197].rstrip() + "..."

    business_context = _extract_clean_prose(markdown, title, default_antipattern)

    style = str(raw_item.get("complaint_style") or "").strip()
    if not style:
        lower = combined.lower()
        if any(w in lower for w in ("finance", "audit", "settlement", "p&l")):
            style = "finance_escalation"
        elif any(w in lower for w in ("dba", "timeout", "slow", "index")):
            style = "dba_alert"
        elif any(w in lower for w in ("oversell", "stockout", "fulfillment", "warehouse")):
            style = "ops_incident"
        else:
            style = "analytics_bug"

    bp_id = "bp_" + hashlib.sha256(f"{source_url}|{scenario_type}|{title}".encode("utf-8")).hexdigest()[:12]
    return {
        "id": str(raw_item.get("id") or bp_id),
        "source_url": source_url,
        "scenario_type": scenario_type,
        "complaint_style": style,
        "business_context": business_context,
        "symptom_phrase": symptom_phrase,
        "sql_antipattern": default_antipattern,
    }


def _distill_with_llm(
    raw_item: dict[str, Any],
    llm_cfg: tuple[str, str, str, str],
) -> dict[str, Any]:
    _, api_key, base_url, model = llm_cfg
    source_url = str(raw_item.get("source_url") or raw_item.get("url") or "https://example.test/unknown")
    title = str(raw_item.get("title") or "").strip()
    markdown = str(raw_item.get("markdown") or raw_item.get("content") or "").strip()[:3000]
    hint_type = str(raw_item.get("scenario_type") or "")

    prompt = (
        "Distill the following e-commerce/warehouse complaint or SQL bug excerpt into a strict JSON object "
        "with keys: scenario_type, complaint_style, business_context, symptom_phrase, sql_antipattern.\n"
        "Allowed scenario_type values: basket_fanout_revenue_inflation, inventory_reserved_mismatch, "
        "historical_vs_catalog_price_drift, cancelled_returned_item_leak, supply_duplicate_receipt_inflation, "
        "null_promo_discount_propagation, missing_index_non_sargable_scan, cross_table_backorder_reconciliation.\n"
        f"Hint scenario_type: {hint_type}\n"
        f"Source URL: {source_url}\n"
        f"Title: {title}\n"
        f"Excerpt:\n{markdown}\n"
        "Return ONLY valid JSON."
    )
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 350,
        "messages": [
            {"role": "system", "content": "You extract structured warehouse RCA complaint blueprints as JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    resp = _http_post_json(f"{base_url}/chat/completions", payload, headers=headers, timeout=45)
    content = resp["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
    parsed = json.loads(content)
    fallback = _distill_deterministic(raw_item)
    return {
        "id": fallback["id"],
        "source_url": source_url,
        "scenario_type": str(parsed.get("scenario_type") or fallback["scenario_type"]),
        "complaint_style": str(parsed.get("complaint_style") or fallback["complaint_style"]),
        "business_context": str(parsed.get("business_context") or fallback["business_context"]),
        "symptom_phrase": str(parsed.get("symptom_phrase") or fallback["symptom_phrase"]),
        "sql_antipattern": str(parsed.get("sql_antipattern") or fallback["sql_antipattern"]),
    }


def _url_bucket_is_train(source_url: str) -> bool:
    digest = hashlib.sha256(source_url.strip().encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    return bucket < 7  # 70% train (0..6), 30% eval (7..9)


def run_firecrawl_crawl(
    *,
    api_key: str,
    cache_path: Path,
    max_queries: int,
    max_urls: int,
    search_limit: int,
) -> list[dict[str, Any]]:
    cached = _load_cache(cache_path)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    # 1. Curated search queries
    for qinfo in CURATED_SEARCH_QUERIES[:max_queries]:
        ckey = f"query:{qinfo['query']}"
        if ckey in cached:
            continue
        try:
            resp = _http_post_json(
                FIRECRAWL_SEARCH_URL,
                {
                    "query": qinfo["query"],
                    "limit": search_limit,
                    "scrapeOptions": {"formats": ["markdown"]},
                },
                headers=headers,
            )
            results = resp.get("data") or []
            for idx, item in enumerate(results):
                url = str(item.get("url") or f"search://{qinfo['scenario_type']}/{idx}")
                rec = {
                    "cache_key": ckey if idx == 0 else f"{ckey}#{idx}",
                    "query_key": ckey,
                    "source": "firecrawl_search",
                    "source_url": url,
                    "scenario_type": qinfo["scenario_type"],
                    "title": item.get("title") or "",
                    "markdown": item.get("markdown") or item.get("description") or "",
                    "fetched_at": int(time.time()),
                }
                _append_cache(cache_path, rec)
                cached[rec["cache_key"]] = rec
            if not results:
                marker = {
                    "cache_key": ckey,
                    "source": "firecrawl_search_empty",
                    "source_url": f"search://{qinfo['scenario_type']}/empty",
                    "scenario_type": qinfo["scenario_type"],
                    "title": qinfo["query"],
                    "markdown": "",
                    "fetched_at": int(time.time()),
                }
                _append_cache(cache_path, marker)
                cached[ckey] = marker
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[warn] Firecrawl search failed for '{qinfo['scenario_type']}': {exc}", file=sys.stderr)

    # 2. Seed public URLs
    for uinfo in SEED_PUBLIC_URLS[:max_urls]:
        ckey = f"url:{uinfo['url']}"
        if ckey in cached:
            continue
        try:
            resp = _http_post_json(
                FIRECRAWL_SCRAPE_URL,
                {"url": uinfo["url"], "formats": ["markdown"], "onlyMainContent": True},
                headers=headers,
            )
            data = resp.get("data") or {}
            meta = data.get("metadata") or {}
            rec = {
                "cache_key": ckey,
                "source": "firecrawl_scrape",
                "source_url": uinfo["url"],
                "scenario_type": uinfo["scenario_type"],
                "title": meta.get("title") or uinfo["url"],
                "markdown": data.get("markdown") or "",
                "fetched_at": int(time.time()),
            }
            _append_cache(cache_path, rec)
            cached[ckey] = rec
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[warn] Firecrawl scrape failed for '{uinfo['url']}': {exc}", file=sys.stderr)

    return [r for r in cached.values() if str(r.get("markdown") or "").strip()]


def run_dry_run_seed(cache_path: Path) -> list[dict[str, Any]]:
    cached = _load_cache(cache_path)
    for item in DRY_RUN_EXCERPTS:
        ckey = f"dry_run:{item['id']}"
        if ckey not in cached:
            rec = {
                "cache_key": ckey,
                "source": "dry_run_seed",
                "id": item["id"],
                "source_url": item["source_url"],
                "scenario_type": item["scenario_type"],
                "complaint_style": item["complaint_style"],
                "title": item["title"],
                "markdown": item["markdown"],
                "fetched_at": int(time.time()),
            }
            _append_cache(cache_path, rec)
            cached[ckey] = rec
    return [r for r in cached.values() if str(r.get("markdown") or "").strip()]


def main() -> int:
    load_dotenv_from_root()
    parser = argparse.ArgumentParser(
        description="Resumable Firecrawl complaint & SQL warehouse bug grounder."
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "grounding")
    parser.add_argument("--dry-run", action="store_true", help="Use 10 built-in seed excerpts with zero API keys.")
    parser.add_argument("--max-queries", type=int, default=len(CURATED_SEARCH_QUERIES))
    parser.add_argument("--max-urls", type=int, default=len(SEED_PUBLIC_URLS))
    parser.add_argument("--search-limit", type=int, default=3)
    parser.add_argument("--llm-provider", choices=["nebius", "baseten", "openai"], default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--no-llm", action="store_true", help="Force deterministic extractor even if LLM key exists.")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "raw_scrapes.jsonl"

    if args.dry_run:
        raw_items = run_dry_run_seed(cache_path)
    else:
        firecrawl_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
        if not firecrawl_key:
            print(
                "Error: FIRECRAWL_API_KEY is not set in environment or .env. "
                "Use --dry-run to test locally without API keys.",
                file=sys.stderr,
            )
            return 2
        raw_items = run_firecrawl_crawl(
            api_key=firecrawl_key,
            cache_path=cache_path,
            max_queries=args.max_queries,
            max_urls=args.max_urls,
            search_limit=args.search_limit,
        )

    llm_cfg = None if args.no_llm else _detect_llm_config(args.llm_provider, args.llm_model)

    blueprints: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_items:
        if llm_cfg is not None:
            try:
                bp = _distill_with_llm(item, llm_cfg)
            except Exception:
                bp = _distill_deterministic(item)
        else:
            bp = _distill_deterministic(item)
        if bp["id"] in seen_ids:
            continue
        seen_ids.add(bp["id"])
        blueprints.append(bp)

    train_bps: list[dict[str, Any]] = []
    eval_bps: list[dict[str, Any]] = []
    for bp in blueprints:
        if _url_bucket_is_train(bp["source_url"]):
            train_bps.append(bp)
        else:
            eval_bps.append(bp)

    # Verify strict source_url disjointness
    train_urls = {b["source_url"] for b in train_bps}
    eval_urls = {b["source_url"] for b in eval_bps}
    assert not (train_urls & eval_urls), "Source URL leakage between train and eval blueprints!"

    train_path = out_dir / "blueprints_train.json"
    eval_path = out_dir / "blueprints_eval.json"
    train_path.write_text(json.dumps(train_bps, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    eval_path.write_text(json.dumps(eval_bps, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "mode": "dry_run" if args.dry_run else "firecrawl",
        "extractor": f"llm:{llm_cfg[0]}" if llm_cfg else "deterministic",
        "raw_scrapes_count": len(raw_items),
        "blueprints_total": len(blueprints),
        "blueprints_train": len(train_bps),
        "blueprints_eval": len(eval_bps),
        "train_path": str(train_path),
        "eval_path": str(eval_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
