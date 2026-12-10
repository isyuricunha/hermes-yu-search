"""YuSearch multi-provider orchestration for Hermes (no core changes)."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
import contextvars
import ipaddress
import logging
import os
import threading
import time
from uuid import uuid4
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

LOG = logging.getLogger(__name__)
PROVIDERS = ("exa", "tavily", "tinyfish")
WEIGHTS = {"exa": 1.15, "tavily": 1.0, "tinyfish": 1.0}
RRF_K = 60
SEARCH_DEADLINE_S = 38
EXTRACT_DEADLINE_S = 110
DEFAULT_PAGE_CHAR_LIMIT = 60_000
MAX_PAGE_CHAR_LIMIT = 60_000
DEFAULT_TOTAL_CHAR_BUDGET = 300_000
MAX_TOTAL_CHAR_BUDGET = 300_000
DEEP_INLINE_PREVIEW_CHARS = 6_000
DEEP_INLINE_RESULT_BUDGET = 88_000
PAGE_CACHE_TTL_S = 3_600
PAGE_CACHE_SIZE = 32
CACHE_TTL_S = {"free": 120, "parallel": 180, "deep": 180}
CACHE_SIZE = 96
_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="yu-search")
_CAPACITY = threading.BoundedSemaphore(6)
_CACHE: OrderedDict[tuple, tuple[float, dict[str, Any]]] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_PAGE_CACHE: OrderedDict[str, tuple[float, str, list[dict[str, Any]]]] = OrderedDict()
_PAGE_CACHE_LOCK = threading.Lock()
_TRACKING_KEYS = {"fbclid", "gclid", "dclid", "msclkid", "igshid", "mc_cid", "mc_eid",
                  "yclid", "twclid", "vero_id", "_hsenc", "_hsmi"}


def canonical_url(url: str) -> str:
    """Canonicalize for deduplication, preserving content-changing query parameters."""
    if not isinstance(url, str) or len(url) > 3500:
        return ""
    try:
        u = urlsplit(url.strip())
        if u.scheme.lower() not in ("https", "http") or not u.hostname or u.username or u.password:
            return ""
        host = u.hostname.lower().rstrip(".")
        if not host or host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
            return ""
        try:
            ip = ipaddress.ip_address(host)
            if not ip.is_global:
                return ""
        except ValueError:
            pass
        port = u.port
        if port and port not in (80, 443):
            return ""  # results from web search shouldn't direct extraction to custom ports
        hostfmt = "[" + host + "]" if ":" in host else host
        # Exclude recognized tracking parameters, not functional parameters such as 'id', 'q', or 'page'.
        params = [(key, val) for key, val in parse_qsl(u.query, keep_blank_values=True)
                  if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_KEYS]
        path = u.path or "/"
        if path != "/":
            path = path.rstrip("/")
        return urlunsplit((u.scheme.lower(), hostfmt, path, urlencode(params, doseq=True), ""))
    except (ValueError, UnicodeError):
        return ""


def _provider_by_name(name: str) -> Any:
    from agent.web_search_registry import get_provider
    return get_provider(name)


class ProviderUnavailable(RuntimeError):
    pass


def _search_one(name: str, query: str, per_provider: int) -> dict[str, Any]:
    began = time.monotonic()
    provider = _provider_by_name(name)
    if provider is None:
        raise ProviderUnavailable("provider not registered")
    # Prevent a Hermes update silently downgrading the requested Deep/Advanced modes.
    expected = {"exa": "DeepExaWebSearchProvider", "tavily": "AdvancedTavilyWebSearchProvider"}
    if name in expected and type(provider).__name__ != expected[name]:
        raise ProviderUnavailable(f"required {expected[name]} override is not active")
    if not provider.is_available():
        raise ProviderUnavailable("provider unavailable or missing API key")
    payload = provider.search(query, limit=per_provider)
    if not isinstance(payload, dict) or not payload.get("success"):
        err = payload.get("error") if isinstance(payload, dict) else "invalid provider response"
        raise ProviderUnavailable("Provider search failed")
    rows = payload.get("data", {}).get("web", [])
    if not isinstance(rows, list):
        raise ProviderUnavailable("invalid result list")
    cleaned = []
    seen = set()
    invalid_rows = duplicate_rows = limit_dropped = 0
    for r in rows:
        if not isinstance(r, dict):
            invalid_rows += 1
            continue
        url = str(r.get("url") or "").strip()
        normalized = canonical_url(url)
        if not normalized:
            invalid_rows += 1
            continue
        if normalized in seen:
            duplicate_rows += 1
            continue
        seen.add(normalized)
        if len(cleaned) >= per_provider:
            limit_dropped += 1
            continue
        cleaned.append({
            "canonical_url": normalized, "url": url,
            "title": str(r.get("title") or "")[:220],
            "description": str(r.get("description") or "")[:2000],
        })
    return {
        "rows": cleaned,
        "raw_count": len(rows),
        "invalid_rows": invalid_rows,
        "within_provider_duplicates": duplicate_rows,
        "limit_dropped": limit_dropped,
        "latency_ms": round((time.monotonic() - began) * 1000),
    }


def _submit(work, *args, **kwargs) -> Future | None:
    # Hard upper bound on unfinished provider jobs, including timed-out calls.
    if not _CAPACITY.acquire(blocking=False):
        return None
    ctx = contextvars.copy_context()
    try:
        fut = _POOL.submit(ctx.run, work, *args, **kwargs)
    except BaseException:
        _CAPACITY.release()
        raise
    fut.add_done_callback(lambda _f: _CAPACITY.release())
    return fut


def fuse(sources: dict[str, list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    """Weighted Reciprocal Rank Fusion with canonical-URL dedupe and provenance."""
    merged: dict[str, dict[str, Any]] = {}
    for name in PROVIDERS:
        for rank, item in enumerate(sources.get(name, []), start=1):
            canonical = item.get("canonical_url") or canonical_url(item.get("url", ""))
            if not canonical:
                continue
            if canonical not in merged:
                merged[canonical] = {
                    "url": item.get("url") or canonical,
                    "title": str(item.get("title") or "")[:220],
                    "description": str(item.get("description") or "")[:2000],
                    "providers": [], "positions": {}, "rrf_score": 0.0,
                }
            row = merged[canonical]
            if name in row["positions"]:
                continue
            row["providers"].append(name)
            row["positions"][name] = rank
            row["rrf_score"] += WEIGHTS[name] / (RRF_K + rank)
            if not row["title"] and item.get("title"):
                row["title"] = str(item["title"])[:220]
            if not row["description"] and item.get("description"):
                row["description"] = str(item["description"])[:2000]
    result = sorted(merged.values(), key=lambda r: (-r["rrf_score"], -len(r["providers"]), r["url"]))[:limit]
    for idx, row in enumerate(result, 1):
        row["rank"] = idx
        row["rrf_score"] = round(row["rrf_score"], 6)
    return result


def classify_sources(
    sources: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, list[str]]]:
    """Classify EVERY valid canonical URL into exactly one exclusive/shared group.

    This runs before the final `limit`: even sources absent from the displayed
    shortlist are included. Pair groups are EXACTLY two providers, while
    `all_three` holds three-provider overlaps (never copied into pairs).
    Lists are ordered by global weighted RRF rank.
    """
    exclusive = {name: [] for name in PROVIDERS}
    shared = {
        "exa+tavily": [],
        "exa+tinyfish": [],
        "tavily+tinyfish": [],
        "all_three": [],
    }
    full_size = sum(len(rows) for rows in sources.values())
    for row in fuse(sources, full_size):
        url = canonical_url(row["url"])
        members = tuple(name for name in PROVIDERS if name in row["providers"])
        if not url:
            continue
        if len(members) == 1:
            exclusive[members[0]].append(url)
        elif len(members) == 2:
            shared["+".join(members)].append(url)
        elif len(members) == 3:
            shared["all_three"].append(url)
    return {"exclusive_sources": exclusive, "shared_sources": shared}


def source_groups_match_stats(
    groups: dict[str, dict[str, list[str]]],
    stats: dict[str, Any],
) -> bool:
    """Make incorrect/unclassifiable source lists conspicuous to the caller."""
    exclusive = groups["exclusive_sources"]
    shared = groups["shared_sources"]
    urls = [url for results in (*exclusive.values(), *shared.values()) for url in results]
    counts = stats["exclusive_by_provider"]
    pairs = stats["pairwise_intersections_including_triples"]
    triple = len(shared["all_three"])
    return (
        len(urls) == len(set(urls)) == stats["unique_urls"]
        and all(len(exclusive[p]) == counts.get(p, 0) for p in PROVIDERS)
        and len(shared["all_three"]) == stats["overlap"]["exactly_three_providers"]
        and sum(len(shared[key]) for key in ("exa+tavily", "exa+tinyfish", "tavily+tinyfish"))
            == stats["overlap"]["exactly_two_providers"]
        and all(len(shared[p]) + triple == n for p, n in pairs.items())
        and sum(len(shared[p]) for p in ("exa+tavily", "exa+tinyfish", "tavily+tinyfish")) + triple
            == stats["overlap"]["two_or_more_providers"]
        and all(canonical_url(url) == url for url in urls)
    )


def summarize_sources(
    sources: dict[str, list[dict[str, Any]]],
    statuses: dict[str, dict[str, Any]],
    selected: tuple[str, ...],
    returned_count: int,
    elapsed_ms: int,
) -> dict[str, Any]:
    """Exact URL accounting BEFORE the final result limit. Shared URLs count once.

    Pairwise intersections INCLUDE URLs found by all three providers;
    exactly-two excludes them. All figures are computed, never inferred by an LLM.
    """
    membership: dict[str, set[str]] = {}
    for provider in selected:
        for item in sources.get(provider, []):
            canonical = item.get("canonical_url") or canonical_url(item.get("url", ""))
            if canonical:
                membership.setdefault(canonical, set()).add(provider)

    single = sum(len(names) == 1 for names in membership.values())
    double = sum(len(names) == 2 for names in membership.values())
    triple = sum(len(names) == 3 for names in membership.values())
    unique = len(membership)
    valid = sum(len(sources.get(name, [])) for name in selected)
    cross_duplicates = valid - unique
    raw = sum(int(statuses.get(name, {}).get("raw_count", 0)) for name in selected)
    internal_duplicates = sum(int(statuses.get(name, {}).get("within_provider_duplicates", 0))
                              for name in selected)
    invalid = sum(int(statuses.get(name, {}).get("invalid_rows", 0)) for name in selected)
    capped = sum(int(statuses.get(name, {}).get("limit_dropped", 0)) for name in selected)

    exclusive = {name: sum(names == {name} for names in membership.values()) for name in selected}
    shared = {name: sum(name in names and len(names) > 1 for names in membership.values())
              for name in selected}
    # The pairwise intersections overlap when a link appears in all 3 engines.
    pairs = {
        f"{left}+{right}": sum({left, right}.issubset(names) for names in membership.values())
        for i, left in enumerate(selected) for right in selected[i + 1:]
    }
    provider_stats = {
        name: {
            "raw": int(statuses.get(name, {}).get("raw_count", 0)),
            "valid": len(sources.get(name, [])),
            "exclusive": exclusive[name],
            "shared": shared[name],
            "share_of_all_unique_pct": round(100 * len(sources.get(name, [])) / unique, 1) if unique else 0.0,
        } for name in selected
    }
    return {
        "raw_results": raw,
        "valid_results": valid,
        "unique_urls": unique,
        "returned_results": returned_count,
        "omitted_by_result_limit": unique - returned_count,
        "invalid_results": invalid,
        "provider_limit_dropped": capped,
        "within_provider_duplicates": internal_duplicates,
        "cross_provider_duplicates": cross_duplicates,
        "total_duplicates_removed": internal_duplicates + cross_duplicates,
        "overlap": {
            "exactly_one_provider": single,
            "exactly_two_providers": double,
            "exactly_three_providers": triple,
            "two_or_more_providers": double + triple,
        },
        "exclusive_by_provider": exclusive,
        "shared_by_provider": shared,
        "pairwise_intersections_including_triples": pairs,
        "per_provider": provider_stats,
        "elapsed_ms": elapsed_ms,
        "all_selected_providers_succeeded": all(
            statuses.get(name, {}).get("ok") for name in selected
        ),
        "accounting_valid": (
            raw == valid + internal_duplicates + invalid + capped
            and valid == sum(len(names) for names in membership.values())
            and unique == single + double + triple
            and cross_duplicates == double + 2 * triple
        ),
    }


def _safe_extract_url(url: str) -> bool:
    # Use Hermes' current forced egress policy, not the removed query-name helper.
    # Never send a redacted URL: credentials and ambiguous redaction are a refusal.
    if not canonical_url(url):
        return False
    try:
        from agent.redact import redact_for_egress
        from utils.url_safety import is_safe_url

        if redact_for_egress(url, urls=True) != url:
            return False
        # A credential parameter may already contain a redacted or empty value.
        # Ask the same native policy about each name with a non-secret sentinel.
        for name, _value in parse_qsl(urlsplit(url).query, keep_blank_values=True):
            probe = "https://example.org/?" + urlencode([(name, "yu_url_guard_probe")])
            if redact_for_egress(probe, urls=True) != probe:
                return False
        return is_safe_url(url)
    except Exception:
        # An unavailable safety API is never permission to fetch.
        LOG.warning("YuSearch URL safety check unavailable; extraction skipped")
        return False


def _extract_top(
    rows: list[dict[str, Any]],
    max_extract: int,
    page_char_limit: int = DEFAULT_PAGE_CHAR_LIMIT,
    total_char_budget: int = DEFAULT_TOTAL_CHAR_BUDGET,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch top safe URLs using free TinyFish Fetch, with a shared text budget.

    The provider receives one batch (not paid TinyFish Browser/Agent calls).
    Keep source order and return text up to per-page AND aggregate limits.
    """
    urls = [row["url"] for row in rows if _safe_extract_url(row["url"])][:max_extract]
    if not urls:
        return [], None
    provider = _provider_by_name("tinyfish")
    if provider is None or not provider.is_available():
        return [], "TinyFish Fetch unavailable"
    future = _submit(provider.extract, urls, format="markdown")
    if future is None:
        return [], "YuSearch concurrency limit reached"
    finished, _ = wait([future], timeout=EXTRACT_DEADLINE_S)
    if future not in finished:
        return [], f"TinyFish Fetch exceeded {EXTRACT_DEADLINE_S}s deadline"
    try:
        fetched = future.result()
        by_url: dict[str, dict[str, Any]] = {}
        for d in (fetched if isinstance(fetched, list) else []):
            if not isinstance(d, dict):
                continue
            url = str(d.get("url") or "")
            if url in urls and url not in by_url:
                by_url[url] = d

        docs: list[dict[str, Any]] = []
        remaining = total_char_budget
        for url in urls:
            d = by_url.get(url)
            if d is None:
                docs.append({"url": url, "title": "", "content": "", "original_chars": 0,
                             "returned_chars": 0, "truncated": False,
                             "error": "TinyFish returned no document for requested URL"})
                continue
            raw = str(d.get("content") or "")
            budget = min(page_char_limit, remaining)
            content = raw[:budget]
            remaining -= len(content)
            docs.append({
                "url": url,
                "title": str(d.get("title") or "")[:220],
                "content": content,
                "original_chars": len(raw),
                "returned_chars": len(content),
                "truncated": len(raw) > len(content),
                **({"error": "Provider extraction failed"} if d.get("error") else {}),
            })
        return docs, None
    except Exception as exc:
        LOG.warning("YuSearch TinyFish Fetch failed (%s)", type(exc).__name__)
        return [], f"TinyFish Fetch failed ({type(exc).__name__})"


def _store_extracted_pages(pages: list[dict[str, Any]]) -> str:
    """Keep full fetched content in gateway memory for context-safe page reads."""
    identifier = uuid4().hex
    now = time.monotonic()
    with _PAGE_CACHE_LOCK:
        for key in list(_PAGE_CACHE):
            if _PAGE_CACHE[key][0] <= now:
                del _PAGE_CACHE[key]
        _PAGE_CACHE[identifier] = (now + PAGE_CACHE_TTL_S, _scope(), pages)
        while len(_PAGE_CACHE) > PAGE_CACHE_SIZE:
            _PAGE_CACHE.popitem(last=False)
    return identifier


def read_page(result_id: str, page: int = 1, offset: int = 0,
              limit_chars: int = DEFAULT_PAGE_CHAR_LIMIT) -> dict[str, Any]:
    """Read a page from a previous YuSearch deep run; NEVER calls a provider."""
    try:
        page, offset, limit_chars = int(page), int(offset), int(limit_chars)
    except (ValueError, TypeError):
        return {"success": False, "error": "page, offset and limit_chars must be integers"}
    if page < 1 or offset < 0:
        return {"success": False, "error": "page must be >= 1 and offset >= 0"}
    limit_chars = min(MAX_PAGE_CHAR_LIMIT, max(1, limit_chars))
    identifier = str(result_id or "").strip()
    with _PAGE_CACHE_LOCK:
        entry = _PAGE_CACHE.get(identifier)
        if not entry or entry[0] <= time.monotonic() or entry[1] != _scope():
            return {"success": False, "error": "Result ID missing, expired or inaccessible; rerun yu_search deep"}
        _PAGE_CACHE.move_to_end(identifier)
        pages = entry[2]
        if page > len(pages):
            return {"success": False, "error": f"page must be between 1 and {len(pages)}"}
        doc = pages[page - 1]
        # One page read stays below Hermes' 100k-character per-tool spill threshold.
        whole = str(doc.get("content") or "")
        part = whole[offset:offset + limit_chars]
        result = {
            "success": True, "result_id": identifier, "page": page,
            "url": doc.get("url", ""), "title": doc.get("title", ""),
            "content": part, "available_chars": len(whole),
            "offset": offset, "returned_chars": len(part),
            **({"error": doc["error"]} if doc.get("error") else {}),
        }
        # JSON escaping of newline-heavy text can exceed the Hermes result
        # threshold even for 60k raw characters. Keep a readable chunk inline.
        import json
        while (result["content"]
               and len(json.dumps(result, ensure_ascii=False)) > DEEP_INLINE_RESULT_BUDGET):
            part = result["content"]
            result["content"] = part[:max(0, int(len(part) * 0.8))]
            result["returned_chars"] = len(result["content"])
        next_offset = offset + result["returned_chars"]
        result["next_offset"] = next_offset if next_offset < len(whole) else None
        result["has_more"] = next_offset < len(whole)
        return result


def _fit_deep_inline(response: dict[str, Any]) -> None:
    """Stay below Hermes' ordinary tool-result spill threshold without losing full pages."""
    import json
    docs = response.get("extracted", [])
    while len(json.dumps(response, ensure_ascii=False)) > DEEP_INLINE_RESULT_BUDGET:
        largest = max(docs, key=lambda doc: len(doc.get("content", "")), default=None)
        if largest is not None and largest.get("content"):
            old = largest["content"]
            largest["content"] = old[:max(0, len(old) - max(800, len(old) // 3))]
            largest["preview_chars"] = len(largest["content"])
            largest["needs_read"] = largest["available_chars"] > largest["preview_chars"]
            continue
        # Rare cases where URLs/results alone exceed the 88k inline budget:
        # retain full source URLs but reduce descriptive snippets first.
        largest = max(response.get("results", []), key=lambda r: len(r.get("description", "")), default=None)
        if largest is None or not largest.get("description"):
            break
        old = largest["description"]
        largest["description"] = old[:max(0, len(old) - max(800, len(old) // 3))]


def _scope() -> str:
    try:
        from hermes_constants import hermes_home_key
        return str(hermes_home_key())
    except Exception:
        return os.getenv("HERMES_HOME", "")


def run(query: str, mode: str = "parallel", limit: int = 20, per_provider: int = 10,
        max_extract: int = 5, page_char_limit: int = DEFAULT_PAGE_CHAR_LIMIT,
        total_char_budget: int = DEFAULT_TOTAL_CHAR_BUDGET) -> dict[str, Any]:
    query = str(query or "").strip()
    if len(query) < 2 or len(query) > 600:
        return {"success": False, "error": "query must contain 2-600 characters"}
    if mode not in CACHE_TTL_S:
        return {"success": False, "error": "mode must be free, parallel, or deep"}
    try:
        limit, per_provider, max_extract = int(limit), int(per_provider), int(max_extract)
        page_char_limit, total_char_budget = int(page_char_limit), int(total_char_budget)
    except (TypeError, ValueError):
        return {"success": False, "error": "limits must be integers"}
    limit = min(20, max(1, limit))
    per_provider = min(10, max(1, per_provider))
    max_extract = min(5, max(0, max_extract))
    page_char_limit = min(MAX_PAGE_CHAR_LIMIT, max(1_000, page_char_limit))
    total_char_budget = min(MAX_TOTAL_CHAR_BUDGET, max(1_000, total_char_budget))
    key = (_scope(), " ".join(query.lower().split()), mode, limit, per_provider,
           max_extract, page_char_limit, total_char_budget)
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached and cached[0] > now:
            _CACHE.move_to_end(key)
            # Defensive copy; consumers shouldn't be able to mutate cache.
            import copy
            payload = copy.deepcopy(cached[1])
            payload["cache_hit"] = True
            return payload
        if cached:
            del _CACHE[key]

    started_at = time.monotonic()
    names = ("tinyfish",) if mode == "free" else PROVIDERS
    futures: dict[Future, str] = {}
    status: dict[str, dict[str, Any]] = {}
    for name in names:
        fut = _submit(_search_one, name, query, per_provider)
        if fut is None:
            status[name] = {"ok": False, "error": "concurrency limit reached"}
        else:
            futures[fut] = name
    if futures:
        finished, _ = wait(futures, timeout=SEARCH_DEADLINE_S)
    else:
        finished = set()
    found: dict[str, list[dict[str, Any]]] = {}
    for fut, name in futures.items():
        if fut not in finished:
            status[name] = {"ok": False, "error": f"deadline exceeded ({SEARCH_DEADLINE_S}s)"}
            continue
        try:
            value = fut.result()
            found[name] = value["rows"]
            status[name] = {
                "ok": True, "count": len(value["rows"]), "latency_ms": value["latency_ms"],
                "raw_count": value["raw_count"],
                "invalid_rows": value["invalid_rows"],
                "within_provider_duplicates": value["within_provider_duplicates"],
                "limit_dropped": value["limit_dropped"],
            }
        except Exception as exc:
            LOG.warning("YuSearch %s failed (%s)", name, type(exc).__name__)
            status[name] = {"ok": False, "error": str(exc) if isinstance(exc, ProviderUnavailable) else "Provider failed (" + type(exc).__name__ + ")"}
    rows = fuse(found, limit)
    response: dict[str, Any] = {
        "success": any(v.get("ok") for v in status.values()),
        "query": query, "mode": mode, "cache_hit": False,
        "ranking": "weighted_rrf_k60", "total": len(rows), "providers": status, "results": rows,
    }
    if mode == "deep" and rows:
        if max_extract:
            response["extracted"], extraction_error = _extract_top(
                rows, max_extract, page_char_limit, total_char_budget
            )
            if extraction_error:
                response["extraction_error"] = extraction_error
        else:
            response["extracted"] = []
    if mode == "deep":
        extracted = response.get("extracted", [])
        response["extraction_summary"] = {
            "page_char_limit": page_char_limit,
            "total_char_budget": total_char_budget,
            "requested_max_pages": max_extract,
            "pages_returned": len(extracted),
            "chars_available_via_read": sum(doc["returned_chars"] for doc in extracted),
            "pages_truncated": sum(bool(doc["truncated"]) for doc in extracted),
        }
    response["statistics"] = summarize_sources(
        found, status, tuple(names), len(rows),
        round((time.monotonic() - started_at) * 1000),
    )
    groups = classify_sources(found)
    response.update(groups)
    response["statistics"]["source_groups_valid"] = source_groups_match_stats(
        groups, response["statistics"]
    )
    if mode == "deep":
        full_pages = response.get("extracted", [])
        if full_pages:
            result_id = _store_extracted_pages(full_pages)
            response["read_result_id"] = result_id
            response["read_tool"] = "yu_search_read"
            response["extracted"] = [
                {
                    **doc,
                    "page": idx,
                    "content": str(doc.get("content") or "")[:DEEP_INLINE_PREVIEW_CHARS],
                    "available_chars": len(str(doc.get("content") or "")),
                    "preview_chars": min(len(str(doc.get("content") or "")),
                                         DEEP_INLINE_PREVIEW_CHARS),
                    "needs_read": len(str(doc.get("content") or "")) > DEEP_INLINE_PREVIEW_CHARS,
                }
                for idx, doc in enumerate(full_pages, 1)
            ]
            _fit_deep_inline(response)
        else:
            response["extracted"] = []
        response["extraction_summary"]["chars_inlined"] = sum(
            len(doc.get("content", "")) for doc in response["extracted"]
        )
        response["extraction_summary"]["pages_needing_read"] = sum(
            bool(doc.get("needs_read")) for doc in response["extracted"]
        )
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic() + CACHE_TTL_S[mode], response)
        _CACHE.move_to_end(key)
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
    return response
