"""YuSearch: optional multi-provider search for Hermes. Does not alter web backends."""
from __future__ import annotations

import json
from typing import Any
from .engine import run, read_page

SCHEMA = {
    "name": "yu_search",
    "description": (
        "Search Exa Deep, Tavily Advanced, and TinyFish in parallel; deduplicate URLs, "
        "combine ranks, and show which engines found each source. Use for complex, "
        "comparative, multi-source, or comprehensive research; ordinary searches should "
        "continue using web_search (Exa Deep). Modes: free (TinyFish Search only), "
        "parallel (all three), deep (all three plus TinyFish FREE Fetch on best results). "
        "Exa and Tavily calls consume their own quota/credits; never calls TinyFish Agent "
        "or paid browser tools. The statistics field reports exact raw, unique, shared and "
        "exclusive URL counts, overlap per provider/pair, duplicates removed and elapsed_ms. "
        "Use these precomputed statistics instead of recounting the displayed top results. "
        "Use exclusive_sources and shared_sources for EXACT source attribution, including "
        "URLs omitted from the top-results limit. Pairwise source lists contain URLs found "
        "by exactly two providers; all_three is separate. Do not classify a shared URL as "
        "exclusive or infer URL membership from the limited results list. "
        "In parallel mode defaults to 10 hits/provider and 20 merged results; deep mode "
        "can fetch up to 5 pages, 60k characters/page, max 300k characters total "
        "from FREE TinyFish Fetch (no paid browser). Control deep text volume with "
        "page_char_limit and total_char_budget. IMPORTANT: Hermes persists tool outputs "
        "above ~100k chars, so deep returns short previews plus read_result_id and "
        "page indexes. Use yu_search_read with this ID and pages 1..5 to read full "
        "60k-char excerpts individually WITHOUT another web/API call. Read all relevant "
        "pages when the user asks for comprehensive research. Results contain URLs to cite, "
        "not verified claims."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Research query, 2-600 characters."},
            "mode": {
                "type": "string", "enum": ["free", "parallel", "deep"],
                "description": "free=TinyFish only, parallel=all three, deep=all three plus top-page free fetch. Default parallel.",
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 20,
                      "description": "Maximum consolidated results, default 20."},
            "per_provider": {"type": "integer", "minimum": 1, "maximum": 10,
                             "description": "Top results fetched per provider, default 10."},
            "max_extract": {"type": "integer", "minimum": 0, "maximum": 5,
                            "description": "Deep mode only: pages to fetch with free TinyFish, default 5."},
            "page_char_limit": {"type": "integer", "minimum": 1000, "maximum": 60000,
                                "description": "Deep mode: max text characters per fetched page, default 60000."},
            "total_char_budget": {"type": "integer", "minimum": 1000, "maximum": 300000,
                                  "description": "Deep mode: max TOTAL fetched text characters across all pages, default 300000."},
        },
        "required": ["query"],
    },
}


def handle(args: dict[str, Any] | None = None, **_kwargs: Any) -> str:
    values = args if isinstance(args, dict) else {}
    result = run(
        query=values.get("query", ""),
        mode=values.get("mode", "parallel"),
        limit=values.get("limit", 20),
        per_provider=values.get("per_provider", 10),
        max_extract=values.get("max_extract", 5),
        page_char_limit=values.get("page_char_limit", 60000),
        total_char_budget=values.get("total_char_budget", 300000),
    )
    return json.dumps(result, ensure_ascii=False)


READ_SCHEMA = {
    "name": "yu_search_read",
    "description": (
        "Read the FULL cached text of one page from a previous yu_search deep search "
        "(no new network/API calls or charges). Call with the read_result_id from "
        "yu_search, page 1..5, default up to 60000 characters. Read relevant pages "
        "rather than relying on brief previews. Gateway-local cache expires after "
        "1 hour or when gateway restarts."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "result_id": {"type": "string", "description": "read_result_id returned by yu_search deep."},
            "page": {"type": "integer", "minimum": 1, "maximum": 5,
                     "description": "1-indexed page number in the extraction result."},
            "offset": {"type": "integer", "minimum": 0, "description": "Character offset, default 0."},
            "limit_chars": {"type": "integer", "minimum": 1, "maximum": 60000,
                            "description": "Characters to read, default 60000."},
        },
        "required": ["result_id", "page"],
    },
}


def handle_read(args: dict[str, Any] | None = None, **_kwargs: Any) -> str:
    values = args if isinstance(args, dict) else {}
    result = read_page(
        result_id=values.get("result_id", ""),
        page=values.get("page", 1),
        offset=values.get("offset", 0),
        limit_chars=values.get("limit_chars", 60000),
    )
    return json.dumps(result, ensure_ascii=False)


def register(ctx: Any) -> None:
    from pathlib import Path
    ctx.register_skill('researching-with-yu-search', Path(__file__).resolve().parent / "skills" / 'researching-with-yu-search' / "SKILL.md", description='Run multi-source research and read exact cached source extracts.')
    ctx.register_tool(
        name="yu_search",
        toolset="web",
        schema=SCHEMA,
        handler=handle,
        description=SCHEMA["description"],
        emoji="🔎",
    )
    ctx.register_tool(
        name="yu_search_read",
        toolset="web",
        schema=READ_SCHEMA,
        handler=handle_read,
        description=READ_SCHEMA["description"],
        emoji="📖",
    )
