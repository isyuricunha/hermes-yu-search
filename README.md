# Hermes YuSearch

An isolated Hermes plugin with optional search and cached-read tools, `yu_search`. It never changes the configured Hermes web backends.

## Purpose and use cases

Combine configured search providers for broader research coverage without replacing Hermes' web backend. Provide explicit source rankings and bounded cached extracts, with a free-mode option and separate provider cost considerations.

Typical use cases:

- Find official documentation and corroborating sources for a technical decision.
- Compare search coverage across configured providers using parallel mode.
- Use deep mode to inspect top page extracts, or free mode when paid provider search is not desired.

## Modes

- `free`: TinyFish Search only (free endpoint)
- `parallel`: Exa Deep + Tavily Advanced + TinyFish Search concurrently
- `deep`: same three searches, plus free TinyFish Fetch for up to **5** top results (0 disables Fetch); complete fetched text is available through the separate `yu_search_read` tool.

## Implementation

Uses the *already-registered* Hermes web provider objects rather than copying credentials or calling MCP tools. It verifies that Exa and Tavily point to the existing Deep and Advanced overrides (fail-closed if missing), uses a bounded 6-worker pool and timeouts, merges results by canonical URL, strips only known tracking query parameters for dedupe, and scores via weighted reciprocal rank fusion (RRF k=60). Shows per-source result positions and provider errors; sources are untrusted search results, not verified facts.

In-memory per-Hermes-scope cache: 120s `free`, 180s `parallel`/`deep`, maximum 96 entries. No files, database, new secrets, processes, or external network listeners. No model calls for re-ranking. By default up to 20 consolidated results, 10 per provider, and 5 fetched pages. Fetched full text is capped at 60,000 characters per page and 300,000 aggregate characters per deep run; text stays in the cache for paging rather than inlining everything.

**Costs:** Exa Deep and Tavily Advanced incur their ordinary vendor usage in `parallel` and `deep`. TinyFish uses **only Search/Fetch**; no Agent/Browser invocation. Existing TinyFish credit policies `browser: deny` and `agent: deny` remain unchanged. The plugin does not provide a financial hard cap on Exa/Tavily.

## Statistics (v1.1)

Every successful YuSearch call now includes a `statistics` object **computed from all valid source results before the final result limit**. Never manually derive overlap/exclusive numbers by counting only the `results` display.

- `raw_results`: number of provider-returned records, including invalid and internally repeated entries.
- `valid_results`: accepted provider-URL occurrences after per-provider normalization and deduplication.
- `unique_urls`: distinct canonical URLs across all successful providers, **before** the final `limit`.
- `returned_results` and `omitted_by_result_limit`: displayed shortlist and omitted unique URLs.
- `invalid_results`, `provider_limit_dropped`: excluded rows and results over the per-provider cap.
- `within_provider_duplicates`: repeated canonical URLs within a provider.
- `cross_provider_duplicates`: repeat URL *occurrences* across providers (valid_results - unique_urls).
- `total_duplicates_removed`: within-provider + cross-provider duplicate occurrences.
- `overlap.exactly_one_provider`, `exactly_two_providers`, `exactly_three_providers`: exact distribution. `two_or_more_providers` is two+three.
- `exclusive_by_provider`: distinct URLs found by only that provider.
- `shared_by_provider`: URLs found by that provider AND at least one other.
- `pairwise_intersections_including_triples`: pair overlaps **include** URLs found by all three; don't add these counts to compute unique shared URLs.
- `per_provider.<name>.raw/valid/exclusive/shared/share_of_all_unique_pct`: per-engine accounting, alongside timings and errors in the outer `providers` object.
- `elapsed_ms`: entire search execution time, including deep fetch when requested (not the sum of provider latencies). On cache hit the metric describes the **original cached execution**.
- `all_selected_providers_succeeded`: false if any selected provider fails or times out; numbers cover only successful providers.
- `accounting_valid`: arithmetic consistency check. Must be true. In the three-provider case: `cross_provider_duplicates == exactly_two_providers + 2*exactly_three_providers`.

Example: 21 valid occurrences, 12 unique URLs, 9 cross-provider duplicates **cannot** result from just 4 shared URLs among three providers. The tool now supplies the exact shared counts and exclusives instead of leaving them to model arithmetic.

## Exact source lists (v1.2)

The tool returns **two top-level structures**, built from **all valid canonical URLs from successful providers, before the final `limit`**:

```json
{
  "exclusive_sources": {
    "exa": ["https://example.org/only-exa"],
    "tavily": ["https://example.org/only-tavily"],
    "tinyfish": ["https://example.org/only-tinyfish"]
  },
  "shared_sources": {
    "exa+tavily": ["https://example.org/both-not-tinyfish"],
    "exa+tinyfish": [],
    "tavily+tinyfish": [],
    "all_three": ["https://example.org/all-three"]
  }
}
```

- **Exclusive** means found by *only* that provider; **shared pairs** mean *exactly those two*, excluding any URL found by a third provider.
- `all_three` holds the three-provider consensus by itself, and is never copied into any pair group.
- This differs from `statistics.pairwise_intersections_including_triples`: those numerical pairwise intersections **include** triple overlaps.
- All returned URLs are canonicalized for deduplication: common tracking query parameters/fragments removed, content-changing parameters preserved. Each URL appears in exactly one of these lists. The lists are ordered by global weighted RRF score.
- `statistics.source_groups_valid` checks that the lists are complete, mutually disjoint, and exactly match the v1.1 accounting. It should always be `true`.
- When `mode=free`, Exa/Tavily exclusive and shared lists are empty: those providers were not queried (this is **not** evidence that they cannot find those URLs).
- If a provider fails or times out, its lists are empty and `statistics.all_selected_providers_succeeded` is false. Never claim exclusivity *across all three engines* when not all three succeeded.
- The lists include URLs outside the `results` top-N limit (up to 30 distinct URLs with the current maximum 10 results per provider). For source reporting, **trust these exact lists**, not ad-hoc reclassification of `results` or names guessed from URL titles.

## Rich-context research profile (v1.3)

Default `yu_search`: `mode=parallel`, `limit=20`, `per_provider=10`. The same query runs concurrently on Exa Deep, Tavily Advanced and TinyFish. Search-result descriptions may contain up to **2,000 characters** each, if the provider supplies that much text. `free` stays TinyFish-only; `parallel` does NOT fetch full pages.

`mode=deep` performs the parallel search, then one TinyFish Fetch batch for up to **5** ranked, safe URLs. Configurable parameters: `max_extract` 0-5 (default 5), `page_char_limit` up to 60,000 (default 60,000), `total_char_budget` up to 300,000 (default 300,000). Fetch timeout is 110s. This budget is about **character volume**, not the model's token context window.

**Why a second read tool?** Hermes automatically persists any normal tool result larger than about **100,000 characters** and limits a tool batch to **200,000 characters** (for a large-window model). A single response containing five 60k-character pages would therefore NOT reach the model directly. `yu_search` keeps the complete fetched texts in memory and returns page metadata + short excerpts, below ~88k serialized characters. It provides `read_result_id` and individual 1-based page numbers.

Use `yu_search_read(result_id, page, offset=0, limit_chars=60000)` to load the actual page content without ANY additional web/API call. If `has_more` is true, continue from `next_offset`. Keep to **one or two page-read tools per tool round** so Hermes doesn't spillover results due to its per-turn aggregate budget; read more pages in subsequent rounds. For user-requested thorough research, read the relevant pages rather than trusting previews alone.

`extraction_summary.chars_available_via_read` reports the retained full excerpts (at most 300,000); `chars_inlined` reports only the previews delivered immediately; `pages_needing_read` counts pages with additional text. Per-page `available_chars`, `preview_chars`, and `needs_read` make this clear. The full-page cache is per Hermes home/profile, lasts one hour, and stores up to 32 recent deep runs; it is cleared on gateway restart/reload. Full text isn't persisted permanently by YuSearch.

The plugin doesn't change the base `web.search_backend: exa`, `web.extract_backend: tavily`, any TinyFish credit policies or the Hermes tool budget. `parallel`/`deep` continue to consume the normal Exa and Tavily quotas, while TinyFish Search/Fetch are free per the current plugin's declaration.

## Examples

`yu_search({"query":"models benchmark 2026", "mode":"parallel", "limit":20})`

`yu_search({"query":"latest documentation", "mode":"free"})`

`yu_search({"query":"deep topic analysis", "mode":"deep", "limit":20, "max_extract":5})`

`yu_search_read({"result_id":"<read_result_id returned by yu_search>", "page":1, "limit_chars":60000})`

## Operational notes

- New Hermes sessions may be required to reveal newly registered tools.
- Tests run offline using fake providers. One controlled live query can be run via the existing Hermes tool once deployed.
- Plugin is kept at `~/.hermes/plugins/yu-search`, so Hermes core updates don't overwrite it.
- Provider calls use the user's registered plugin settings, including Exa Deep and Tavily Advanced overrides.

## Installation and compatibility

    hermes plugins install isyuricunha/hermes-yu-search --enable

Requires Hermes Agent 1.0.0 or a compatible later 1.x release with the native web provider registry, native URL safety, and an available TinyFish Search/Fetch provider for free and deep modes. Parallel/deep use compatible registered Deep Exa and Advanced Tavily provider implementations; this repository does not supply those overrides or credentials. Missing providers are reported; the plugin does not replace your configured backends. Use native provider configuration and explicitly authorize any metered calls. The bundled skill yu-search:researching-with-yu-search is automatically registered. No network calls are made by the offline tests.

    python -B -m unittest discover -s tests -v

## License

MIT.

### Hermes 1.0 compatibility

Deep extraction uses the forced native URL credential redactor and SSRF validator. Credential-named parameters, including empty and already masked values, unsafe addresses, and unavailable security APIs prevent extraction. Run the native compatibility tests with `hermes --run-module unittest discover -s tests -p test_engine.py`.

## Release automation

After the test jobs pass on `main`, the workflow runs `@semantic-release/core` with locked dependencies under `release/`. Conventional Commits determine the next stable version. A release updates the version stamps and changelog, then verifies the Git tag and GitHub release. CI and documentation changes alone do not require a version bump.

Run `node --test release/manifest.test.mjs` from the checkout root with Node.js 26 to check version handling without publishing. After a release, fast-forward a clean development checkout with `git pull --ff-only`. Update the installed plugin separately with `hermes plugins update yu-search`.

If publication stops after a version commit, compare the tested commit, changelog, tag, Git notes and GitHub release before retrying. Restore only missing artifacts from the verified release commit. Never move a published tag.
