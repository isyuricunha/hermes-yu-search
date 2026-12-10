"""Offline YuSearch behavior tests. No network traffic or paid provider calls."""
import importlib.util
import json
import pathlib
import sys
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine


class FakeBase:
    def __init__(self, name, rows, *, error=None):
        self.name, self.rows, self.error = name, rows, error
        self.calls = 0
        self.fetches = 0

    def is_available(self):
        return True

    def search(self, query, limit=5):
        self.calls += 1
        if self.error:
            return {"success": False, "error": self.error}
        return {"success": True, "data": {"web": self.rows[:limit]}}

    def extract(self, urls, **kwargs):
        self.fetches += 1
        return [{"url": url, "title": "Page", "content": "Long source text " * 700}
                for url in urls]


class DeepExaWebSearchProvider(FakeBase):
    pass


class AdvancedTavilyWebSearchProvider(FakeBase):
    pass


class TinyFishWebSearchProvider(FakeBase):
    pass


def hit(url, title="Test", desc="snippet"):
    return {"url": url, "title": title, "description": desc}


def build():
    return {
        "exa": DeepExaWebSearchProvider("exa", [
            hit("https://example.org/article?utm_source=exa"), hit("https://exa.org/exa"),
        ]),
        "tavily": AdvancedTavilyWebSearchProvider("tavily", [
            hit("https://tavily.org/tavily"), hit("https://example.org/article?fbclid=abc"),
        ]),
        "tinyfish": TinyFishWebSearchProvider("tinyfish", [
            hit("https://example.org/article/"), hit("https://tinyfish.org/tinyfish"),
        ]),
    }


class YuSearchTests(unittest.TestCase):
    def setUp(self):
        with engine._CACHE_LOCK:
            engine._CACHE.clear()
        with engine._PAGE_CACHE_LOCK:
            engine._PAGE_CACHE.clear()
        self.providers = build()
        self.patch_provider = patch.object(engine, "_provider_by_name",
                                           side_effect=self.providers.get)
        self.patch_scope = patch.object(engine, "_scope", return_value="test-scope")
        self.patch_provider.start()
        self.patch_scope.start()

    def tearDown(self):
        self.patch_provider.stop()
        self.patch_scope.stop()

    def test_tracking_normalization_preserves_content_params(self):
        self.assertEqual(engine.canonical_url("https://EXAMPLE.org/a/?utm_source=x&fbclid=42&id=7"),
                         "https://example.org/a?id=7")
        self.assertNotEqual(engine.canonical_url("https://example.org/a?page=1"),
                            engine.canonical_url("https://example.org/a?page=2"))

    def test_reject_credentials_internal_and_non_http_urls(self):
        for url in ("http://127.0.0.1/private", "http://169.254.169.254/latest",
                    "https://user:pass@example.org/a", "file:///etc/passwd",
                    "http://mybox.local/x", "http://example.org:8888/x"):
            self.assertEqual(engine.canonical_url(url), "", url)

    def test_native_url_guard_rejects_sensitive_names_and_unsafe_urls(self):
        # Use the installed Hermes redactor, with only DNS/network safety mocked.
        try:
            from utils import url_safety
            from agent.redact import redact_for_egress
        except ImportError:
            self.skipTest("requires a native Hermes 1.0 runtime")
        with patch.object(url_safety, "is_safe_url", return_value=True) as safe:
            self.assertTrue(engine._safe_extract_url("https://example.org/a?page=1&q=hello"))
            safe.assert_called_once()
            for suffix in ("token=dummy", "token=***", "token=", "accessToken=dummy",
                           "%2561pi_key=dummy", "X-Amz-Signature=dummy"):
                with self.subTest(suffix=suffix):
                    self.assertFalse(engine._safe_extract_url("https://example.org/a?" + suffix))
            self.assertFalse(engine._safe_extract_url("http://127.0.0.1/"))
            safe.assert_called_once()
        with patch.object(url_safety, "is_safe_url", return_value=False):
            self.assertFalse(engine._safe_extract_url("https://example.org/a"))
        with patch.object(url_safety, "is_safe_url", side_effect=RuntimeError("fixture")):
            self.assertFalse(engine._safe_extract_url("https://example.org/a"))

    def test_weighted_rrf_deduplicates_across_engines(self):
        result = engine.run("finding research", mode="parallel")
        self.assertTrue(result["success"])
        self.assertEqual(result["total"], 4)
        first = result["results"][0]
        self.assertEqual(set(first["providers"]), {"exa", "tavily", "tinyfish"})
        self.assertEqual(first["positions"], {"exa": 1, "tavily": 2, "tinyfish": 1})
        self.assertTrue(first["rrf_score"] > result["results"][1]["rrf_score"])

    def test_free_calls_only_tinyfish(self):
        result = engine.run("free web query", mode="free")
        self.assertTrue(result["success"])
        self.assertEqual(self.providers["exa"].calls, 0)
        self.assertEqual(self.providers["tavily"].calls, 0)
        self.assertEqual(self.providers["tinyfish"].calls, 1)
        self.assertEqual(set(result["providers"]), {"tinyfish"})

    def test_parallel_calls_everyone(self):
        result = engine.run("cross provider query", mode="parallel")
        self.assertTrue(result["success"])
        self.assertEqual([self.providers[n].calls for n in engine.PROVIDERS], [1, 1, 1])

    def test_cache_prevents_additional_calls(self):
        first = engine.run("one query", mode="parallel")
        second = engine.run("one query", mode="parallel")
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual([self.providers[n].calls for n in engine.PROVIDERS], [1, 1, 1])

    def test_provider_error_degrades_gracefully(self):
        self.providers["tavily"].error = "simulated failure"
        result = engine.run("provider failure", mode="parallel")
        self.assertTrue(result["success"])
        self.assertFalse(result["providers"]["tavily"]["ok"])
        self.assertTrue(result["providers"]["exa"]["ok"])
        self.assertTrue(result["providers"]["tinyfish"]["ok"])

    def test_deep_extract_only_tinyfish_with_bounded_excerpts(self):
        with patch.object(engine, "_safe_extract_url", return_value=True):
            result = engine.run("deep analysis", mode="deep", max_extract=2)
        self.assertEqual(len(result["extracted"]), 2)
        self.assertEqual(self.providers["tinyfish"].fetches, 1)
        self.assertEqual(self.providers["tavily"].fetches, 0)
        self.assertEqual(self.providers["exa"].fetches, 0)
        self.assertTrue(all(len(d["content"]) <= 60000 for d in result["extracted"]))

    def test_mode_and_limit_validation(self):
        self.assertFalse(engine.run("A", mode="parallel")["success"])
        self.assertFalse(engine.run("test", mode="ultra")["success"])
        with patch.object(engine, "_safe_extract_url", return_value=True):
            result = engine.run("max limits", mode="deep", limit=999, max_extract=999)
        self.assertLessEqual(len(result["results"]), 20)
        self.assertLessEqual(len(result["extracted"]), 5)

    def test_missing_deep_override_refuses_downgrade(self):
        self.providers["exa"] = FakeBase("exa", [hit("https://exa.org/test")])
        result = engine.run("fallback safety", mode="parallel")
        self.assertFalse(result["providers"]["exa"]["ok"])
        self.assertIn("override", result["providers"]["exa"]["error"])

    def test_statistics_21_results_12_urls_math(self):
        # Four triple-provider URLs (8 repetitions), one Exa+Tavily URL
        # (1 repetition) and seven exclusive URLs => 21 rows, 12 URLs.
        common = [hit(f"https://source.example/item/{i}") for i in range(4)]
        pair = hit("https://source.example/shared-pair")
        self.providers["exa"].rows = common + [pair, hit("https://exa.example/solo1"),
                                                  hit("https://exa.example/solo2")]
        self.providers["tavily"].rows = common + [pair, hit("https://tavily.example/solo1"),
                                                     hit("https://tavily.example/solo2")]
        self.providers["tinyfish"].rows = common + [
            hit("https://tinyfish.example/solo1"), hit("https://tinyfish.example/solo2"),
            hit("https://tinyfish.example/solo3")]
        result = engine.run("math of multiple search providers", mode="parallel", limit=20)
        s = result["statistics"]
        self.assertTrue(s["accounting_valid"])
        self.assertTrue(s["all_selected_providers_succeeded"])
        self.assertEqual(s["raw_results"], 21)
        self.assertEqual(s["valid_results"], 21)
        self.assertEqual(s["unique_urls"], 12)
        self.assertEqual(s["cross_provider_duplicates"], 9)
        self.assertEqual(s["total_duplicates_removed"], 9)
        self.assertEqual(s["overlap"], {
            "exactly_one_provider": 7,
            "exactly_two_providers": 1,
            "exactly_three_providers": 4,
            "two_or_more_providers": 5,
        })
        self.assertEqual(s["exclusive_by_provider"], {"exa": 2, "tavily": 2, "tinyfish": 3})
        self.assertEqual(s["shared_by_provider"], {"exa": 5, "tavily": 5, "tinyfish": 4})
        self.assertEqual(s["pairwise_intersections_including_triples"], {
            "exa+tavily": 5, "exa+tinyfish": 4, "tavily+tinyfish": 4})
        self.assertEqual(result["total"], 12)
        self.assertGreaterEqual(s["elapsed_ms"], 0)

    def test_stats_count_all_unique_even_if_returned_is_capped(self):
        r = engine.run("cap on returned results", mode="parallel", limit=1)
        self.assertEqual(r["total"], 1)
        s = r["statistics"]
        self.assertEqual(s["valid_results"], 6)
        self.assertEqual(s["unique_urls"], 4)
        self.assertEqual(s["returned_results"], 1)
        self.assertEqual(s["omitted_by_result_limit"], 3)
        self.assertEqual(s["cross_provider_duplicates"], 2)
        self.assertTrue(s["accounting_valid"])

    def test_provider_internal_duplicates_and_invalid_rows(self):
        self.providers["exa"].rows = [
            hit("https://example.org/a?utm_source=foo"),
            hit("https://example.org/a?fbclid=bar"),
            hit("file:///etc/hosts"),
            hit("https://example.org/b"),
        ]
        self.providers["tavily"].rows = []
        self.providers["tinyfish"].rows = []
        result = engine.run("internal repeats and invalid rows", mode="parallel")
        s = result["statistics"]
        self.assertEqual(s["raw_results"], 4)
        self.assertEqual(s["valid_results"], 2)
        self.assertEqual(s["within_provider_duplicates"], 1)
        self.assertEqual(s["invalid_results"], 1)
        self.assertEqual(s["cross_provider_duplicates"], 0)
        self.assertEqual(s["total_duplicates_removed"], 1)
        self.assertTrue(s["accounting_valid"])

    def test_stats_cache_preserves_original_run_metrics(self):
        first = engine.run("cached stats with stable counts", mode="parallel")
        second = engine.run("cached stats with stable counts", mode="parallel")
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["statistics"], second["statistics"])
        self.assertTrue(second["statistics"]["accounting_valid"])

    def test_stats_after_partial_provider_failure(self):
        self.providers["exa"].error = "simulated Exa error"
        result = engine.run("partial stats", mode="parallel")
        stats = result["statistics"]
        self.assertFalse(stats["all_selected_providers_succeeded"])
        self.assertEqual(stats["raw_results"], 4)
        self.assertEqual(stats["valid_results"], 4)
        self.assertEqual(stats["unique_urls"], 3)
        self.assertEqual(stats["cross_provider_duplicates"], 1)
        self.assertEqual(stats["exclusive_by_provider"]["exa"], 0)
        self.assertTrue(stats["accounting_valid"])

    def test_v12_sources_classified_by_exact_membership(self):
        # Replicates the reported 21 results -> 17 unique URLs:
        # Exa+TinyFish 2, Tavily+TinyFish 2, Exa+Tavily 0,
        # Exa exclusive 5, Tavily exclusive 5, TinyFish exclusive 3.
        exa_tiny = ["https://z.ai/blog/glm-5.3-flash", "https://docs.z.ai/guides/glm"]
        tav_tiny = ["https://www.datacamp.com/blog/glm-5-3-flash",
                    "https://www.mindstudio.ai/blog/glm-5-3"]
        exa_only = [f"https://exa.example/unique/{i}" for i in range(5)]
        tav_only = [f"https://tavily.example/unique/{i}" for i in range(5)]
        tiny_only = [f"https://tinyfish.example/unique/{i}" for i in range(3)]
        self.providers["exa"].rows = [hit(url + "?utm_source=exa")
                                      for url in exa_tiny] + [hit(url) for url in exa_only]
        self.providers["tavily"].rows = [hit(url) for url in tav_tiny + tav_only]
        self.providers["tinyfish"].rows = [hit(url + "?fbclid=tracker")
                                          for url in exa_tiny + tav_tiny] + [
                                              hit(url) for url in tiny_only]
        response = engine.run("GLM flash source categorization", mode="parallel", limit=2)
        statistics = response["statistics"]
        exclusive = response["exclusive_sources"]
        shared = response["shared_sources"]
        self.assertEqual(statistics["valid_results"], 21)
        self.assertEqual(statistics["unique_urls"], 17)
        self.assertEqual(statistics["returned_results"], 2)
        self.assertEqual(statistics["omitted_by_result_limit"], 15)
        self.assertTrue(statistics["accounting_valid"])
        self.assertTrue(statistics["source_groups_valid"])
        self.assertEqual(set(exclusive["exa"]), set(exa_only))
        self.assertEqual(set(exclusive["tavily"]), set(tav_only))
        self.assertEqual(set(exclusive["tinyfish"]), set(tiny_only))
        self.assertEqual(set(shared["exa+tinyfish"]), set(exa_tiny))
        self.assertEqual(set(shared["tavily+tinyfish"]), set(tav_tiny))
        self.assertEqual(shared["exa+tavily"], [])
        self.assertEqual(shared["all_three"], [])
        # Even URLs omitted from results (limit 2) are correctly classified.
        self.assertTrue(set(tav_only).issubset(exclusive["tavily"]))
        self.assertNotIn(tav_tiny[0], exclusive["tavily"])
        self.assertNotIn(tav_tiny[1], exclusive["tavily"])

    def test_v12_triple_consensus_is_not_in_exact_pair_groups(self):
        common = [f"https://source.example/item/{i}" for i in range(4)]
        pair = "https://source.example/shared-pair"
        self.providers["exa"].rows = [hit(url) for url in common + [pair]] + [
            hit("https://exa.example/solo1"), hit("https://exa.example/solo2")]
        self.providers["tavily"].rows = [hit(url) for url in common + [pair]] + [
            hit("https://tavily.example/solo1"), hit("https://tavily.example/solo2")]
        self.providers["tinyfish"].rows = [hit(url) for url in common] + [
            hit(f"https://tinyfish.example/solo{i}") for i in range(3)]
        result = engine.run("three way source overlap", mode="parallel", limit=1)
        groups = result["shared_sources"]
        self.assertEqual(set(groups["all_three"]), set(common))
        self.assertEqual(groups["exa+tavily"], [pair])
        self.assertEqual(groups["exa+tinyfish"], [])
        self.assertEqual(groups["tavily+tinyfish"], [])
        self.assertTrue(result["statistics"]["source_groups_valid"])
        self.assertEqual(len(result["exclusive_sources"]["exa"]), 2)
        self.assertEqual(len(result["exclusive_sources"]["tinyfish"]), 3)

    def test_v12_free_mode_contains_only_tinyfish_urls(self):
        result = engine.run("free categorized sources", mode="free", limit=1)
        self.assertEqual(result["statistics"]["unique_urls"], 2)
        self.assertEqual(result["statistics"]["returned_results"], 1)
        self.assertTrue(result["statistics"]["source_groups_valid"])
        self.assertEqual(set(result["exclusive_sources"]["tinyfish"]),
                         {"https://example.org/article", "https://tinyfish.org/tinyfish"})
        self.assertEqual(result["exclusive_sources"]["exa"], [])
        self.assertEqual(result["exclusive_sources"]["tavily"], [])
        self.assertTrue(all(not urls for urls in result["shared_sources"].values()))

    def test_v12_partial_provider_error_does_not_invent_its_sources(self):
        self.providers["exa"].error = "API unavailable"
        result = engine.run("failed exa source classification", mode="parallel", limit=1)
        self.assertFalse(result["statistics"]["all_selected_providers_succeeded"])
        self.assertTrue(result["statistics"]["source_groups_valid"])
        self.assertEqual(result["exclusive_sources"]["exa"], [])
        self.assertEqual(result["shared_sources"]["exa+tavily"], [])
        self.assertEqual(result["shared_sources"]["exa+tinyfish"], [])
        self.assertEqual(result["shared_sources"]["all_three"], [])

    def test_v12_cached_lists_preserved(self):
        first = engine.run("cache classification", mode="parallel", limit=1)
        second = engine.run("cache classification", mode="parallel", limit=1)
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["exclusive_sources"], second["exclusive_sources"])
        self.assertEqual(first["shared_sources"], second["shared_sources"])
        self.assertTrue(second["statistics"]["source_groups_valid"])

    def test_v13_default_search_depth_and_description_cap(self):
        self.providers["exa"].rows = [
            hit(f"https://exa.example/long/{i}", desc="A" * 5000) for i in range(10)
        ]
        self.providers["tavily"].rows = [
            hit(f"https://tavily.example/long/{i}") for i in range(10)
        ]
        self.providers["tinyfish"].rows = [
            hit(f"https://tinyfish.example/long/{i}") for i in range(10)
        ]
        result = engine.run("v13 rich parallel defaults")
        self.assertEqual(result["mode"], "parallel")
        self.assertEqual(result["statistics"]["raw_results"], 30)
        self.assertEqual(result["statistics"]["valid_results"], 30)
        self.assertEqual(result["statistics"]["unique_urls"], 30)
        self.assertEqual(result["statistics"]["returned_results"], 20)
        self.assertEqual(result["statistics"]["omitted_by_result_limit"], 10)
        self.assertEqual(result["total"], 20)
        self.assertEqual(result["providers"]["exa"]["count"], 10)
        self.assertEqual(len(next(r for r in result["results"]
                                  if r["url"].startswith("https://exa.example/"))["description"]), 2000)
        self.assertNotIn("extracted", result)
        self.assertEqual([self.providers[k].fetches for k in engine.PROVIDERS], [0, 0, 0])
        self.assertTrue(result["statistics"]["source_groups_valid"])

    def test_v13_deep_default_5_pages_60k_each_300k_total(self):
        self.providers["tinyfish"].rows = [
            hit(f"https://docs.example/a/{i}") for i in range(5)
        ]
        def fake_fetch(urls, **_kwargs):
            return [{"url": url, "title": "Long page", "content": "X" * 75000}
                    for url in urls]
        with patch.object(engine, "_safe_extract_url", return_value=True), patch.object(
            self.providers["tinyfish"], "extract", side_effect=fake_fetch
        ) as mock_fetch:
            result = engine.run("v13 depth full rich text", mode="deep")
        self.assertEqual(mock_fetch.call_count, 1)
        self.assertEqual(len(mock_fetch.call_args.args[0]), 5)
        extracted = result["extracted"]
        self.assertEqual(len(extracted), 5)
        self.assertTrue(all(len(d["content"]) <= 6000 for d in extracted))
        self.assertEqual([d["available_chars"] for d in extracted], [60000] * 5)
        self.assertTrue(all(d["needs_read"] for d in extracted))
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 88000)
        for i in range(1, 6):
            full_page = engine.read_page(result["read_result_id"], page=i)
            self.assertTrue(full_page["success"])
            self.assertEqual(len(full_page["content"]), 60000)
            self.assertFalse(full_page["has_more"])
        self.assertEqual([d["original_chars"] for d in extracted], [75000] * 5)
        self.assertTrue(all(d["truncated"] for d in extracted))
        self.assertEqual(result["extraction_summary"]["chars_available_via_read"], 300000)
        self.assertLessEqual(result["extraction_summary"]["chars_inlined"], 30000)
        self.assertEqual(result["extraction_summary"]["pages_truncated"], 5)
        self.assertEqual(result["extraction_summary"]["page_char_limit"], 60000)
        self.assertEqual(result["extraction_summary"]["total_char_budget"], 300000)
        self.assertTrue(result["statistics"]["source_groups_valid"])

    def test_v13_custom_aggregate_budget_with_mixed_pages(self):
        self.providers["tinyfish"].rows = [hit(f"https://docs.example/b/{i}") for i in range(5)]
        with patch.object(engine, "_safe_extract_url", return_value=True), patch.object(
            self.providers["tinyfish"], "extract",
            side_effect=lambda urls, **_: [{"url": u, "content": "Z" * 100000} for u in urls]
        ):
            result = engine.run("budget cut", mode="deep", total_char_budget=90000)
        self.assertEqual([d["returned_chars"] for d in result["extracted"]],
                         [60000, 30000, 0, 0, 0])
        self.assertEqual(result["extraction_summary"]["chars_available_via_read"], 90000)
        self.assertEqual(result["extraction_summary"]["pages_truncated"], 5)
        self.assertTrue(all(d["truncated"] for d in result["extracted"]))

    def test_v13_page_limit_and_budget_are_part_of_cache_key(self):
        self.providers["tinyfish"].rows = [hit(f"https://docs.example/c/{i}") for i in range(5)]
        with patch.object(engine, "_safe_extract_url", return_value=True), patch.object(
            self.providers["tinyfish"], "extract",
            side_effect=lambda urls, **_: [{"url": u, "content": "C" * 100000} for u in urls]
        ) as fetch:
            first = engine.run("deep cache budget", mode="deep", page_char_limit=5000,
                               total_char_budget=10000)
            second = engine.run("deep cache budget", mode="deep", page_char_limit=5000,
                                total_char_budget=10000)
            third = engine.run("deep cache budget", mode="deep", page_char_limit=8000,
                               total_char_budget=10000)
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertFalse(third["cache_hit"])
        self.assertEqual(first["extraction_summary"]["chars_available_via_read"], 10000)
        self.assertEqual(first["extraction_summary"]["page_char_limit"], 5000)
        self.assertEqual(third["extraction_summary"]["page_char_limit"], 8000)
        self.assertEqual(fetch.call_count, 2)

    def test_v13_deep_zero_pages_is_permitted(self):
        result = engine.run("no pages", mode="deep", max_extract=0)
        self.assertEqual(result["extracted"], [])
        self.assertEqual(result["extraction_summary"]["pages_returned"], 0)
        self.assertEqual(result["extraction_summary"]["chars_available_via_read"], 0)

    def test_v13_read_does_not_refetch_and_supports_offsets(self):
        self.providers["tinyfish"].rows = [hit("https://docs.example/page")]
        with patch.object(engine, "_safe_extract_url", return_value=True), patch.object(
            self.providers["tinyfish"], "extract",
            side_effect=lambda urls, **_: [{"url": u, "content": "A" * 40000 + "B" * 40000}
                                           for u in urls]
        ) as fetch:
            result = engine.run("reusable page text", mode="deep")
        page_id = result["read_result_id"]
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(result["extracted"][0]["available_chars"], 60000)
        first = engine.read_page(page_id, page=1, limit_chars=40000)
        self.assertTrue(first["success"])
        self.assertEqual(first["content"], "A" * 40000)
        self.assertTrue(first["has_more"])
        second = engine.read_page(page_id, page=1, offset=first["next_offset"],
                                  limit_chars=40000)
        self.assertEqual(second["content"], "B" * 20000)
        self.assertIsNone(second["next_offset"])
        self.assertFalse(second["has_more"])
        self.assertEqual(fetch.call_count, 1)

    def test_v13_read_caps_json_for_newline_heavy_documents(self):
        self.providers["tinyfish"].rows = [hit("https://docs.example/newlines")]
        with patch.object(engine, "_safe_extract_url", return_value=True), patch.object(
            self.providers["tinyfish"], "extract",
            side_effect=lambda urls, **_: [{"url": u, "content": "\n" * 70000}
                                           for u in urls]
        ):
            result = engine.run("newline test", mode="deep")
        page_id = result["read_result_id"]
        output = engine.read_page(page_id, page=1)
        self.assertTrue(output["success"])
        self.assertLessEqual(len(json.dumps(output, ensure_ascii=False)), 88000)
        self.assertTrue(output["has_more"])
        self.assertGreater(output["returned_chars"], 0)
        resumed = engine.read_page(page_id, page=1, offset=output["next_offset"])
        self.assertGreater(resumed["returned_chars"], 0)
        self.assertLessEqual(len(json.dumps(resumed, ensure_ascii=False)), 88000)
        self.assertFalse(resumed["has_more"])

    def test_v13_read_scope_and_expiry_protection(self):
        self.providers["tinyfish"].rows = [hit("https://docs.example/locked")]
        with patch.object(engine, "_safe_extract_url", return_value=True):
            result = engine.run("locked extraction", mode="deep")
        page_id = result["read_result_id"]
        with patch.object(engine, "_scope", return_value="other-profile"):
            self.assertFalse(engine.read_page(page_id, page=1)["success"])
        self.assertFalse(engine.read_page(page_id, page=9)["success"])
        with engine._PAGE_CACHE_LOCK:
            expire, scope, docs = engine._PAGE_CACHE[page_id]
            engine._PAGE_CACHE[page_id] = (0.0, scope, docs)
        self.assertFalse(engine.read_page(page_id, page=1)["success"])

    def test_plugin_entrypoint_schema_and_handler(self):
        spec = importlib.util.spec_from_file_location(
            "yu_search_plugin", ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        class Context:
            def register_skill(self, name, path, description):
                self.skill = (name, path, description)
            def __init__(self):
                self.tools = {}
            def register_tool(self, **kwargs):
                self.tools[kwargs["name"]] = kwargs
        ctx = Context()
        module.register(ctx)
        self.assertEqual(set(ctx.tools), {"yu_search", "yu_search_read"})
        with patch.object(module, "run", engine.run):
            result = json.loads(ctx.tools["yu_search"]["handler"](
                {"query": "plugin test", "mode": "free"}
            ))
        self.assertTrue(result["success"])
        self.assertEqual(self.providers["exa"].calls, 0)
        missing = json.loads(ctx.tools["yu_search_read"]["handler"](
            {"result_id": "nonexistent", "page": 1}
        ))
        self.assertFalse(missing["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
