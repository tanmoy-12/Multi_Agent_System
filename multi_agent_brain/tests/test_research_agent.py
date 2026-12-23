"""Tests for the research agent.

No test here reaches the network. Providers, the page fetcher and the model are all
replaced with fakes, because a test that depends on what Wikipedia says today is a
test that fails for reasons having nothing to do with this code.

The tests that matter most are the citation ones. Everything else protects a feature;
those protect the property the agent exists for -- that a number with a [3] after it
really came from source 3.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest

from multi_agent_brain.agents.research import ResearchAgent
from multi_agent_brain.agents.research.citations import (
    CitationVerifier, CitedAnswer, build_evidence_block, clean_answer_text,
    content_words, normalize_for_match, parse_cited_answer, strip_citation_markers,
)
from multi_agent_brain.agents.research.depth import (
    PROFILES, VALID_DEPTHS, normalize_depth, profile_for,
)
from multi_agent_brain.agents.research.netguard import (
    canonical_url, check_url, registrable_host,
)
from multi_agent_brain.agents.research.passages import (
    build_passages, clean_text, source_to_passages,
)
from multi_agent_brain.agents.research.planner import (
    build_plan, keywords, needs_live_information, merge_model_plan,
    strip_directives, wants_scholarship,
)
from multi_agent_brain.agents.research.providers.base import (
    ProviderError, ProviderOutcome, provider_call,
)
from multi_agent_brain.agents.research.providers.fetch import (
    FetchedPage, html_to_text, _classify, _decode,
)
from multi_agent_brain.agents.research.reporting import build_digest, build_report
from multi_agent_brain.agents.research.sources import (
    Source, credibility, dedupe_sources, filter_by_year, rank_sources, relevance,
    term_weights,
)
from multi_agent_brain.llm.ollama_client import VisionBackendError
from multi_agent_brain.scheduler.execution_context import ExecutionContext


# =============================================================================
# fakes
# =============================================================================

class FakeClient:
    """Stands in for OllamaClient. Replays scripted replies and records prompts."""

    def __init__(self, replies: Optional[List[Any]] = None, model: str = "fake-model"):
        self.replies = list(replies or [])
        self.model = model
        self.prompts: List[str] = []
        self.systems: List[str] = []
        self.calls = 0

    async def generate(self, prompt: str, *, system: Optional[str] = None, **kwargs):
        self.calls += 1
        self.prompts.append(prompt)
        self.systems.append(system or "")
        if not self.replies:
            raise VisionBackendError("no more scripted replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_context(description: str = "What is the current UK inflation rate?",
                 inputs: Optional[Dict[str, Any]] = None,
                 metadata: Optional[Dict[str, Any]] = None,
                 tools=None) -> ExecutionContext:
    return ExecutionContext(
        task_id="T1", user_goal="goal", task_description=description,
        resolved_inputs=inputs or {}, available_tools=list(tools or []),
        metadata=metadata or {})


def make_source(**kwargs) -> Source:
    base = dict(title="A source", url="https://example.com/a", provider="Tavily",
                source_type="web", snippet="Some text about the subject.")
    base.update(kwargs)
    return Source(**base)


def answer_json(answer: str, citations: List[int], quotes: List[Dict[str, Any]],
                insufficient: bool = False) -> str:
    return json.dumps({"answer": answer, "citations": citations, "quotes": quotes,
                       "insufficient_evidence": insufficient, "missing": ""})


@pytest.fixture
def agent(tmp_path):
    def build(replies=None, **kwargs):
        kwargs.setdefault("output_dir", str(tmp_path / "research"))
        kwargs.setdefault("allow_network", True)
        return ResearchAgent(text_client=FakeClient(replies), **kwargs)
    return build


@pytest.fixture
def offline_sources(monkeypatch):
    """Replace every network entry point with controllable fakes."""
    state: Dict[str, Any] = {
        "web": [], "academic": [], "pages": {}, "web_errors": [], "queries": [],
    }

    async def fake_web_search(query, limit, **kwargs):
        state["queries"].append(query)
        return ProviderOutcome(items=list(state["web"]),
                               providers_used=["FakeWeb"] if state["web"] else [],
                               errors=list(state["web_errors"]))

    async def fake_academic_search(query, limit, providers=None):
        if not state["academic"]:
            return []
        return [ProviderOutcome(items=list(state["academic"]),
                                providers_used=["FakeAcademic"])]

    async def fake_fetch_pages(urls, **kwargs):
        return {url: state["pages"].get(url, FetchedPage(
            url=url, status="failed", detail="not in the fake page store"))
            for url in urls}

    import multi_agent_brain.agents.research.research_agent as module
    monkeypatch.setattr(module, "web_search", fake_web_search)
    monkeypatch.setattr(module, "academic_search", fake_academic_search)
    monkeypatch.setattr(module, "fetch_pages", fake_fetch_pages)
    return state


# =============================================================================
# netguard -- the SSRF boundary
# =============================================================================

class TestUrlSafety:
    @pytest.mark.parametrize("url,reason", [
        ("http://localhost:11434/api/generate", "loopback"),
        ("http://127.0.0.1/", "public"),
        ("http://[::1]/", "public"),
        ("http://[::ffff:127.0.0.1]/", "public"),
        ("http://169.254.169.254/latest/meta-data/", "public"),
        ("http://10.0.0.5/admin", "public"),
        ("http://192.168.1.1/", "public"),
        ("http://172.16.0.1/", "public"),
        ("http://printer.local/", "machine-local"),
        ("http://service.internal/", "machine-local"),
        ("file:///etc/passwd", "http"),
        ("data:text/html,<h1>x</h1>", "http"),
        ("ftp://example.com/x", "http"),
        ("http://user:pass@example.com/", "credentials"),
        ("", "no URL"),
        ("not a url", "http"),
    ])
    def test_dangerous_urls_are_refused(self, url, reason):
        verdict = check_url(url)
        assert not verdict.allowed, f"{url} should have been refused"
        assert reason in verdict.reason

    def test_a_public_url_is_allowed(self):
        assert check_url("https://example.com/page").allowed

    def test_a_literal_public_ip_is_allowed_without_dns(self):
        assert check_url("https://93.184.216.34/", resolve=False).allowed

    def test_a_literal_private_ip_is_refused_even_without_dns(self):
        # resolve=False must not become a bypass: the address is right there.
        assert not check_url("http://10.1.2.3/", resolve=False).allowed

    def test_the_verdict_is_falsy_when_refused(self):
        assert not check_url("http://localhost/")
        assert check_url("https://example.com/")


class TestCanonicalUrl:
    @pytest.mark.parametrize("raw,expected", [
        ("https://WWW.Example.com/Path/?utm_source=x&id=7#frag",
         "https://example.com/Path?id=7"),
        ("http://example.com:80/path/", "http://example.com/path"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("https://example.com/a?fbclid=123&gclid=9", "https://example.com/a"),
        ("https://example.com", "https://example.com/"),
    ])
    def test_canonicalisation(self, raw, expected):
        assert canonical_url(raw) == expected

    def test_path_case_is_preserved(self):
        # Paths are case-sensitive on most servers; folding them merges real pages.
        assert canonical_url("https://x.com/A") != canonical_url("https://x.com/a")

    def test_registrable_host_drops_www(self):
        assert registrable_host("https://www.bbc.co.uk/news") == "bbc.co.uk"
        assert registrable_host("not a url") == ""


# =============================================================================
# sources
# =============================================================================

class TestSource:
    def test_doi_is_normalised_from_every_shape(self):
        for raw in ("10.1234/abc", "https://doi.org/10.1234/abc",
                    "doi:10.1234/abc", "DOI:10.1234/abc"):
            assert make_source(doi=raw).doi == "10.1234/abc"

    def test_an_invalid_doi_is_recorded_but_not_valid(self):
        source = make_source(doi="not-a-doi")
        assert source.doi == "not-a-doi"
        assert not source.doi_valid

    def test_year_is_read_from_any_date_shape(self):
        assert make_source(published="2024-03-01").year == 2024
        assert make_source(published="2024").year == 2024
        assert make_source(published="March 2024").year == 2024
        assert make_source(published="").year is None

    def test_the_year_regex_actually_matches(self):
        # The code this replaces wrote the pattern as r"(\\d{4})", which matches a
        # literal backslash and so never matched a year; every date filter then
        # discarded every result.
        assert make_source(published="2020-01-01").year == 2020

    def test_evidence_text_prefers_page_then_abstract_then_snippet(self):
        assert make_source(content="page", abstract="abs",
                           snippet="snip").evidence_text == "page"
        assert make_source(abstract="abs", snippet="snip").evidence_text == "abs"
        assert make_source(snippet="snip").evidence_text == "snip"
        assert make_source(snippet="").evidence_text == ""

    def test_text_origin_names_where_the_evidence_came_from(self):
        assert make_source(content="x").text_origin == "page"
        assert make_source(abstract="x", snippet="").text_origin == "abstract"
        assert make_source(snippet="x").text_origin == "snippet"
        assert make_source(snippet="").text_origin == "none"

    def test_reference_line_carries_what_a_reader_needs(self):
        line = make_source(title="T", authors=["A B", "C D"], journal="J",
                           published="2024", doi="10.1/x").reference(3)
        assert line.startswith("[3] T")
        for part in ("A B, C D", "J", "2024", "doi:10.1/x", "example.com", "accessed"):
            assert part in line

    def test_many_authors_are_abbreviated(self):
        line = make_source(authors=["A", "B", "C", "D", "E"]).reference(1)
        assert "et al." in line


class TestCredibility:
    def test_a_peer_reviewed_paper_with_a_doi_scores_high(self):
        source = make_source(source_type="academic", doi="10.1234/abc",
                             url="https://nature.com/x", content="full text here",
                             authors=["A"], published="2024")
        assert credibility(source)["label"] == "high"

    def test_a_snippet_only_blog_scores_low(self):
        source = make_source(url="https://medium.com/@x/y", snippet="opinion")
        assert credibility(source)["label"] == "low"

    def test_every_contribution_is_explained(self):
        result = credibility(make_source(source_type="academic", doi="10.1/x"))
        assert result["reasons"]
        assert all("+" in reason or "-" in reason or "0.00" in reason
                   for reason in result["reasons"])

    def test_the_score_disclaims_being_a_probability(self):
        assert "not a probability" in credibility(make_source())["note"]

    def test_a_preprint_scores_below_a_peer_reviewed_paper(self):
        common = dict(doi="10.1/x", url="https://arxiv.org/a", abstract="text")
        preprint = credibility(make_source(source_type="preprint", **common))
        paper = credibility(make_source(source_type="academic", **common))
        assert preprint["score"] < paper["score"]


class TestDedupe:
    def test_the_same_doi_collapses_across_providers(self):
        merged = dedupe_sources([
            make_source(title="Paper", url="https://a.com/1", doi="10.1234/x",
                        provider="OpenAlex", abstract="the full abstract"),
            make_source(title="Paper", url="https://b.com/2",
                        doi="https://doi.org/10.1234/x",
                        provider="Crossref", journal="JMLR"),
        ])
        assert len(merged) == 1
        assert merged[0].abstract == "the full abstract"
        assert merged[0].journal == "JMLR"      # the poorer record filled a gap
        assert "OpenAlex" in merged[0].provider and "Crossref" in merged[0].provider

    def test_tracking_parameters_do_not_defeat_deduplication(self):
        merged = dedupe_sources([
            make_source(url="https://example.com/article?utm_source=twitter"),
            make_source(url="https://www.example.com/article/"),
        ])
        assert len(merged) == 1

    def test_distinct_documents_are_kept(self):
        merged = dedupe_sources([
            make_source(title="First article about something",
                        url="https://a.com/1"),
            make_source(title="Second article about something else",
                        url="https://b.com/2"),
        ])
        assert len(merged) == 2

    def test_order_of_first_appearance_is_kept(self):
        merged = dedupe_sources([
            make_source(title="Alpha article here", url="https://a.com/1"),
            make_source(title="Beta article here", url="https://b.com/2"),
            make_source(title="Alpha article here", url="https://a.com/1"),
        ])
        assert [s.title for s in merged] == ["Alpha article here",
                                             "Beta article here"]

    def test_a_short_title_does_not_merge_unrelated_sources(self):
        merged = dedupe_sources([
            make_source(title="Overview", url="https://a.com/1"),
            make_source(title="Overview", url="https://b.com/2"),
        ])
        assert len(merged) == 2


class TestRelevanceAndRanking:
    def test_short_acronyms_are_not_dropped(self):
        # "UK" is two characters. A three-character minimum silently removes it,
        # which is how a UK question came back ranking US sources first.
        question = "What is the current UK inflation rate?"
        uk = make_source(title="UK inflation rate stays at 3.6%",
                         snippet="UK CPI held at 3.6%.")
        assert relevance(uk, question) > 0.5

    def test_rare_terms_outweigh_common_ones(self):
        question = "What is the current UK inflation rate?"
        pool = [
            make_source(title="Current US inflation rate 2026",
                        snippet="The US inflation rate is 3.7%.",
                        url="https://a.com/1"),
            make_source(title="Current US inflation rate explained",
                        snippet="US inflation rate and CPI.", url="https://b.com/2"),
            make_source(title="UK inflation rate stays at 3.6%",
                        snippet="UK CPI inflation rate held at 3.6%.",
                        url="https://c.com/3"),
        ]
        weights = term_weights(question, pool)
        # "inflation" and "rate" are in every candidate and so decide nothing;
        # "uk" is in one and decides everything.
        assert weights["uk"] > weights["inflation"]
        assert rank_sources(pool, question=question)[0].title.startswith("UK")

    def test_an_offtopic_but_reputable_source_does_not_rank_first(self):
        question = "What is the current UK inflation rate?"
        pool = [
            make_source(title="Deep search for gravitational wave sources",
                        source_type="academic", doi="10.1/x",
                        url="https://nature.com/gw", abstract="Gravitational waves.",
                        authors=["A"], published="2024"),
            make_source(title="UK inflation rate November", url="https://b.com/2",
                        snippet="UK inflation rate was 3.6% in November."),
        ]
        assert "UK inflation" in rank_sources(pool, question=question)[0].title

    def test_ranking_without_a_question_falls_back_to_credibility(self):
        pool = [make_source(url="https://medium.com/@x/y", snippet="blog"),
                make_source(source_type="academic", doi="10.1/x",
                            url="https://nature.com/a", abstract="text")]
        assert rank_sources(pool)[0].source_type == "academic"

    def test_a_strict_threshold_never_empties_the_result(self):
        pool = [make_source(title="Nothing to do with it", url="https://a.com/1")]
        assert rank_sources(pool, question="quantum chromodynamics lattice",
                            min_relevance=0.9) == pool


class TestDateFilter:
    def test_sources_outside_the_window_are_separated(self):
        kept, dropped = filter_by_year(
            [make_source(published="2019"), make_source(published="2024")],
            2020, None)
        assert len(kept) == 1 and kept[0].year == 2024
        assert len(dropped) == 1

    def test_undated_sources_are_kept_not_silently_discarded(self):
        # Dropping them would quietly remove most web pages while telling the user a
        # date filter had been applied cleanly.
        kept, dropped = filter_by_year([make_source(published="")], 2020, None)
        assert len(kept) == 1 and not dropped

    def test_no_window_means_no_filtering(self):
        sources = [make_source(published="1999")]
        kept, dropped = filter_by_year(sources, None, None)
        assert kept == sources and not dropped


# =============================================================================
# page fetching
# =============================================================================

class TestHtmlExtraction:
    PAGE = """<!doctype html><html><head><title>Q3 Report &amp; Outlook</title>
    <style>.x{color:red}</style><script>var a=1;</script></head><body>
    <nav><a href="/">Home</a></nav><header>Accept all cookies</header>
    <main><h1>Revenue grew 12.4%</h1><p>Revenue was 4.2m, up from 3.7m.</p></main>
    <aside>Related stories</aside><footer>All rights reserved</footer></body></html>"""

    def test_the_title_is_extracted_and_unescaped(self):
        _, title = html_to_text(self.PAGE)
        assert title == "Q3 Report & Outlook"

    def test_content_survives(self):
        text, _ = html_to_text(self.PAGE)
        assert "Revenue grew 12.4%" in text
        assert "4.2m" in text

    @pytest.mark.parametrize("furniture", ["Accept all cookies", "Home",
                                           "Related stories", "All rights reserved",
                                           "var a=1", "color:red"])
    def test_page_furniture_is_removed(self, furniture):
        # A cookie banner quoted as evidence is still a verbatim match, so the
        # verifier cannot catch it. It has to be gone before the model sees it.
        text, _ = html_to_text(self.PAGE)
        assert furniture not in text

    def test_broken_markup_yields_what_parsed_rather_than_raising(self):
        text, _ = html_to_text("<p>kept<div><span>also kept")
        assert "kept" in text

    def test_empty_input_is_safe(self):
        assert html_to_text("") == ("", "")

    def test_main_is_not_preferred_when_it_holds_almost_nothing(self):
        page = ("<body><main>Hi</main><p>" + "The real body text. " * 60
                + "</p></body>")
        text, _ = html_to_text(page)
        assert "The real body text" in text

    @pytest.mark.parametrize("content_type,expected", [
        ("text/html; charset=utf-8", "html"),
        ("application/xhtml+xml", "html"),
        ("application/pdf", "pdf"),
        ("text/plain", "text"),
        ("application/json", "text"),
        ("video/mp4", "other"),
        ("", "other"),
    ])
    def test_content_types_are_classified(self, content_type, expected):
        assert _classify(content_type) == expected

    def test_the_declared_charset_is_honoured(self):
        assert _decode("caf\u00e9".encode("cp1252"),
                       "text/html; charset=windows-1252") == "caf\u00e9"

    def test_undecodable_bytes_do_not_raise(self):
        assert _decode(b"\xff\xfe\x00bad", "text/html")


# =============================================================================
# passages
# =============================================================================

class TestPassages:
    def test_boilerplate_lines_are_dropped_but_wording_is_untouched(self):
        cleaned = clean_text("Accept cookies\nThe real sentence stays here.\n"
                             "Subscribe now\nAnd so does this one.")
        assert "Accept cookies" not in cleaned
        assert "Subscribe" not in cleaned
        assert "The real sentence stays here." in cleaned
        assert "And so does this one." in cleaned

    def test_a_passage_carries_its_source_number(self):
        passages = source_to_passages(make_source(content="Some body text here."), 7)
        assert passages and passages[0].pages == [7]
        assert passages[0].page_labels == ["source 7"]

    def test_numbering_follows_the_source_order(self):
        passages = build_passages([make_source(content="First source body."),
                                   make_source(content="Second source body.")])
        assert {p.pages[0] for p in passages} == {1, 2}

    def test_a_source_with_no_text_produces_no_passages(self):
        assert source_to_passages(make_source(snippet=""), 1) == []

    def test_long_text_is_split_into_several_passages(self):
        body = "\n\n".join(f"Paragraph number {i} with enough words to matter here."
                           * 6 for i in range(12))
        passages = source_to_passages(make_source(content=body), 1)
        assert len(passages) > 1

    def test_passage_text_appears_verbatim_in_the_source(self):
        # If it did not, no quote could ever verify.
        body = "The committee reported a 4.2 per cent rise in the quarter."
        passage = source_to_passages(make_source(content=body), 1)[0]
        assert passage.text in clean_text(body)

    def test_chunk_ids_are_unique(self):
        passages = build_passages([make_source(content="x " * 500),
                                   make_source(content="y " * 500)])
        assert len({p.chunk_id for p in passages}) == len(passages)

    def test_the_source_url_travels_with_the_passage(self):
        passage = source_to_passages(
            make_source(content="text", url="https://example.com/p"), 1)[0]
        assert passage.source_file == "https://example.com/p"


# =============================================================================
# citation verification -- the heart of it
# =============================================================================

@pytest.fixture
def evidence():
    sources = [
        make_source(title="ONS bulletin", url="https://ons.gov.uk/cpi",
                    content="The Consumer Prices Index rose by 3.6% in the 12 months "
                            "to November 2026, unchanged from October."),
        make_source(title="Bank commentary", url="https://bank.example/com",
                    content="The committee expects inflation to ease during 2027."),
    ]
    passages = build_passages(sources)
    return sources, passages, sorted({p.pages[0] for p in passages})


class TestCitationVerifier:
    def test_an_honest_answer_passes(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(
            answer="CPI rose by 3.6% in the 12 months to November 2026 [1].",
            citations=[1],
            quotes=[{"source": 1,
                     "text": "rose by 3.6% in the 12 months to November 2026"}])
        report = CitationVerifier().verify(payload, passages, offered)
        assert report.grounded
        assert report.problems == []
        assert report.valid_citations == [1]

    def test_an_invented_figure_is_caught(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(
            answer="CPI rose by 9.9% in the year to November [1].",
            citations=[1],
            quotes=[{"source": 1, "text": "The Consumer Prices Index rose by 3.6%"}])
        report = CitationVerifier().verify(payload, passages, offered)
        assert not report.grounded
        assert "9.9" in report.unsupported_figures

    def test_a_citation_to_a_source_that_was_never_supplied_is_caught(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(answer="This is well established [7].", citations=[7])
        report = CitationVerifier().verify(payload, passages, offered)
        assert not report.grounded
        assert report.invalid_citations == [7]

    def test_an_invented_quote_is_caught(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(
            answer="The ONS said the economy is strong [1].", citations=[1],
            quotes=[{"source": 1,
                     "text": "the economy is fundamentally strong and resilient"}])
        report = CitationVerifier().verify(payload, passages, offered)
        assert not report.grounded
        assert len(report.unverified_quotes) == 1

    def test_a_real_quote_on_the_wrong_source_is_not_called_a_hallucination(
            self, evidence):
        # The words exist. Only the attribution is wrong, which is a citation error,
        # not an invented fact; calling it a hallucination is a false accusation.
        sources, passages, offered = evidence
        payload = CitedAnswer(
            answer="Inflation is expected to ease [1].", citations=[1],
            quotes=[{"source": 1,
                     "text": "expects inflation to ease during 2027"}])
        report = CitationVerifier().verify(payload, passages, offered)
        assert report.misattributed_quotes
        assert not report.unverified_quotes
        assert report.verified_quotes

    def test_a_citation_to_an_unrelated_source_is_flagged(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(
            answer="Sea otters hold hands while sleeping to avoid drifting apart "
                   "during naps in kelp forests [2].",
            citations=[2])
        report = CitationVerifier().verify(payload, passages, offered)
        assert 2 in report.irrelevant_citations

    def test_citation_markers_are_not_counted_as_figures(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(answer="Inflation eased [1][2].", citations=[1, 2],
                              quotes=[])
        report = CitationVerifier().verify(payload, passages, offered)
        assert report.unsupported_figures == []

    def test_a_short_quote_is_ignored_rather_than_failed(self, evidence):
        # Three words match by chance and prove nothing either way.
        sources, passages, offered = evidence
        payload = CitedAnswer(answer="Prices rose.", citations=[1],
                              quotes=[{"source": 1, "text": "rose"}])
        report = CitationVerifier().verify(payload, passages, offered)
        assert not report.unverified_quotes

    def test_off_mode_skips_every_check(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(answer="Anything at all 99.9% [42].", citations=[42],
                              quotes=[{"source": 42, "text": "entirely invented text"}])
        report = CitationVerifier(mode="off").verify(payload, passages, offered)
        assert report.grounded
        assert report.valid_citations == [42]

    def test_warn_mode_still_reports_the_problems(self, evidence):
        # Mode changes the consequence, not the thoroughness: the report must always
        # say what was wrong, even where the agent tolerates it.
        sources, passages, offered = evidence
        payload = CitedAnswer(answer="Figure 9.9% [1].", citations=[1], quotes=[])
        report = CitationVerifier(mode="warn").verify(payload, passages, offered)
        assert report.unsupported_figures == ["9.9"]

    def test_insufficient_evidence_suppresses_the_figure_check(self, evidence):
        sources, passages, offered = evidence
        payload = CitedAnswer(answer="There is no data for 2027.", citations=[],
                              insufficient_evidence=True)
        report = CitationVerifier().verify(payload, passages, offered)
        assert report.unsupported_figures == []

    @pytest.mark.parametrize("stated,quoted", [
        ("1,200", "1200"),
        ("1200", "1,200"),
        ("3.60", "3.6"),
        ("50%", "50"),
    ])
    def test_equivalent_number_spellings_match(self, stated, quoted):
        source = make_source(content=f"The reported figure was {quoted} in total "
                                     f"across the period under review.")
        passages = build_passages([source])
        payload = CitedAnswer(
            answer=f"The figure was {stated} [1].", citations=[1],
            quotes=[{"source": 1,
                     "text": f"The reported figure was {quoted} in total"}])
        report = CitationVerifier().verify(payload, passages, [1])
        assert report.unsupported_figures == []

    def test_typography_differences_do_not_break_a_true_quote(self):
        # Rejecting a correct quote pushes the agent to discard good answers, which
        # is worse than the failure the check exists to prevent.
        source = make_source(content="The chair said \u201cit\u2019s unchanged\u201d "
                                     "in the \u2013 latest \u2013 review period.")
        passages = build_passages([source])
        payload = CitedAnswer(
            answer="It is unchanged [1].", citations=[1],
            quotes=[{"source": 1, "text": 'The chair said "it\'s unchanged" in the '
                                          '- latest - review period.'}])
        report = CitationVerifier().verify(payload, passages, [1])
        assert report.verified_quotes and not report.unverified_quotes


class TestAnswerParsing:
    def test_plain_json_parses(self):
        payload = parse_cited_answer(answer_json("Hello", [1], []))
        assert payload.answer == "Hello" and payload.citations == [1]

    def test_a_fenced_block_parses(self):
        payload = parse_cited_answer("```json\n" + answer_json("Hi", [2], []) + "\n```")
        assert payload.citations == [2]

    def test_json_with_surrounding_chatter_parses(self):
        payload = parse_cited_answer(
            "Sure! Here you go:\n" + answer_json("Body", [1], []) + "\nHope that helps")
        assert payload.answer == "Body"

    @pytest.mark.parametrize("raw,expected", [
        ('{"citations": [1, 2]}', [1, 2]),
        ('{"citations": ["1", "2"]}', [1, 2]),
        ('{"citations": ["[3]", "source 4"]}', [3, 4]),
        ('{"citations": 5}', [5]),
        ('{"citations": null}', []),
    ])
    def test_citations_are_accepted_in_every_shape_models_emit(self, raw, expected):
        assert parse_cited_answer(raw).citations == expected

    def test_quotes_are_accepted_as_bare_strings(self):
        payload = parse_cited_answer('{"answer": "x", "quotes": ["some text"]}')
        assert payload.quotes == [{"source": None, "text": "some text"}]

    def test_quotes_are_accepted_as_objects(self):
        payload = parse_cited_answer(
            '{"answer": "x", "quotes": [{"source_id": 2, "quote": "words"}]}')
        assert payload.quotes == [{"source": 2, "text": "words"}]

    def test_prose_instead_of_json_is_kept_as_the_answer(self):
        payload = parse_cited_answer("The rate is 3.6 per cent.")
        assert payload.answer == "The rate is 3.6 per cent."
        assert payload.citations == []

    def test_truncated_json_salvages_the_answer(self):
        payload = parse_cited_answer('{"answer": "A partial answer", "citations": [1')
        assert payload.answer == "A partial answer"

    def test_truncated_json_with_nothing_recoverable_raises(self):
        # Better to fail than to show the user a raw '{"answer"...' blob as a finding.
        with pytest.raises(ValueError):
            parse_cited_answer('{"citations": [1, 2')

    def test_an_empty_reply_raises(self):
        with pytest.raises(ValueError):
            parse_cited_answer("   ")

    @pytest.mark.parametrize("placeholder", ["insufficient_evidence", "none", "N/A",
                                             "unknown", "null", ""])
    def test_placeholder_answers_become_a_readable_sentence(self, placeholder):
        cleaned = clean_answer_text(placeholder, insufficient=True)
        assert "do not contain enough information" in cleaned

    def test_a_real_answer_is_left_alone(self):
        assert clean_answer_text("The rate is 3.6%.", False) == "The rate is 3.6%."


class TestTextHelpers:
    def test_normalisation_collapses_typography(self):
        assert (normalize_for_match("The \u201cfoo\u201d \u2013 bar")
                == normalize_for_match('The "foo" - bar'))

    def test_citation_markers_are_stripped(self):
        assert "1" not in strip_citation_markers("A claim [1] and another [2, 3].")

    def test_content_words_drop_stopwords(self):
        assert "the" not in content_words("The inflation rate")
        assert "inflation" in content_words("The inflation rate")


class TestEvidenceBlock:
    def test_passages_are_numbered_by_source(self, evidence):
        sources, passages, _ = evidence
        block, offered = build_evidence_block(passages, sources)
        assert "[1]" in block and "[2]" in block
        assert offered == [1, 2]

    def test_snippet_only_sources_are_labelled_as_such(self):
        sources = [make_source(snippet="A search engine summary of the page content.")]
        block, _ = build_evidence_block(build_passages(sources), sources)
        assert "search snippet only" in block

    def test_the_block_respects_its_character_budget(self, evidence):
        sources, passages, _ = evidence
        block, _ = build_evidence_block(passages, sources, max_chars=200)
        assert len(block) < 800

    def test_only_offered_numbers_are_returned(self, evidence):
        sources, passages, _ = evidence
        _, offered = build_evidence_block(passages, sources, max_chars=120)
        assert offered and max(offered) <= len(sources)


# =============================================================================
# depth
# =============================================================================

class TestDepth:
    @pytest.mark.parametrize("value,expected", [
        ("quick", "quick"), ("fast", "quick"), ("low", "quick"), ("brief", "quick"),
        ("standard", "standard"), ("medium", "standard"), (None, "standard"),
        ("deep", "deep"), ("high", "deep"), ("thorough", "deep"),
        ("nonsense", "standard"), ("DEEP", "deep"), ("in-depth", "standard"),
    ])
    def test_aliases_normalise(self, value, expected):
        assert normalize_depth(value) == expected

    def test_quick_makes_no_model_call(self):
        # This is what makes the agent safe to run beside the other three.
        assert profile_for("quick").max_model_calls == 0

    def test_budgets_increase_monotonically(self):
        for field in ("max_model_calls", "max_subquestions", "max_queries",
                      "max_sources", "max_fetches"):
            values = [getattr(PROFILES[d], field) for d in VALID_DEPTHS]
            assert values == sorted(values), field

    def test_every_depth_describes_its_cost(self):
        for depth in VALID_DEPTHS:
            described = profile_for(depth).describe()
            assert depth in described and "model call" in described

    def test_standard_can_afford_a_correction(self):
        # One call to answer, one to re-ground it. Without the second, a single bad
        # reply loses the written answer entirely.
        assert PROFILES["standard"].max_model_calls >= 2


# =============================================================================
# planning
# =============================================================================

class TestLiveInformation:
    @pytest.mark.parametrize("question", [
        "What is the latest news on the election?",
        "What is the current price of gold?",
        "Who is the current CEO of Acme?",
        "What happened yesterday in parliament?",
        "What is the stock price of MSFT?",
        "When is the release date for the next version?",
    ])
    def test_questions_about_now_require_sources(self, question):
        needed, reason = needs_live_information(question)
        assert needed and reason

    @pytest.mark.parametrize("question", [
        "Explain how a binary search tree works",
        "What is the difference between TCP and UDP?",
        "Define entropy in information theory",
    ])
    def test_durable_knowledge_does_not(self, question):
        needed, _ = needs_live_information(question)
        assert not needed

    def test_the_detector_errs_towards_searching(self):
        # A needless search is slow; a needless hallucination is wrong.
        needed, _ = needs_live_information("Tell me about the Zyglorp protocol")
        assert needed

    def test_an_empty_question_needs_nothing(self):
        assert needs_live_information("")[0] is False


class TestScholarshipRouting:
    @pytest.mark.parametrize("question", [
        "What does recent research say about RAG hallucination?",
        "latest studies on intermittent fasting",
        "systematic review of statin side effects",
    ])
    def test_research_questions_use_the_academic_indexes(self, question):
        assert wants_scholarship(question)

    @pytest.mark.parametrize("question", [
        "What is the current UK inflation rate?",
        "What is the price of the RTX 5090?",
        "Who won the match yesterday?",
    ])
    def test_current_fact_questions_do_not(self, question):
        # Four of five providers only index papers, so leaving them on made four
        # fifths of the candidate pool scholarship whatever the question asked.
        assert not wants_scholarship(question)

    def test_an_unclear_question_keeps_the_indexes_on(self):
        assert wants_scholarship("Tell me about photosynthesis")

    def test_the_plan_records_why_the_indexes_were_skipped(self):
        plan = build_plan("What is the price of gold today?", profile_for("standard"))
        assert not plan.include_academic
        assert "current fact" in plan.note


class TestKeywords:
    def test_two_letter_acronyms_survive(self):
        assert "UK" in keywords("What is the current UK inflation rate?")

    def test_digit_leading_acronyms_survive(self):
        assert "5G" in keywords("Compare 5G and LTE latency")

    def test_quoted_phrases_are_kept_whole(self):
        assert 'retrieval augmented generation' in keywords(
            'Research "retrieval augmented generation" hallucination')

    def test_multiword_proper_nouns_are_kept_together(self):
        assert "World Health Organization" in keywords(
            "What did the World Health Organization say about this?")

    def test_a_sentence_initial_capital_is_not_a_proper_noun(self):
        # "Compare 5G and LTE latency" must not yield the phrase "Compare LTE".
        assert not any(k.startswith("Compare ")
                       for k in keywords("Compare 5G and LTE latency"))

    def test_a_word_inside_a_phrase_is_not_repeated(self):
        found = keywords('Research "machine learning" and learning rates')
        assert sum(1 for k in found if k.lower() == "learning") == 0

    def test_stopwords_are_removed(self):
        assert "the" not in [k.lower() for k in keywords("the rate of the thing")]


class TestDirectives:
    @pytest.mark.parametrize("raw,gone", [
        ("What is the current UK inflation rate? Do a quick search.", "quick"),
        ("Please run a thorough review of solar costs", "thorough"),
        ("Do a deep investigation into battery chemistry", "deep"),
    ])
    def test_depth_directives_are_removed_from_the_question(self, raw, gone):
        # Left in, they become search terms: one query actually went out as
        # "current inflation rate quick search".
        assert gone not in strip_directives(raw).lower()

    def test_a_question_with_no_directive_is_untouched(self):
        question = "What is the current UK inflation rate?"
        assert strip_directives(question) == question

    def test_a_directive_alone_does_not_erase_the_question(self):
        assert strip_directives("do a quick search").strip()


class TestPlanBuilding:
    def test_the_question_is_always_the_first_query(self):
        plan = build_plan("What is the current UK inflation rate?",
                          profile_for("standard"))
        assert plan.search_queries[0].startswith("What is the current UK")

    def test_queries_respect_the_depth_budget(self):
        for depth in VALID_DEPTHS:
            profile = profile_for(depth)
            plan = build_plan("A question about several different topics here",
                              profile)
            assert len(plan.search_queries) <= profile.max_queries
            assert len(plan.subquestions) <= profile.max_subquestions

    def test_a_multipart_question_is_split_on_its_own_structure(self):
        plan = build_plan("What is the UK inflation rate? How does it compare with "
                          "the euro area?", profile_for("deep"))
        assert len(plan.subquestions) >= 2

    def test_standard_depth_does_not_pad_with_template_subquestions(self):
        # Each padded sub-question costs a model call and, on a plain factual
        # question, returns filler. Only deep pays for that breadth.
        question = "What is the current UK inflation rate?"
        assert len(build_plan(question, profile_for("standard")).subquestions) == 1
        assert len(build_plan(question, profile_for("deep")).subquestions) > 1

    def test_a_multipart_question_is_still_split_at_standard_depth(self):
        plan = build_plan("What is the UK rate? How does it compare with the euro "
                          "area?", profile_for("standard"))
        assert len(plan.subquestions) == 2

    def test_queries_are_unique(self):
        plan = build_plan("inflation inflation inflation", profile_for("deep"))
        assert len(plan.search_queries) == len({q.lower()
                                                for q in plan.search_queries})


class TestModelPlanMerging:
    def test_model_suggestions_are_added_behind_the_derived_ones(self):
        profile = profile_for("deep")
        plan = build_plan("solar panel efficiency", profile)
        first = plan.search_queries[0]
        merged = merge_model_plan(plan, json.dumps(
            {"search_queries": ["perovskite tandem cell efficiency record"],
             "subquestions": ["What limits silicon cell efficiency?"]}), profile)
        assert merged.search_queries[0] == first
        assert "perovskite tandem cell efficiency record" in merged.search_queries
        assert merged.source == "model+deterministic"

    def test_unparseable_output_leaves_the_derived_plan_intact(self):
        profile = profile_for("deep")
        plan = build_plan("solar panel efficiency", profile)
        before = list(plan.search_queries)
        merged = merge_model_plan(plan, "I'm sorry, I can't do that", profile)
        assert merged.search_queries == before
        assert "could not be read" in merged.note

    def test_the_budget_is_not_exceeded_by_model_suggestions(self):
        profile = profile_for("standard")
        plan = build_plan("a topic", profile)
        merged = merge_model_plan(plan, json.dumps(
            {"search_queries": [f"query {i}" for i in range(40)]}), profile)
        assert len(merged.search_queries) <= profile.max_queries

    def test_absurdly_long_queries_are_rejected(self):
        profile = profile_for("deep")
        plan = build_plan("a topic", profile)
        merged = merge_model_plan(plan, json.dumps(
            {"search_queries": ["x" * 500]}), profile)
        assert all(len(q) <= 180 for q in merged.search_queries)


# =============================================================================
# providers
# =============================================================================

class TestProviderErrors:
    @pytest.mark.asyncio
    async def test_a_provider_error_is_reported_not_raised(self):
        async def failing(query, limit):
            raise ProviderError("Fake", "rate_limited", "too many requests")
        failing.provider_name = "Fake"
        outcome = await provider_call(failing, "q", 5)
        assert not outcome.ok
        assert outcome.errors[0]["code"] == "rate_limited"

    @pytest.mark.asyncio
    async def test_an_unexpected_exception_does_not_crash_the_run(self):
        async def exploding(query, limit):
            raise RuntimeError("boom")
        exploding.provider_name = "Fake"
        outcome = await provider_call(exploding, "q", 5)
        assert outcome.errors[0]["code"] == "provider_error"
        assert outcome.items == []

    @pytest.mark.asyncio
    async def test_a_timeout_is_reported_as_a_timeout(self):
        async def slow(query, limit):
            await asyncio.sleep(5)
            return []
        slow.provider_name = "Slow"
        outcome = await provider_call(slow, "q", 5, timeout=0.05)
        assert outcome.errors[0]["code"] == "timeout"

    @pytest.mark.asyncio
    async def test_a_successful_call_names_the_provider(self):
        async def working(query, limit):
            return [make_source()]
        working.provider_name = "Working"
        outcome = await provider_call(working, "q", 5)
        assert outcome.ok and outcome.providers_used == ["Working"]

    def test_an_unknown_error_code_is_normalised(self):
        assert ProviderError("P", "made_up", "msg").code == "provider_error"


class TestNoCloudProviders:
    """The submission routed through OpenRouter and OpenCode Zen. Nothing here may."""

    def test_no_hosted_llm_provider_is_referenced(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent / "agents" / "research"
        banned = ("openrouter", "opencode", "openai.com", "api.anthropic",
                  "api_key=sk-", "OPENAI_API_KEY")
        offenders = []
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8").lower()
            offenders += [f"{path.name}:{word}" for word in banned
                          if word.lower() in text]
        assert not offenders, offenders

    def test_the_only_model_client_is_the_local_one(self):
        import pathlib
        agent = (pathlib.Path(__file__).resolve().parent.parent / "agents"
                 / "research" / "research_agent.py").read_text(encoding="utf-8")
        assert "ollama_client" in agent


# =============================================================================
# the agent
# =============================================================================

class TestDepthResolution:
    def test_depth_comes_from_the_inputs_first(self, agent):
        built = agent(depth="standard")
        assert built._resolve_depth(make_context(inputs={"depth": "deep"})) == "deep"

    def test_then_from_the_metadata(self, agent):
        built = agent(depth="standard")
        assert built._resolve_depth(
            make_context(metadata={"depth": "quick"})) == "quick"

    def test_then_from_the_task_wording(self, agent):
        built = agent(depth="standard")
        assert built._resolve_depth(
            make_context("Do a thorough review of this")) == "deep"

    def test_otherwise_the_configured_default(self, agent):
        assert agent(depth="quick")._resolve_depth(make_context()) == "quick"


class TestQuestionResolution:
    def test_an_explicit_question_input_wins(self, agent):
        built = agent()
        assert built._question(make_context(
            "ignore me", inputs={"question": "the real one"})) == "the real one"

    def test_an_upstream_contract_carries_the_question(self, agent):
        built = agent()
        context = make_context("", inputs={"upstream": {
            "output_contract": {"kind": "research", "question": "from upstream"}}})
        assert built._question(context) == "from upstream"

    def test_the_task_description_is_the_fallback(self, agent):
        assert agent()._question(make_context("describe this")) == "describe this"

    def test_a_missing_question_fails_the_task_cleanly(self, agent):
        built = agent()
        result = asyncio.run(built.execute(
            ExecutionContext(task_id="T", user_goal="", task_description="",
                             resolved_inputs={}, available_tools=[])))
        assert result.status == "failure"
        assert result.metadata["error_type"] == "no_question"


class TestYearWindow:
    def test_years_are_read_from_the_inputs(self, agent):
        assert agent()._year_window("", {"year_from": 2020, "year_to": "2024"}) \
            == (2020, 2024)

    def test_years_are_read_from_the_wording(self, agent):
        assert agent()._year_window("studies since 2019", {}) == (2019, None)
        assert agent()._year_window("papers before 2015", {}) == (None, 2015)

    def test_no_window_by_default(self, agent):
        assert agent()._year_window("a plain question", {}) == (None, None)


class TestAgentRuns:
    @pytest.mark.asyncio
    async def test_quick_depth_makes_no_model_call(self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title="UK inflation rate", url="https://ons.gov.uk/a",
                        snippet="UK CPI inflation was 3.6% in November 2026.")]
        built = agent(replies=["should never be used"])
        result = await built.execute(make_context(inputs={"depth": "quick"}))
        assert result.status == "success"
        assert built.text_client.calls == 0
        assert result.metadata["model_calls"] == 0

    @pytest.mark.asyncio
    async def test_a_grounded_answer_is_returned_with_its_citations(
            self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title="ONS bulletin", url="https://ons.gov.uk/cpi",
                        snippet="The Consumer Prices Index rose by 3.6% in the 12 "
                                "months to November 2026.")]
        built = agent(replies=[answer_json(
            "UK CPI inflation was 3.6% in the year to November 2026 [1].", [1],
            [{"source": 1, "text": "rose by 3.6% in the 12 months to November 2026"}])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert result.metadata["grounded"]
        assert result.metadata["citations"] == [1]
        assert "3.6%" in result.output
        assert "ons.gov.uk" in result.output

    @pytest.mark.asyncio
    async def test_an_invented_figure_is_regenerated_once(self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title="ONS", url="https://ons.gov.uk/cpi",
                        snippet="The index rose by 3.6% in the 12 months to November.")]
        good = answer_json("Inflation was 3.6% [1].", [1],
                           [{"source": 1, "text": "rose by 3.6% in the 12 months"}])
        built = agent(replies=[answer_json("Inflation was 9.9% [1].", [1], []), good])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert built.text_client.calls == 2        # the answer, then its correction
        assert result.metadata["grounded"]
        assert "9.9" not in result.output

    @pytest.mark.asyncio
    async def test_the_retry_prompt_names_the_actual_failure(
            self, agent, offline_sources):
        offline_sources["web"] = [make_source(snippet="A body of text to cite from.")]
        built = agent(replies=[answer_json("The total was 77.7% [1].", [1], []),
                               answer_json("No figure is supported.", [], [])])
        await built.execute(make_context(inputs={"depth": "standard"}))
        assert "77.7" in built.text_client.prompts[1]

    @pytest.mark.asyncio
    async def test_strict_mode_drops_prose_that_will_not_verify(
            self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title="Report", url="https://a.example/r",
                        snippet="The committee met on Tuesday to review the position.")]
        invented = answer_json("Profits rose 45% and staff doubled [1].", [1],
                               [{"source": 1, "text": "The committee met on Tuesday"}])
        built = agent(replies=[invented, invented])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert not result.metadata["grounded"]
        assert "45%" not in result.output
        assert "committee met on Tuesday" in result.output   # the quote survives

    @pytest.mark.asyncio
    async def test_warn_mode_keeps_the_prose_and_records_the_problem(
            self, agent, offline_sources):
        offline_sources["web"] = [make_source(snippet="The committee met on Tuesday.")]
        built = agent(replies=[answer_json("Profits rose 45% [1].", [1], [])],
                      grounding="warn")
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert "45%" in result.output
        assert result.metadata["verification"]["figures_unsupported"] == ["45"]

    @pytest.mark.asyncio
    async def test_an_unreachable_model_falls_back_to_quotations(
            self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title="A page", url="https://a.example/p",
                        snippet="A sentence of genuine source text to fall back on.")]
        built = agent(replies=[VisionBackendError("Ollama is not running")])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert result.status == "success"
        assert "genuine source text" in result.output
        assert result.metadata["model_calls"] == 0

    @pytest.mark.asyncio
    async def test_an_unreachable_model_is_not_asked_again(
            self, agent, offline_sources):
        # Without this, a stopped daemon costs a connection attempt and a timeout for
        # every sub-question, and the contract reports calls that produced nothing.
        offline_sources["web"] = [make_source(snippet="Text about several topics.")]
        built = agent(replies=[VisionBackendError("down"), VisionBackendError("down"),
                               VisionBackendError("down")])
        await built.execute(make_context(
            "What is the UK rate? How does it compare with the euro area?",
            inputs={"depth": "deep"}))
        assert built.text_client.calls == 1

    @pytest.mark.asyncio
    async def test_no_sources_found_is_reported_honestly(self, agent, offline_sources):
        offline_sources["web"] = []
        offline_sources["web_errors"] = [
            {"provider": "FakeWeb", "code": "rate_limited", "message": "slow down"}]
        built = agent()
        result = await built.execute(make_context(inputs={"depth": "quick"}))
        assert result.status == "success"
        assert "No sources were found" in " ".join(result.metadata["limitations"])
        assert any("slow down" in line for line in result.metadata["limitations"])

    @pytest.mark.asyncio
    async def test_an_unsourced_question_is_labelled_as_such(
            self, agent, offline_sources):
        built = agent(replies=[answer_json(
            "A binary search tree keeps keys ordered.", [], [])])
        result = await built.execute(make_context(
            "Explain how a binary search tree works",
            inputs={"depth": "standard"}))
        assert result.metadata["needs_live_information"] is False
        assert "model's own knowledge" in result.output
        assert result.metadata["confidence"] == "low"

    @pytest.mark.asyncio
    async def test_require_sources_overrides_the_detector(self, agent, offline_sources):
        offline_sources["web"] = [make_source(snippet="Some retrieved text here.")]
        built = agent(replies=[answer_json("Answer from sources [1].", [1], [])])
        result = await built.execute(make_context(
            "Explain how a binary search tree works",
            inputs={"depth": "standard", "require_sources": True}))
        assert result.metadata["needs_live_information"] is True
        assert result.metadata["sources"]

    @pytest.mark.asyncio
    async def test_disabling_the_network_prevents_every_search(
            self, agent, offline_sources):
        offline_sources["web"] = [make_source(snippet="should never be reached")]
        built = agent(replies=[answer_json("From my own knowledge.", [], [])],
                      allow_network=False)
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert offline_sources["queries"] == []
        assert "Network access is disabled" in " ".join(
            result.metadata["limitations"])

    @pytest.mark.asyncio
    async def test_a_report_and_a_result_file_are_written(
            self, agent, offline_sources, tmp_path):
        offline_sources["web"] = [make_source(snippet="Text to report on.")]
        built = agent(replies=[answer_json("An answer [1].", [1], [])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert len(result.artifacts) == 2
        report = (tmp_path / "research").rglob("report.md")
        assert any(p.read_text(encoding="utf-8").startswith("# Research:")
                   for p in report)
        data = json.loads(next((tmp_path / "research").rglob("result.json"))
                          .read_text(encoding="utf-8"))
        assert data["question"] and data["sources"]

    @pytest.mark.asyncio
    async def test_the_contract_carries_everything_downstream_needs(
            self, agent, offline_sources):
        offline_sources["web"] = [make_source(snippet="Body text for the answer.")]
        built = agent(replies=[answer_json("An answer [1].", [1], [])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        contract = result.metadata["output_contract"]
        for key in ("version", "kind", "producer", "question", "answer", "sources",
                    "citations", "verification", "grounded", "confidence",
                    "report_markdown", "limitations", "metrics"):
            assert key in contract, key
        assert contract["kind"] == "research"
        assert contract["producer"] == "research_agent"

    @pytest.mark.asyncio
    async def test_every_cited_number_resolves_to_a_real_source(
            self, agent, offline_sources):
        offline_sources["web"] = [make_source(title="One", url="https://a.example/1",
                                              snippet="First body of source text."),
                                  make_source(title="Two", url="https://b.example/2",
                                              snippet="Second body of source text.")]
        built = agent(replies=[answer_json("Both agree [1][2].", [1, 2], [])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        numbers = {s["number"] for s in result.metadata["sources"]}
        assert set(result.metadata["citations"]) <= numbers

    @pytest.mark.asyncio
    async def test_the_model_never_sees_more_than_the_depth_allows(
            self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title=f"Source {i}", url=f"https://s{i}.example/p",
                        snippet=f"Body text number {i} about the subject at hand.")
            for i in range(30)]
        built = agent(replies=[answer_json("An answer [1].", [1], [])] * 6)
        result = await built.execute(make_context(inputs={"depth": "quick"}))
        assert len(result.metadata["sources"]) <= profile_for("quick").max_sources


class TestLimitationsAreDisclosed:
    @pytest.mark.asyncio
    async def test_a_single_domain_is_called_out(self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title=f"Page {i}", url=f"https://same.example/{i}",
                        snippet=f"Body {i} about the subject under discussion.")
            for i in range(4)]
        built = agent(replies=[answer_json("An answer [1].", [1], [])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert any("independently corroborated" in line
                   for line in result.metadata["limitations"])

    @pytest.mark.asyncio
    async def test_snippet_only_evidence_is_called_out(self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(title=f"Page {i}", url=f"https://d{i}.example/p",
                        snippet=f"Snippet {i} about the subject under discussion.")
            for i in range(4)]
        built = agent(replies=[answer_json("An answer [1].", [1], [])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert any("search snippet" in line
                   for line in result.metadata["limitations"])

    @pytest.mark.asyncio
    async def test_too_few_sources_is_called_out(self, agent, offline_sources):
        offline_sources["web"] = [make_source(snippet="The only source there is.")]
        built = agent(replies=[answer_json("An answer [1].", [1], [])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert any("preliminary" in line for line in result.metadata["limitations"])


class TestConfidence:
    @pytest.mark.asyncio
    async def test_an_unverified_answer_is_never_high_confidence(
            self, agent, offline_sources):
        offline_sources["web"] = [make_source(snippet="Some text here to work with.")]
        built = agent(replies=[answer_json("Figure 99.9% [1].", [1], [])] * 2)
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert result.metadata["confidence"] == "low"

    @pytest.mark.asyncio
    async def test_a_single_source_is_never_high_confidence(
            self, agent, offline_sources):
        offline_sources["web"] = [
            make_source(url="https://only.example/p",
                        snippet="The single source of truth for this question.")]
        built = agent(replies=[answer_json(
            "It says so [1].", [1],
            [{"source": 1, "text": "The single source of truth for this question"}])])
        result = await built.execute(make_context(inputs={"depth": "standard"}))
        assert result.metadata["confidence"] in ("low", "medium")


# =============================================================================
# reporting
# =============================================================================

class TestReport:
    def _report(self, **overrides):
        kwargs = dict(
            research_id="abc123", question="A question?",
            plan={"search_queries": ["a query"]},
            sources=[make_source(title="A source", url="https://a.example/1",
                                 content="Body text.")],
            answers=[{"question": "A question?", "answer": "An answer [1].",
                      "citations": [1], "grounded": True,
                      "verified_quotes": [{"source": 1, "text": "Body text."}],
                      "problems": []}],
            summary="A summary.",
            verification={"quotes_checked": 1, "quotes_verified": 1,
                          "citations_valid": 1, "citations_invalid": [],
                          "figures_unsupported": []},
            limitations=["A limitation."], warnings=[], depth="standard",
            models={"text_model": "fake"},
            metrics={"pages_fetched": 1, "fetch_attempts": 1, "model_calls": 1,
                     "providers_used": ["FakeWeb"]})
        kwargs.update(overrides)
        return build_report(**kwargs)

    def test_the_report_has_the_sections_a_reader_needs(self):
        report = self._report()
        for heading in ("# Research:", "## Summary", "## Findings", "## Sources",
                        "### References", "## Verification", "## Limitations",
                        "## Method"):
            assert heading in report, heading

    def test_every_source_gets_a_numbered_reference(self):
        assert "[1] A source" in self._report()

    def test_verification_counts_are_stated(self):
        assert "1 of 1 verified" in self._report()

    def test_unsupported_figures_are_named_not_hidden(self):
        report = self._report(verification={
            "quotes_checked": 1, "quotes_verified": 0, "citations_valid": 0,
            "citations_invalid": [], "figures_unsupported": ["99.9"]})
        assert "99.9" in report

    def test_an_ungrounded_answer_carries_a_warning(self):
        report = self._report(answers=[{
            "question": "Q?", "answer": "A.", "citations": [], "grounded": False,
            "verified_quotes": [], "problems": ["a figure had no quote"]}])
        assert "Verification note" in report
        assert "a figure had no quote" in report

    def test_the_method_section_disclaims_the_credibility_score(self):
        assert "not a measure of whether a claim is true" in self._report()

    def test_a_pipe_in_a_title_does_not_break_the_table(self):
        report = self._report(sources=[make_source(title="A | B", content="x")])
        assert "A \\| B" in report


class TestDigest:
    def test_the_digest_quotes_rather_than_writes(self):
        digest = build_digest("Q?", [make_source(
            title="T", url="https://a.example/1",
            snippet="The source's own words on the matter.")], [])
        assert "No model wrote the text below" in digest
        assert "The source's own words" in digest

    def test_an_empty_digest_says_so(self):
        assert "nothing was retrieved" in build_digest("Q?", [], [])

    def test_long_extracts_are_truncated(self):
        digest = build_digest("Q?", [make_source(snippet="word " * 400)], [])
        assert "..." in digest


# =============================================================================
# registration
# =============================================================================

class TestRegistration:
    def test_the_agent_registers_and_is_selectable(self):
        from multi_agent_brain.agents.registry import AgentRegistry
        registry = AgentRegistry()
        registry.register(ResearchAgent())
        assert registry.get_by_id("research_agent") is not None

    def test_the_legacy_import_path_still_works(self):
        from multi_agent_brain.agents.research_agent import ResearchAgent as Legacy
        assert Legacy is ResearchAgent

    def test_capabilities_do_not_collide_with_the_other_agents(self):
        from multi_agent_brain.agents.analysis import DataAnalysisAgent
        from multi_agent_brain.agents.coding import CodingAgent
        from multi_agent_brain.agents.reasoning import ReasoningAgent
        from multi_agent_brain.agents.vision import VisionAgent
        mine = set(ResearchAgent().capabilities)
        for other in (ReasoningAgent(), VisionAgent(), DataAnalysisAgent(),
                      CodingAgent()):
            shared = mine & set(other.capabilities)
            assert not shared, f"{other.agent_id} shares {shared}"

    def test_the_agent_declares_web_search_as_a_tool(self):
        assert "web_search" in ResearchAgent().supported_tools

    @pytest.mark.parametrize("question", [
        "Research what the current UK CPI inflation rate is, and cite the sources.",
        "Look up the price of the RTX 5090",
        "Find out who won yesterday's match",
    ])
    def test_a_leading_imperative_is_not_a_request_for_scholarship(self, question):
        # "Research what the current rate is" asks the agent to go and look, not for
        # published research. Reading the verb as a marker switched the academic
        # indexes on for a question about today's figures and filled the results
        # with economics papers from the 1980s.
        assert not wants_scholarship(question)

    def test_scholarship_in_a_noun_position_still_counts(self):
        assert wants_scholarship("What does recent research say about this?")
        assert wants_scholarship("Research papers on transformer scaling")


class TestTheClockIsUsed:
    """A model with no clock answers "the latest" from its training data.

    The live failure was the query "today's top 10 news": the agent searched,
    found undated pages, and had no way to tell whether any of it was current --
    not because the date is unknowable, but because nothing ever asked for it.
    """

    @pytest.mark.asyncio
    async def test_a_time_sensitive_question_reads_the_clock(self, agent,
                                                             offline_sources):
        from multi_agent_brain.tools.current_datetime import CurrentDateTimeTool
        import datetime

        offline_sources["web"] = [
            make_source(title="UK inflation", url="https://ons.gov.uk/a",
                        snippet="UK CPI inflation was 3.6% in November 2026.")]
        built = agent(replies=['{"answer": "Inflation was 3.6% [1].", '
                               '"citations": [1], "quotes": [], '
                               '"insufficient_evidence": false}'])
        result = await built.execute(make_context(
            description="What is the current UK inflation rate?",
            tools=[CurrentDateTimeTool()]))

        as_of = result.metadata["output_contract"]["as_of"]
        assert as_of == datetime.date.today().isoformat()

    @pytest.mark.asyncio
    async def test_the_date_reaches_the_prompt(self, agent, offline_sources):
        from multi_agent_brain.tools.current_datetime import CurrentDateTimeTool
        import datetime

        offline_sources["web"] = [
            make_source(title="UK inflation", url="https://ons.gov.uk/a",
                        snippet="UK CPI inflation was 3.6% in November 2026.")]
        built = agent(replies=['{"answer": "Inflation was 3.6% [1].", '
                               '"citations": [1], "quotes": [], '
                               '"insufficient_evidence": false}'])
        await built.execute(make_context(
            description="What is the latest UK inflation rate?",
            tools=[CurrentDateTimeTool()]))

        today = datetime.date.today().isoformat()
        assert any(today in prompt for prompt in built.text_client.prompts), \
            "the model was never told what day it is"

    @pytest.mark.asyncio
    async def test_a_timeless_question_does_not_ask_the_clock(self, agent,
                                                              offline_sources):
        """An unchanged prompt stays unchanged when the date is irrelevant."""
        from multi_agent_brain.tools.current_datetime import CurrentDateTimeTool

        offline_sources["web"] = [
            make_source(title="Boiling point", url="https://example.org/a",
                        snippet="Water boils at 100 degrees Celsius at sea level.")]
        built = agent(replies=['{"answer": "100 C [1].", "citations": [1], '
                               '"quotes": [], "insufficient_evidence": false}'])
        result = await built.execute(make_context(
            description="At what temperature does water boil at sea level?",
            tools=[CurrentDateTimeTool()]))

        assert result.metadata["output_contract"]["as_of"] == ""
        assert all("Today is" not in prompt
                   for prompt in built.text_client.prompts)

    @pytest.mark.asyncio
    async def test_without_the_clock_the_gap_is_declared(self, agent,
                                                         offline_sources):
        """Not knowing the date is a limitation of the answer, not a detail."""
        offline_sources["web"] = [
            make_source(title="UK inflation", url="https://ons.gov.uk/a",
                        snippet="UK CPI inflation was 3.6% in November 2026.")]
        built = agent(replies=['{"answer": "Inflation was 3.6% [1].", '
                               '"citations": [1], "quotes": [], '
                               '"insufficient_evidence": false}'])
        result = await built.execute(make_context(
            description="What is the current UK inflation rate?"))

        contract = result.metadata["output_contract"]
        assert contract["as_of"] == ""
        assert any("clock" in warning for warning in contract["warnings"])


# ================================ a reply in the wrong container is still a reply
#
# A model asked for {"answer": "..."} sometimes answers in a shape of its own.
# Coercing that to str() put a line reading
# `{'LRU Cache': 'An LRU cache is a data structure...'}` into a PDF written for
# a person, and the other shapes dropped a perfectly good answer on the floor.


class TestAnAnswerInTheWrongShape:
    def test_a_dict_under_the_answer_key_becomes_prose(self):
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer(
            '{"answer": {"LRU Cache": "It evicts the oldest entry.",'
            ' "Usage": "Browsers and databases."}, "citations": [1]}')
        assert parsed.answer == ("LRU Cache: It evicts the oldest entry.\n\n"
                                 "Usage: Browsers and databases.")
        assert parsed.citations == [1]

    def test_the_raw_dict_never_reaches_the_text(self):
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer('{"answer": {"A": "one"}, "citations": []}')
        assert "{" not in parsed.answer and "'" not in parsed.answer

    def test_a_dict_with_no_answer_key_is_the_answer(self):
        """It used to parse to an empty string -- a good reply, discarded."""
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer(
            '{"LRU Cache": "It evicts the oldest entry.", "Usage": "Browsers."}')
        assert "It evicts the oldest entry." in parsed.answer
        assert "Browsers." in parsed.answer

    def test_python_syntax_is_read_rather_than_refused(self):
        """Single quotes made the parser raise, and the task lost its answer."""
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer(
            "{'answer': 'An LRU cache evicts the oldest entry [1].',"
            " 'citations': [1]}")
        assert parsed.answer == "An LRU cache evicts the oldest entry [1]."
        assert parsed.citations == [1]

    def test_a_list_of_points_becomes_paragraphs(self):
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer(
            '{"answer": ["First point.", "Second point."], "citations": [2]}')
        assert parsed.answer == "First point.\n\nSecond point."

    def test_a_label_that_only_names_the_answer_is_dropped(self):
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer('{"answer": {"summary": "It is a cache."}}')
        assert parsed.answer == "It is a cache."

    def test_an_ordinary_answer_is_untouched(self):
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer(
            '{"answer": "An LRU cache evicts the least recently used item [1].",'
            ' "citations": [1]}')
        assert parsed.answer == \
            "An LRU cache evicts the least recently used item [1]."

    def test_a_model_saying_it_has_nothing_is_believed(self):
        """An empty answer beside citations is a refusal, not a wrong shape."""
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer(
            '{"answer": "", "citations": [1], "insufficient_evidence": true}')
        assert parsed.answer == ""
        assert parsed.insufficient_evidence is True

    def test_plain_prose_still_passes_through(self):
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        parsed = parse_cited_answer("An LRU cache evicts the oldest entry.")
        assert parsed.answer == "An LRU cache evicts the oldest entry."

    def test_nothing_in_the_reply_is_executed(self):
        """``literal_eval`` reads Python literals and evaluates nothing.

        A call smuggled into the reply is not a literal, so it is refused
        rather than run -- which is the whole reason ``eval`` is not used here.
        """
        import pytest as _pytest
        from multi_agent_brain.agents.research.citations import parse_cited_answer
        with _pytest.raises(ValueError):
            parse_cited_answer("{'answer': __import__('os').getcwd()}")
