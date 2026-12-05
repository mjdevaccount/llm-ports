---
status: accepted
date: 2026-12-05
---

# A source declares how its words may be used: cite, cite optionally, or restate

## Context and problem statement

A consumer feeds authored content (posts, articles, notes a person wrote) through generation.
How that content may be used differs by source, and the difference is the author's, not the
call's:

- some sources must be used faithfully: every claim grounded and the citations printed;
- some are grounded and cited internally, and whether a surface prints the citations is a
  display choice;
- some may only be learned from: the output says the same thing in the writer's own words, with
  no citation printed, and must not copy the source.

Without a declared policy each call site picks its own behaviour. Two surfaces reading the same
source then disagree, a surface that should cite silently drops its citations, and a restatement
that copies the source verbatim ships because nothing measured it. A paraphrase instruction alone
does not hold: a model asked to restate will lift whole sentences when they say the thing well.

The library already declares, per role, how a figure is kept out of the text (grounding modes,
ADR-0048), cites spans under a grammar (ADR-0040) and keeps an extracted quote only when it is
verbatim (ADR-0049). It had no axis for the source, and no check for the opposite of a quote:
text that must not be verbatim.

## Decision drivers

- One policy per source, declared with the source, never chosen per call.
- The policy constrains the grounding mode it is read under; the two tables are checked together,
  in the same never-raising, problems-as-lines style as ADR-0048.
- The restatement check is deterministic, exact and tested against a declared threshold: the
  same text and sources always give the same verdict, so a golden file can pin it.
- A failing restatement is re-asked, then rejected. It never ships silently.
- No new runtime dependency unless a library does the job better than the standard library.

## Prior art checked (integrate before writing)

Searched in the last 90 days (package registry pages, release notes, recent write-ups on
paraphrase detection and RAG citation rendering). Overlap and plagiarism scoring:

| Candidate | Checked | Verdict |
|---|---|---|
| `difflib.SequenceMatcher` (standard library) | `find_longest_match` gives the longest contiguous common block of two sequences | **Used.** Run over word lists with `autojunk=False`: the default heuristic treats a word in over 1% of a 200+ item sequence as junk and would miss a copied run of common words. No dependency. |
| `rapidfuzz` 3.14.7 (2026-12-01, MIT) | Fuzzy ratios, Levenshtein, `LCSseq` | Not used. `LCSseq` is the longest common *subsequence* (gaps allowed), not a contiguous run, and the fuzzy ratios are similarity scores, not a copy measure. A compiled dependency in the core for what the standard library does exactly. |
| This library's `adapters.rapidfuzz.echo_score` (extra `[fuzzy]`) | `partial_ratio` of one line against a rubric | Not reused. It answers "is this short line a near-copy of one text": a copied sentence inside a longer restatement is diluted by the rest of the text and scores low. It is an adapter behind an extra, and the core `grounding` layer may not import an adapter. |
| `copydetect` 0.5.0 (2024-03, MIT) | Winnowing fingerprints (MOSS) | Not used. Built for source code (tokenises with a code lexer), last released outside the window, and winnowing samples fingerprints, so a short copied run can fall between them. |
| `datasketch` 2.0.0 (2026-07, MIT) | MinHash / LSH Jaccard estimates | Not used. A probabilistic estimate built for corpus-scale near-duplicate search; a gate on one short text must be exact. |
| `text-dedup` 0.4.1 (2025-12, Apache-2.0) | MinHash, SimHash, suffix-array corpus dedup | Not used. A corpus pipeline with eighteen dependencies; the per-text question is two set lookups and one longest match. |
| `rouge-score` 0.1.2 (2022-07, Apache-2.0) | ROUGE-N, ROUGE-L | Not used. Unmaintained, ROUGE-L is a subsequence measure, and ROUGE scores recall of a reference summary, which rewards copying rather than catching it. |

Citation and attribution rendering:

| Candidate | Checked | Verdict |
|---|---|---|
| LlamaIndex `CitationQueryEngine` | Inline citations over retrieved nodes | Not used. A component of a full framework; the citation contract here is already enforced by `rag.cite.citation_schema` (ADR-0040). |
| Haystack `AnswerBuilder` references | Parses reference markers out of generated text by regex | Not used. Framework component, and it recovers citations from text after the fact; here the ids are typed under a grammar. |
| pydantic-ai citation parts | Provider-native citations on a text part | Not used in the core (vendor code lives only in adapters). An adapter may map them into `Claim.evidence_ids` later; the render does not depend on where the ids came from. |
| Provider citation APIs | Server-side span citations | Not used: vendor features, and a self-hosted model has none. |
| instructor | Structured output with retries | Not used: `call.generate` already does structured output and the re-ask. |

The citation render is a join over claims the library already types; no candidate removes code.
The thresholds follow the common practice of word n-gram and longest-run checks used for
training-data decontamination (a long shared word sequence flags a copy), scaled down to short
restatements and declared per source rather than fixed.

## Considered options

1. A per-call flag (`cite=True`) on the generation.
2. A new sibling package for source policy, beside `grounding`.
3. A third declared table beside shadow gates and grounding modes: `{source: Usage}` with
   `{role: sources}`, checked against the grounding table, plus an exact overlap measure in
   `grounding.quotes` and a citation render in `rag.cite`.

## Decision outcome

Option 3.

- `call.roles.Usage(kind, limit)`: `cite`, `cite_optional`, or `restate` with an
  `grounding.quotes.OverlapLimit(n, max_share, max_run)`.
- `usage_problems(table, reads, grounding)` lists, as lines: an unknown usage, a `restate`
  without a usable limit, a limit on another usage, a source nobody reads, a role reading an
  undeclared source, a reader of a cited source whose grounding mode does not cite
  (`CITING_MODES`: `slots`, `spans`), and a role reading both a cited and a restated source.
- `usage_of` resolves a role's usage as the strictest source it reads (`restate` over `cite` over
  `cite_optional`), with the tightest limit field by field. `prints_citations(usage, flag)` forces
  citations on for `cite`, off for `restate`, and honours the flag for `cite_optional`.
- `grounding.quotes.overlap` compares case-folded words with punctuation and every token holding
  a digit removed: a figure is a fact a restatement may repeat, not wording. It returns the share
  of the text's word n-grams found in any source and the longest common word run with one
  source. `restate_problems` turns a breach into at most two `Problem`s that name counts and never
  quote the source back; `restate_check` packages it for `call.verified`, so a copy earns a re-ask
  and one that persists ends `rejected`.
- `rag.cite.render(answer, citations=...)` prints kept claims with `[n]` markers and a source list.
- `call.roles.usage_check(usage, sources, text_of=...)` is the one way from a usage to its wording
  check: `restate_check` under the declared limit for `restate`, None for the cited usages. A
  `restate` with a missing or unusable limit, or an unknown usage word (which reads as
  `restate`), gets a check that refuses every answer (`NO_LIMIT_REASON`): a bad declaration
  fails closed, never open.

Option 1 lets two surfaces treat one source differently, which is the failure this closes.
Option 2 would duplicate the declaration checks and split one plane in two.

### Consequences

- Good: a source's usage is one line in the consumer's table, and a test of `usage_problems`
  fails the moment a reader of a cited source runs under a mode that does not cite.
- Good: the restatement check is exact and pinned by a golden file of self-written texts
  (`tests/fixtures/restate/golden.json`), including both sides of the run bound and of the share bound.
- Bad: the overlap measure is lexical. A close paraphrase with synonyms passes it; it catches
  copying, not closeness of idea, which is the point of a restatement.
- Bad: a short shared stock phrase counts toward the run. The limit is per source so a consumer
  can set it to the length of phrase its domain repeats naturally.
- Neutral: the consumer counts its rejections; the library returns the verdict and the problems.
