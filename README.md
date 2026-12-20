# relwork

Build a **related-work map from 1–3 seed papers** by following the citation graph.
A local LLM reads the candidates against your own research context and keeps only what matters.

- **Citation graph only.** Candidates come from references and citing papers, never keyword or embedding search.
- **Your context steers it.** A free-form `context.md` (goal, idea, papers already found, low-interest areas) drives every judgment.
- **Recent papers first.** You can stop mid-crawl and still have the newest results.
- **Local judgment.** All triage and grading runs on your own OpenAI-compatible endpoint. Sampling defaults follow the Qwen3 model card and judging asks for `reasoning_effort: xhigh` thinking (`relwork/llm.py`, `relwork/graph.py`); adjust these for another model.

Output: `report.md`, `nodes.csv` / `edges.csv`, an interactive `graph.html`, `timeline.html` (the same papers on a publication-time axis), and optional PNGs.
On request, `perf` also builds a per-dataset performance leaderboard from the papers' full text.

> Generated summaries and reports are currently written in **Korean**, because the prompts ask for it.

## Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/moku/relwork.git && cd relwork
uv sync
cp .env.example .env   # set RELWORK_LLM_BASE_URL and one citation-source key
```

**You need a citation-source key in practice.** Semantic Scholar is the default for its better coverage and citing sentences, but it rate-limits hard without a key. If it stays down for about 4 minutes before the first node exists and `RELWORK_OPENALEX_API_KEY` is set, the crawl starts on OpenAlex instead. A graph keeps its source once it has nodes, because paper ids differ between sources.

### Getting the keys

Both are free. Put them in `.env` (git-ignored; `chmod 600 .env`), one `NAME=value` per line.

| Source | Where | Variable | Good to know |
|---|---|---|---|
| Semantic Scholar | [Request form](https://www.semanticscholar.org/product/api#api-key-form); the key comes by email | `RELWORK_S2_API_KEY` | 1 request per second with a new key. A request can be declined; then use OpenAlex. |
| OpenAlex | [Sign up](https://openalex.org/signup), verify your email, copy the key from [Settings](https://openalex.org/settings/api-key) | `RELWORK_OPENALEX_API_KEY` | $1 of free use a day. When it runs out the crawl stops with `openalex daily budget exhausted`; run the same command after the daily refill and it resumes from its cache. |

With only an OpenAlex key, add `--source openalex` to the first `crawl` to skip the wait for Semantic Scholar. With both keys, `crawl` uses Semantic Scholar, and `enrich` and `perf` also use OpenAlex for authors, DOIs and PDF links.

## Usage

```bash
R=.venv/bin/relwork
$R new my-run --seed 2305.10601        # arXiv id, URL, title, or a local .docx/.pdf draft; up to 3 seeds
$EDITOR runs/my-run/context.md         # your research context (recommended)
$R seed my-run                         # read seeds -> seeds.yaml
$R facets my-run                       # propose facets -> facets.yaml; review and edit priorities
$R crawl my-run --depth 2              # explore the citation graph -> report.md
                                       # --source s2|openalex fixes the source, with no automatic switch
$R enrich my-run                       # authors, venue, year, DOI, open-access PDF, affiliations, reference lists
$R export my-run                       # nodes.csv, edges.csv, graph.mmd, graph.html, timeline.html (report refreshed)
$R perf my-run --grades 3              # optional: performance leaderboard -> perf.md, perf/rows.csv
```

Run `crawl` again with the same run to resume from its cache. List already-known papers in `context.md` with their arXiv ids so the report can compute recall.

A local draft as a seed is read only on your machine: its text goes to your own LLM endpoint, and only its references (DOI, arXiv id or title) are looked up in the citation sources; the draft itself is never sent there.

## Timeline (`timeline.html`)

One self-contained file with four linked views. Direct competitors (grade 3) have their own marker color.

- **By topic**: time runs left to right, one lane per facet. Show every paper from a year you pick, and filter older ones by how often the map cites them. Seeds and direct competitors always stay. Click a paper to see only its citations.
- **By venue**: one lane per conference or journal, years left to right. Inside a year, conferences follow the dates they were held (2021–2027 dates from [ccf-deadlines](https://github.com/ccfddl/ccf-deadlines), usual dates otherwise) and journal and arXiv papers the order they appeared. Can be limited to one topic. Papers with only an arXiv record have their own lane.
- **One paper**: what it cites on the left and what cites it on the right, with the citing sentence when Semantic Scholar has one. References that did not make the map are listed below.
- **Overview**: papers per quarter in each topic plus the most-cited names. Maps with more than 220 papers open here.

The crawl expands only some of the accepted papers, so `enrich` ends by fetching the reference lists it never asked for. This adds citations between papers already in the map, never new candidates. For a run made before this existed, use `relwork refs <run>` and then `relwork timeline <run>`.

`enrich` then merges papers that the citation source lists twice, such as the arXiv and published versions: same title, at most two years apart, and a shared first author when both are known.

## Performance leaderboard (`perf`)

`relwork perf <run> [--grades 3|2,3] [--limit N] [--force]` downloads the full text of the seeds and of papers with the given grades (arXiv first, then the open-access PDF found by `enrich`, then every other PDF link OpenAlex records for the DOI, such as repositories and author pages; that last step needs `RELWORK_OPENALEX_API_KEY`), and asks the LLM to reproduce every results table as a grid (column headers once, one value list per row). Code then expands each grid into one row per number.

- `perf/rows.csv`: one number per line with method, dataset, metric, split, condition, whether it is the paper's own measurement or a cited one, and whether the value was found in the source text.
- `perf.md`: per (dataset, metric, split) tables, only where at least two papers report it, best value per paper. Fractions and percentages are put on one scale, common name variants are merged (e.g. "CUHK Avenue" / "Avenue", "Frame-level AUC" / "AUC").
- Each paper is cached under `perf/papers/`, so a rerun only extracts new papers. `PERF_CONCURRENCY` (default 8) sets parallel LLM calls.
- **Values are machine-extracted: check the source before citing them.** The leaderboard does not separate supervision settings (unsupervised, weakly supervised, oracle), and surveys contribute cited numbers.
- Papers with no PDF at any of these links are listed as having no full text.

On a 12-paper sample checked against the PDFs by a separate grading model, this extracted 94% of the key results with 93% row precision, at about 35 s per paper on one GPU with 8 parallel calls.

## How it decides

- Each candidate is triaged, then graded 0–3 against your facets and context.
- Only papers graded 2 or higher are expanded, and low-priority facets are not expanded. Grade 3 papers get one extra hop.
- Expanding a paper takes all its references and up to 1,000 citing papers.
- **Known limit:** it can miss papers connected only through giant hubs (GPT-4 and the like), or sitting behind an intermediate paper that was filtered out.

## Claude Code skill

```bash
ln -s "$PWD/skill" ~/.claude/skills/relwork
```

The skill assumes the repo lives at `~/relwork`.

## Data sources

Semantic Scholar (default), OpenAlex, Crossref and arXiv, plus open-access PDFs from publishers for `perf`. Please follow their terms and rate limits.

## Language

Output and prompts default to **Korean**. To use another language, change these (or ask your coding agent to):

- `relwork/seed.py`: the prompt lines that set the output language for seed analysis
- `relwork/export.py`, `relwork/graph.py`, `relwork/perf.py`, `relwork/timeline_template.html`: report and leaderboard labels and section titles
- `relwork/cli.py`: the research context template
- `skill/SKILL.md`: skill description, trigger phrases and instructions

## License

MIT
