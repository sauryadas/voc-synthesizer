# VoC Synthesizer

Turn raw customer feedback into a ranked, evidence-backed product report — in one command.

```bash
voc synthesize feedback.csv -o report.md
```

Feed it support tickets, NPS comments, or sales-call snippets. Get back a markdown report with:
- Themes clustered by semantic similarity (not keyword matching)
- Severity-weighted ranking so you know what to fix first
- Verbatim customer quotes as evidence for each theme
- Concrete feature-request implications a PM can take to engineering

Built for product managers drowning in feedback channels.

## How it works

```
CSV → [Local embeddings] → [KMeans clustering] → [Claude themes the clusters] → Markdown report
```

1. **Embed** each feedback item locally with `sentence-transformers` — no data leaves your machine until clustering is done
2. **Cluster** with KMeans on the embeddings
3. **Synthesize** themes by sending one batched prompt to Claude with representative samples from each cluster (uses prompt caching to keep cost low)
4. **Rank** themes by `severity × frequency` and render markdown

One Claude API call per run, regardless of how many feedback items you have.

## Install

```bash
git clone https://github.com/sauryadas/voc-synthesizer
cd voc-synthesizer
pip install -e .
```

## Configure

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Or copy `.env.example` to `.env`.

## Usage

### Input CSV format

Required column: `text`
Optional columns: `source`, `severity`, `customer_id`, `date`

```csv
text,source,severity,customer_id,date
"Export to PDF is broken with charts.",support,critical,c001,2026-04-12
"Project list page is unusably slow.",nps,high,c002,2026-04-13
...
```

### Run it

```bash
# Smallest invocation
voc examples/sample_feedback.csv

# Tune cluster count and output path
voc feedback.csv -o q2-themes.md -k 8
```

### Flags

| Flag | Default | Notes |
|---|---|---|
| `-o, --output` | `voc-report.md` | Output markdown file |
| `-k, --clusters` | `10` | Number of theme clusters |
| `--samples` | `12` | Representative samples per cluster sent to Claude |
| `--embed-model` | `all-MiniLM-L6-v2` | Any sentence-transformers model name |

## Example output

```markdown
# Voice of Customer Report

_Analyzed 30 feedback items into 5 themes, ranked by impact._

## Summary

| Rank | Theme | Severity | Mentions | % of total |
| --- | --- | --- | --- | --- |
| 1 | PDF export drops charts and images | critical | 6 | 20.0% |
| 2 | Project list performance at scale | high | 7 | 23.3% |
| 3 | SSO setup friction | critical | 4 | 13.3% |
| 4 | Missing bulk operations | medium | 5 | 16.7% |
| 5 | Mobile feature gaps | medium | 4 | 13.3% |
...
```

## Why local embeddings

Customer feedback often contains PII, account names, or competitive intel. Embedding locally means the only data that leaves your machine is the ~120 representative quotes Claude sees — not your entire dataset. For 100% local operation, swap the Claude step for a local model (Ollama) — the prompt format is unchanged.

## Roadmap

- [ ] HDBSCAN clustering for variable-density themes
- [ ] Incremental mode (re-cluster only new feedback against existing themes)
- [ ] Multi-source weighting (sales calls > NPS > random tweets)
- [ ] HTML report with interactive theme drill-down
- [ ] Slack/Linear integration to file action items automatically

## License

MIT
