import json
import os
from dataclasses import dataclass

from anthropic import Anthropic

from .pipeline import Cluster

MODEL = "claude-sonnet-4-5"

SYSTEM_PROMPT = """You are a senior product analyst synthesizing voice-of-customer feedback for a product manager.

For each cluster of customer feedback, produce a concise theme that a PM can act on. You must return STRICT JSON in this exact shape — no prose before or after, no markdown fences:

{
  "themes": [
    {
      "cluster_id": <int>,
      "title": "<3-7 word noun phrase, sentence case>",
      "summary": "<1-2 sentences describing what customers are saying and why it matters>",
      "severity": "<critical | high | medium | low>",
      "feature_request": "<concrete product change this implies, or empty string if pure feedback>",
      "evidence": ["<verbatim quote 1>", "<verbatim quote 2>", "<verbatim quote 3>"]
    }
  ]
}

Severity rubric:
- critical: blocks customer workflows, churn risk, security/compliance
- high: significant friction, repeated across many customers, revenue at risk
- medium: meaningful UX or efficiency issue
- low: nice-to-have, polish, edge cases

Evidence quotes MUST be exact substrings from the input feedback — do not paraphrase.
Pick 3 quotes that best represent the cluster's diversity (different angles, not duplicates).
"""


@dataclass
class Theme:
    cluster_id: int
    title: str
    summary: str
    severity: str
    feature_request: str
    evidence: list[str]
    size: int


def _format_clusters_for_prompt(clusters: list[Cluster], samples_per_cluster: int) -> str:
    lines: list[str] = []
    for c in clusters:
        lines.append(f"\n## Cluster {c.cluster_id} ({c.size} items)")
        for fb in c.representative_samples(samples_per_cluster):
            tag = f"[{fb.source}"
            if fb.severity:
                tag += f", {fb.severity}"
            tag += "]"
            lines.append(f"  {tag} {fb.text}")
    return "\n".join(lines)


def synthesize_themes(
    clusters: list[Cluster],
    samples_per_cluster: int = 12,
    client: Anthropic | None = None,
) -> list[Theme]:
    """One Claude call labels every cluster. Uses prompt caching on the system prompt."""
    client = client or Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    user_msg = (
        "Here are the clusters of customer feedback. Synthesize one theme per cluster.\n"
        + _format_clusters_for_prompt(clusters, samples_per_cluster)
    )

    resp = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_msg}],
    )

    raw = resp.content[0].text.strip()
    data = json.loads(raw)
    by_id = {c.cluster_id: c for c in clusters}
    themes = [
        Theme(
            cluster_id=t["cluster_id"],
            title=t["title"],
            summary=t["summary"],
            severity=t["severity"],
            feature_request=t.get("feature_request", ""),
            evidence=t.get("evidence", []),
            size=by_id[t["cluster_id"]].size,
        )
        for t in data["themes"]
    ]
    return themes


SEVERITY_WEIGHT = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def rank_themes(themes: list[Theme], total_feedback: int) -> list[Theme]:
    """Rank by severity weight × frequency share. Higher = more important."""
    def score(t: Theme) -> float:
        return SEVERITY_WEIGHT.get(t.severity.lower(), 1) * (t.size / max(total_feedback, 1))
    return sorted(themes, key=score, reverse=True)


def render_report(themes: list[Theme], total_feedback: int) -> str:
    lines: list[str] = [
        "# Voice of Customer Report",
        "",
        f"_Analyzed **{total_feedback}** feedback items into **{len(themes)}** themes, ranked by impact._",
        "",
        "## Summary",
        "",
        "| Rank | Theme | Severity | Mentions | % of total |",
        "| --- | --- | --- | --- | --- |",
    ]
    for i, t in enumerate(themes, 1):
        pct = 100 * t.size / max(total_feedback, 1)
        lines.append(f"| {i} | {t.title} | {t.severity} | {t.size} | {pct:.1f}% |")
    lines.append("")
    lines.append("---")
    lines.append("")

    for i, t in enumerate(themes, 1):
        lines.append(f"## {i}. {t.title}")
        lines.append("")
        lines.append(f"**Severity:** {t.severity}  |  **Mentions:** {t.size}")
        lines.append("")
        lines.append(t.summary)
        lines.append("")
        if t.feature_request:
            lines.append(f"**Implied product change:** {t.feature_request}")
            lines.append("")
        if t.evidence:
            lines.append("**Evidence:**")
            for q in t.evidence:
                lines.append(f"> {q}")
                lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)
