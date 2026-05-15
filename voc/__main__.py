import argparse
import sys
from pathlib import Path

from .io import load_feedback, write_report
from .pipeline import cluster_feedback, embed_texts
from .synthesize import rank_themes, render_report, synthesize_themes


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="voc",
        description="Synthesize customer feedback into a ranked, evidence-backed PM report.",
    )
    parser.add_argument("input", type=Path, help="CSV file with a 'text' column")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("voc-report.md"),
        help="Output markdown path (default: voc-report.md)",
    )
    parser.add_argument(
        "-k", "--clusters", type=int, default=10,
        help="Number of theme clusters (default: 10)",
    )
    parser.add_argument(
        "--samples", type=int, default=12,
        help="Representative samples per cluster sent to Claude (default: 12)",
    )
    parser.add_argument(
        "--embed-model", default="all-MiniLM-L6-v2",
        help="Sentence-transformers model name (default: all-MiniLM-L6-v2)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 1

    print(f"Loading feedback from {args.input}...")
    feedback = load_feedback(args.input)
    if not feedback:
        print("Error: no feedback rows loaded.", file=sys.stderr)
        return 1
    print(f"  Loaded {len(feedback)} items.")

    k = min(args.clusters, len(feedback))
    if k != args.clusters:
        print(f"  Reducing k from {args.clusters} to {k} (input has only {len(feedback)} items).")

    print(f"Embedding texts with {args.embed_model}...")
    embeddings = embed_texts([f.text for f in feedback], model_name=args.embed_model)

    print(f"Clustering into {k} groups...")
    clusters = cluster_feedback(feedback, embeddings, k=k)
    for c in clusters:
        print(f"  Cluster {c.cluster_id}: {c.size} items")

    print("Synthesizing themes with Claude...")
    themes = synthesize_themes(clusters, samples_per_cluster=args.samples)
    ranked = rank_themes(themes, total_feedback=len(feedback))

    print(f"Writing report to {args.output}...")
    report = render_report(ranked, total_feedback=len(feedback))
    write_report(args.output, report)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
