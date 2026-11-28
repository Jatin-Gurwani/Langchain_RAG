"""Evaluation runner script for LangChain RAG using DeepEval.

Supports:
    uv run python tests/evals/run_eval.py --smoke      # 5 questions smoke run
    uv run python tests/evals/run_eval.py --batch-15   # 15 questions run
    uv run python tests/evals/run_eval.py --full       # All 20 questions run
    uv run python tests/evals/run_eval.py --all-78    # Full 78 benchmark run
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Default to chroma if not set
if "VECTOR_DB_PROVIDER" not in os.environ:
    os.environ["VECTOR_DB_PROVIDER"] = "chroma"

from config.schema import get_settings
get_settings.cache_clear()

from deepeval.test_case import LLMTestCase
from core.vectordb import get_vector_db, retrieve_chunks
from core.chain import get_chain
from tests.evals.metrics import (
    faithfulness,
    answer_relevancy,
    contextual_relevancy,
    reva_rule_adherence,
)


def load_dataset(mode: str) -> list[dict]:
    eval_dir = Path(__file__).parent
    files = {
        "smoke": eval_dir / "dataset_5_smoke.json",
        "batch15": eval_dir / "dataset_15.json",
        "full": eval_dir / "dataset_20.json",
        "all78": eval_dir / "dataset_all_78.json",
    }
    path = files.get(mode, files["smoke"])
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at {path}. Run prepare_datasets.py first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation(
    mode: str = "smoke",
    collection_name: str = "ai_engineering",
    k: int = 5,
    report_dir_path: str = "report",
    output_report: bool = True,
):
    print("=" * 80, flush=True)
    print(f"  LangChain RAG DeepEval Evaluation Runner", flush=True)
    print(f"  Mode: {mode.upper()} | Collection: {collection_name} | Retrieval k: {k}", flush=True)
    print(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("=" * 80, flush=True)

    dataset = load_dataset(mode)
    print(f"Loaded {len(dataset)} evaluation questions.", flush=True)

    db = get_vector_db(collection_name)
    chain = get_chain(db)

    metrics = [faithfulness, answer_relevancy, contextual_relevancy, reva_rule_adherence]
    results = []

    for idx, item in enumerate(dataset, start=1):
        query = item["input"]
        expected_output = item["expected_output"]
        meta = item.get("additional_metadata", {})
        qid = meta.get("id", f"Q{idx:03d}")
        diff = meta.get("difficulty", "unknown")
        qtype = meta.get("question_type", "unknown")

        print(f"\n[{idx}/{len(dataset)}] Case {qid} ({diff.upper()} | {qtype})", flush=True)
        print(f"Query: {query}", flush=True)

        start_time = time.time()

        # 1. Retrieve context
        retrieved = retrieve_chunks(db=db, query=query, k=k)
        retrieval_context = [doc.page_content for doc, _ in retrieved] if retrieved else ["No context found."]

        # 2. Invoke RAG chain
        try:
            actual_output = chain.invoke({"question": query, "history": []})
        except Exception as e:
            actual_output = f"ERROR: {e}"

        elapsed = time.time() - start_time

        print(f"Actual Answer: {actual_output}", flush=True)
        print(f"Expected Answer: {expected_output}", flush=True)

        # 3. Create DeepEval TestCase
        test_case = LLMTestCase(
            input=query,
            actual_output=str(actual_output),
            expected_output=expected_output,
            retrieval_context=retrieval_context,
        )

        # 4. Measure metrics
        scores = {}
        for m in metrics:
            try:
                m.measure(test_case)
                score = round(float(m.score or 0.0), 3)
                is_pass = bool(m.is_successful())
                scores[m.__class__.__name__] = {
                    "score": score,
                    "passed": is_pass,
                    "reason": getattr(m, "reason", ""),
                }
                status_icon = "PASS" if is_pass else "FAIL"
                print(f"  -> {m.__class__.__name__}: {score} [{status_icon}]", flush=True)
            except Exception as e:
                scores[m.__class__.__name__] = {"score": 0.0, "passed": False, "reason": str(e)}
                print(f"  -> {m.__class__.__name__}: ERROR ({e})", flush=True)

        results.append({
            "id": qid,
            "difficulty": diff,
            "question_type": qtype,
            "input": query,
            "actual_output": str(actual_output),
            "expected_output": expected_output,
            "retrieval_context_count": len(retrieval_context),
            "latency_seconds": round(elapsed, 2),
            "metrics": scores,
        })

    # Summary table
    print("\n" + "=" * 80, flush=True)
    print("  EVALUATION SUMMARY", flush=True)
    print("=" * 80, flush=True)
    metric_names = [m.__class__.__name__ for m in metrics]
    header = f"{'Metric':<28} | {'Avg Score':<10} | {'Passed':<10} | {'Pass Rate'}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    summary_stats = {}
    for mname in metric_names:
        total = len(results)
        passed = sum(1 for r in results if r["metrics"].get(mname, {}).get("passed", False))
        avg_score = sum(r["metrics"].get(mname, {}).get("score", 0.0) for r in results) / total if total else 0.0
        pass_rate = (passed / total) * 100 if total else 0.0
        summary_stats[mname] = {
            "avg_score": round(avg_score, 3),
            "passed": passed,
            "total": total,
            "pass_rate_pct": round(pass_rate, 1),
        }
        print(f"{mname:<28} | {avg_score:<10.3f} | {f'{passed}/{total}':<10} | {pass_rate:.1f}%", flush=True)

    # Save reports in /report (or specified path)
    if output_report:
        report_dir = Path(report_dir_path)
        report_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        json_file = report_dir / f"eval_report_{mode}_{timestamp_str}.json"
        latest_json = report_dir / f"eval_report_{mode}_latest.json"
        md_file = report_dir / f"eval_report_{mode}.md"

        report_payload = {
            "mode": mode,
            "collection": collection_name,
            "k": k,
            "timestamp": datetime.now().isoformat(),
            "summary": summary_stats,
            "details": results,
        }

        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)
        with open(latest_json, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)

        # Generate markdown report
        md_lines = [
            f"# DeepEval RAG Evaluation Report ({mode.upper()})\n",
            f"- **Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- **Collection**: `{collection_name}`",
            f"- **Questions Evaluated**: {len(results)}\n",
            "## Summary Scorecard\n",
            "| Metric | Average Score | Passed | Pass Rate |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for mname in metric_names:
            st = summary_stats[mname]
            md_lines.append(f"| **{mname}** | {st['avg_score']:.3f} | {st['passed']}/{st['total']} | {st['pass_rate_pct']:.1f}% |")

        md_lines.append("\n## Detailed Question Breakdown\n")
        for r in results:
            md_lines.append(f"### {r['id']} ({r['difficulty'].upper()} | {r['question_type']})")
            md_lines.append(f"**Question:** {r['input']}\n")
            md_lines.append(f"**Expected:** {r['expected_output']}\n")
            md_lines.append(f"**Actual:** {r['actual_output']}\n")
            md_lines.append("**Scores:**")
            for mname, mval in r["metrics"].items():
                status = "PASS" if mval["passed"] else "FAIL"
                md_lines.append(f"- **{mname}**: `{mval['score']}` ({status}) - *{mval.get('reason', '')}*")
            md_lines.append("\n---\n")

        with open(md_file, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))

        print(f"\nDetailed JSON report saved to: {json_file}", flush=True)
        print(f"Markdown report saved to: {md_file}", flush=True)

    return summary_stats


def main():
    parser = argparse.ArgumentParser(description="DeepEval RAG Evaluation Runner")
    parser.add_argument("--smoke", action="store_true", help="Run 5-question quick smoke run")
    parser.add_argument("--batch-15", action="store_true", help="Run 15-question run")
    parser.add_argument("--full", action="store_true", help="Run all 20 questions")
    parser.add_argument("--all-78", action="store_true", help="Run all 78 goldens")
    parser.add_argument("--collection", default="ai_engineering", help="Vector collection name")
    parser.add_argument("--k", type=int, default=5, help="Number of retrieved chunks")
    parser.add_argument("--report-dir", default="report", help="Directory to save eval reports")

    args = parser.parse_args()

    if args.batch_15:
        mode = "batch15"
    elif args.full:
        mode = "full"
    elif args.all_78:
        mode = "all78"
    else:
        mode = "smoke"

    run_evaluation(
        mode=mode,
        collection_name=args.collection,
        k=args.k,
        report_dir_path=args.report_dir,
    )


if __name__ == "__main__":
    main()
