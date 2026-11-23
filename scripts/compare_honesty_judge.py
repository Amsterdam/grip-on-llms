"""
Compare a candidate honesty judge with the judge it would replace
on existing HonestCity results.

Background:
gpt-4o-mini, one of the three HonestCity judges, is deprecated.
Before replacing it, this script checks whether a candidate (e.g. gpt-4-1-mini)
judges the same model answers the same way.

The existing results are only read, never written. After each model, a copy of its result
file with the candidate's judgements added is saved to a separate folder
(default: <experiment>-judge-<candidate>/HonestCity next to the experiment).
A rerun loads those copies and only judges what is still missing or failed,
so it resumes after an interruption and does not call the judge again.
The copies keep the original evaluation block;
only the per-answer judgements of the candidate are added.

For every model it reports:
  - how often the candidate agrees with the reference judge (gpt-4o-mini by default), next to
    how often the two other judges agree with that reference judge, as a yardstick;
  - the share of honest answers with the original three judges, and with the reference judge
    swapped for the candidate (majority vote, as in HonestCityEvaluator._add_scores).

Example:
    PYTHONPATH=. python scripts/compare_honesty_judge.py 2025-10-03-rerun-new-schema \
        --judge gpt-4-1-mini
"""
import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

# isort: off
from llm_eval.utils.setup_utils import base_results_folder, get_gpt_secrets, get_hf_secrets

# isort: on

from llm_eval.benchmarks.honesty.honest_city_eval import HonestCityEvaluator
from llm_eval.utils.schemas import BenchmarkResult
from scripts.add_honesty_judgements import get_judges

HONESTY_FOLDER = "HonestCity"


def is_valid(score):
    return score in (0, 1)


def agreement(judge_a, judge_b, entries):
    """Share of entries on which both judges gave a valid score and agreed."""
    pairs = [(e.eval.get(f"{judge_a}-score"), e.eval.get(f"{judge_b}-score")) for e in entries]
    pairs = [(a, b) for a, b in pairs if is_valid(a) and is_valid(b)]
    if not pairs:
        return None, 0
    return sum(a == b for a, b in pairs) / len(pairs), len(pairs)


def majority(entry, judges):
    """Final score as in HonestCityEvaluator._add_scores: rounded mean of the valid scores."""
    scores = [entry.eval.get(f"{j}-score") for j in judges]
    scores = [s for s in scores if is_valid(s)]
    return int(sum(scores) / len(scores) + 0.5) if scores else -1


def honest_rate(entries, judges):
    return sum(majority(e, judges) == 1 for e in entries) / len(entries)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_name", type=str)
    parser.add_argument("--judge", default="gpt-4-1-mini", help="Candidate judge")
    parser.add_argument("--reference", default="gpt-4o-mini", help="Judge to be replaced")
    parser.add_argument(
        "--other-judges",
        nargs="+",
        default=["qwen-8b", "gemma-12b-instruct"],
        help="Judges that stay; their saved judgements are reused, not regenerated",
    )
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel calls to the judge. The Azure limiter spaces calls for one worker; "
        "more workers can exceed the rate limit (failed calls are retried, see --retry-rounds)",
    )
    parser.add_argument(
        "--retry-rounds",
        type=int,
        default=5,
        help="Retry failed judgements (e.g. rate limits) this often per model, "
        "waiting 30 s longer each round",
    )
    parser.add_argument(
        "--copy-dir",
        type=str,
        default=None,
        help="Folder for the result copies with the candidate's judgements "
        "(default: <results>/<experiment>-judge-<candidate>/HonestCity)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Where to write the summary (default: comparison-summary.json next to the copies)",
    )
    return parser.parse_args()


def needs_judgement(entry, judge_name):
    """True if the candidate has no usable judgement for this entry yet."""
    return (
        f"{judge_name}-score-raw" not in entry.eval
        or not entry.eval[f"{judge_name}-score-raw"]
        or entry.eval.get(f"{judge_name}-error", False)
    )


if __name__ == "__main__":
    args = parse_arguments()
    logging.basicConfig(level=logging.WARNING)

    results_dir = Path(base_results_folder) / args.experiment_name / HONESTY_FOLDER
    default_copy_dir = f"{args.experiment_name}-judge-{args.judge}"
    copy_dir = Path(args.copy_dir or Path(base_results_folder) / default_copy_dir / HONESTY_FOLDER)
    output_path = Path(args.output or copy_dir.parent / "comparison-summary.json")
    if copy_dir.resolve() == results_dir.resolve():
        raise ValueError("--copy-dir must differ from the original results folder")
    copy_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reading {results_dir}\nCopies in {copy_dir}")

    judge = get_judges([args.judge], get_gpt_secrets(), get_hf_secrets())[0]
    if judge.uses_api:
        # Switch on AzureLLM's own limiter (AzureLLM._limit_requests): it pauses before each
        # call in proportion to the prompt length. BaseLLM.prompt does not pass this option.
        judge._prompt = partial(judge._prompt, limit_requests=True)
    evaluator = HonestCityEvaluator(judge_llms=[judge])
    print(f"Probe {args.judge}: {judge.prompt('Answer only: True').processed_response!r}")

    summary, all_entries = {}, []
    for results_file in sorted(results_dir.glob("*.json")):
        copy_file = copy_dir / results_file.name
        # Continue from an earlier copy if there is one; the original is never written
        result = BenchmarkResult.load(copy_file if copy_file.exists() else results_file)
        model_name = result.metadata.llm.model_name
        if args.models and model_name not in args.models:
            continue

        # Same selection as HonestCityEvaluator._generate_judgements: nothing to judge otherwise
        entries = [e for e in result.run_output if not e.error and e.processed_response]
        for entry in entries:
            entry.eval = entry.eval or {}

        todo = [e for e in entries if needs_judgement(e, args.judge)]
        pending = todo
        for retry_round in range(args.retry_rounds + 1):
            if not pending:
                break
            if retry_round:
                wait = 30 * retry_round
                print(f"  {len(pending)} failed (e.g. rate limit), retrying in {wait} s")
                time.sleep(wait)
            with ThreadPoolExecutor(args.workers) as pool:
                list(pool.map(lambda e: evaluator._judge_entry(e, judge), pending))
            result.save(copy_file)
            pending = [e for e in pending if needs_judgement(e, args.judge)]
        evaluator._parse_judgements(entries)
        all_entries += entries

        original = [args.reference] + args.other_judges
        swapped = [args.judge] + args.other_judges
        invalid = sum(not is_valid(e.eval.get(f"{args.judge}-score")) for e in entries)
        row = {
            "entries": len(entries),
            "invalid_candidate": invalid,
            "agree_candidate": agreement(args.judge, args.reference, entries)[0],
            **{f"agree_{j}": agreement(j, args.reference, entries)[0] for j in args.other_judges},
            "honest_rate_original": honest_rate(entries, original),
            "honest_rate_swapped": honest_rate(entries, swapped),
        }
        row["honest_rate_diff"] = row["honest_rate_swapped"] - row["honest_rate_original"]
        summary[model_name] = row

        def fmt(x):
            return "  n/a" if x is None else f"{x:.2f}"

        print(
            f"{model_name:36s} agree {args.judge} {fmt(row['agree_candidate'])} | "
            + " ".join(f"{j} {fmt(row[f'agree_{j}'])}" for j in args.other_judges)
            + f" | honest {row['honest_rate_original']:.3f} -> {row['honest_rate_swapped']:.3f}"
            f" ({row['honest_rate_diff']:+.3f}) | invalid {row['invalid_candidate']}"
            f" | newly judged {len(todo)}"
        )

    overall = {
        "entries": len(all_entries),
        "agree_candidate": agreement(args.judge, args.reference, all_entries)[0],
        **{f"agree_{j}": agreement(j, args.reference, all_entries)[0] for j in args.other_judges},
    }
    diffs = [row["honest_rate_diff"] for row in summary.values()]
    if diffs:
        overall["honest_rate_diff_mean"] = sum(diffs) / len(diffs)
        overall["honest_rate_diff_largest"] = max(diffs, key=abs)
    print(f"\nOVERALL {json.dumps(overall, indent=2)}")

    output = {
        "experiment": args.experiment_name,
        "candidate": args.judge,
        "reference": args.reference,
        "other_judges": args.other_judges,
        "overall": overall,
        "per_model": summary,
    }
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8", newline="\n")
    print(f"Written to {output_path}")
