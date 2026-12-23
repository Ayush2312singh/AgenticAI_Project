"""Run with:  python -m backend.evaluation --repo <repo_id>"""

import argparse
import sys

import httpx2

from backend.evaluation.runner import EvaluationError, evaluate, format_report, load_questions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure search quality with questions that have known answers.")
    parser.add_argument("--repo", required=True, help="the repo_id of an imported repository")
    parser.add_argument("--questions", default="evaluation/requests_questions.json", help="the questions file")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="where the server is running")
    parser.add_argument("--k", type=int, default=10, help="how many results to look at (3 to 50)")
    args = parser.parse_args(argv)

    try:
        questions = load_questions(args.questions)
    except (OSError, ValueError) as error:
        print(f"Could not read the questions file: {error}")
        return 1
    try:
        with httpx2.Client(base_url=args.base_url, timeout=120) as client:
            report = evaluate(client, args.repo, questions, k=args.k)
    except httpx2.HTTPError:
        print(f"Could not reach the server at {args.base_url}. Is it running?")
        return 2
    except EvaluationError as error:
        print(f"Evaluation stopped: {error}")
        return 1
    print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
