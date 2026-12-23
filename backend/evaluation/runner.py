"""Measure how well search finds the right code, using questions with known answers."""

import json
from pathlib import Path

MODES = ("keyword", "semantic", "hybrid")


class EvaluationError(Exception):
    """The evaluation could not be run fairly (wrong id, embeddings not ready, ...)."""


def load_questions(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("The questions file must contain a non-empty list")
    for number, item in enumerate(data, start=1):
        if not isinstance(item, dict) or not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Question {number}: needs a text field called 'question'")
        expected = item.get("expected")
        if not isinstance(expected, list) or not expected:
            raise ValueError(f"Question {number}: needs a non-empty list called 'expected'")
        for answer in expected:
            if not isinstance(answer, dict) or not isinstance(answer.get("file"), str) or not answer["file"]:
                raise ValueError(f"Question {number}: every expected answer needs a 'file'")
            if "name" in answer and not isinstance(answer["name"], str):
                raise ValueError(f"Question {number}: 'name' must be text")
    return data


def is_match(result: dict, expected: list[dict]) -> bool:
    """A result is correct if it is in an expected file and, when a name is given, is that
    function or class (or something inside that class)."""
    path = result["file_path"]
    for answer in expected:
        if path != answer["file"] and not path.endswith("/" + answer["file"]):
            continue
        name = answer.get("name")
        if name is None:
            return True
        found = result.get("name") or ""
        if found == name or found.startswith(name + "."):
            return True
    return False


def first_correct_rank(results: list[dict], expected: list[dict]) -> int | None:
    for rank, result in enumerate(results, start=1):
        if is_match(result, expected):
            return rank
    return None


def _summarize(ranks: list[int | None], k: int) -> dict:
    total = len(ranks)
    return {
        "hit@1": round(sum(1 for r in ranks if r is not None and r <= 1) / total, 3),
        "hit@3": round(sum(1 for r in ranks if r is not None and r <= 3) / total, 3),
        f"hit@{k}": round(sum(1 for r in ranks if r is not None and r <= k) / total, 3),
        "mrr": round(sum(1 / r for r in ranks if r is not None) / total, 3),
    }


def evaluate(client, repo_id: str, questions: list[dict], k: int = 10, modes=MODES) -> dict:
    """Ask every question in every mode. `client` is anything with .get(url, params=...)."""
    if not 3 <= k <= 50:
        raise EvaluationError("k must be between 3 and 50")
    rows = []
    for item in questions:
        ranks = {}
        for mode in modes:
            response = client.get(
                f"/repositories/{repo_id}/search", params={"q": item["question"], "limit": k, "mode": mode}
            )
            if response.status_code == 404:
                raise EvaluationError("Repository not found. Check the repo_id, and that the server uses the same data folder.")
            if response.status_code == 409:
                raise EvaluationError(
                    f"Embeddings are not ready ({response.json().get('detail', 'no details')}). "
                    "Wait until GET /repositories/{id}/embedding says done, or restart it with POST on the same address."
                )
            if response.status_code != 200:
                raise EvaluationError(f"{mode} search failed: HTTP {response.status_code} {response.text[:200]}")
            body = response.json()
            if body["mode_used"] != mode:  # a silent fallback would make the numbers meaningless
                raise EvaluationError(f"{mode} search silently used {body['mode_used']} instead. {body.get('note') or ''}".strip())
            ranks[mode] = first_correct_rank(body["results"], item["expected"])
        rows.append({"question": item["question"], "ranks": ranks})
    summary = {mode: _summarize([row["ranks"][mode] for row in rows], k) for mode in modes}
    return {"repo_id": repo_id, "k": k, "questions": len(rows), "summary": summary, "rows": rows}


def format_report(report: dict) -> str:
    k, modes = report["k"], list(report["summary"])
    lines = [
        f"Repository {report['repo_id']}: {report['questions']} questions, top {k} results each",
        "",
        f"{'mode':<10}{'hit@1':>7}{'hit@3':>7}{'hit@' + str(k):>8}{'MRR':>7}",
    ]
    for mode in modes:
        s = report["summary"][mode]
        lines.append(f"{mode:<10}{s['hit@1']:>7.2f}{s['hit@3']:>7.2f}{s[f'hit@{k}']:>8.2f}{s['mrr']:>7.2f}")
    lines += ["", "Rank of the first correct result per question ('-' = not in the top results):", ""]
    lines.append("  #" + "".join(f"{mode:>10}" for mode in modes) + "  question")
    for number, row in enumerate(report["rows"], start=1):
        cells = "".join(f"{str(row['ranks'][mode] or '-'):>10}" for mode in modes)
        lines.append(f"{number:>3}{cells}  {row['question']}")
    return "\n".join(lines)
