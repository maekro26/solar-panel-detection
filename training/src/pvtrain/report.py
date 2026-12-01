"""Put finished runs side by side."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .train import RESULT_FILE


def load_results(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Every finished run in a folder, oldest name first."""
    return [json.loads(f.read_text()) for f in sorted(Path(runs_dir).glob(f"*/{RESULT_FILE}"))]


def results_table(results: list[dict[str, Any]]) -> str:
    """A Markdown table: AP50 per class, mAP50, mAP50-95, size and speed, one column per run."""
    if not results:
        return "no finished runs\n"
    classes = list(dict.fromkeys(c for r in results for c in r["ap50"]))
    rows: list[list[str]] = [["class (AP50)", *[r["name"] for r in results]]]
    rows += [[c, *[f"{r['ap50'].get(c, 0):.3f}" for r in results]] for c in classes]
    rows += [
        ["**mAP50**", *[f"**{r['map50']:.3f}**" for r in results]],
        ["mAP50-95", *[f"{r['map']:.3f}" for r in results]],
        ["params (M)", *[f"{r['params']:.2f}" for r in results]],
        ["GFLOPs", *[f"{r['gflops']:.1f}" for r in results]],
        ["infer ms/img", *[f"{r['ms']:.1f}" for r in results]],
        ["imgsz", *[str(r["imgsz"]) for r in results]],
        ["epochs", *[str(r["epochs"]) for r in results]],
    ]
    splits = sorted({r["split"] for r in results})
    lines = [f"Scored on the {' / '.join(splits)} split.\n", "| " + " | ".join(rows[0]) + " |"]
    lines.append("|" + "---|" * len(rows[0]))
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines) + "\n"
