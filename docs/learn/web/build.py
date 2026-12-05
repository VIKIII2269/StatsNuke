"""Bundle the course (three tracks of lessons, quiz banks, practicals) into web/course.json.

Run from the repository root after changing any lesson or quiz bank:

    uv run python docs/learn/web/build.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

LEARN = Path(__file__).resolve().parents[1]
ROOT = LEARN.parents[1]
OUT = Path(__file__).resolve().parent / "course.json"

# code, prefix, name, short, map, directory, blurb, parts (label, name, module numbers)
TRACKS: list[dict[str, Any]] = [
    {
        "code": "S",
        "prefix": "",
        "name": "StatsNuke forecasting",
        "short": "StatsNuke",
        "map": "pitch",
        "dir": LEARN,
        "blurb": "The maths, ML and engineering behind this repo's FPL forecasting system, from "
        "probability to a Monte Carlo simulator and a squad optimiser.",
        "parts": [
            ("Part A", "Foundations", ["00", "01", "02", "03", "04"]),
            ("Part B", "Data and evaluation", ["05", "06", "07"]),
            ("Part C", "Team level", ["08", "09", "10", "11"]),
            ("Part D", "Match and player level", ["12", "13", "14", "15"]),
            ("Part E", "Decisions and engineering", ["16", "17", "18"]),
            ("Part F", "Agentic AI", ["19", "20", "21"]),
        ],
    },
    {
        "code": "L",
        "prefix": "L",
        "name": "LLM maths & engineering",
        "short": "LLMs",
        "map": "network",
        "dir": LEARN / "tracks" / "llm",
        "blurb": "How large language models work, from vectors and backprop to attention, "
        "training at scale, inference, efficiency, alignment and retrieval.",
        "parts": [
            ("L1", "Maths toolkit", ["00", "01", "02", "03", "04"]),
            ("L2", "Neural nets and language models", ["05", "06", "07"]),
            ("L3", "The transformer", ["08", "09", "10"]),
            ("L4", "Scale and systems", ["11", "12", "13", "14"]),
            ("L5", "Making it useful", ["15", "16"]),
        ],
    },
    {
        "code": "A",
        "prefix": "A",
        "name": "Agentic AI",
        "short": "Agents",
        "map": "loop",
        "dir": LEARN / "tracks" / "agents",
        "blurb": "Building agents that use tools: the loop, tool design, context and memory, "
        "planning, multi-agent systems, evals, safety and production engineering.",
        "parts": [
            ("A1", "Foundations", ["00", "01", "02"]),
            ("A2", "Thinking and teamwork", ["03", "04"]),
            ("A3", "Shipping agents", ["05", "06", "07", "08"]),
        ],
    },
]


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def build_track(track: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    d: Path = track["dir"]
    pre: str = track["prefix"]
    banks = {}
    for p in sorted((d / "quizzes").glob("*.yaml")):
        raw = yaml.safe_load(p.read_text())
        banks[str(raw["module"]).zfill(2)] = raw
    scripts = sorted((d / "exercises").glob("ex[0-9][0-9]_*.py"))
    exercises = {pre + p.name[2:4]: rel(p) for p in scripts}
    part_of = {pre + n: (label, name) for label, name, nums in track["parts"] for n in nums}
    modules = []
    for md in sorted(d.glob("[0-9][0-9]-*.md")):
        mid = pre + md.name[:2]
        if mid not in banks:
            continue  # lesson still being written: no bank yet, so not in the app
        first, _, body = md.read_text().partition("\n")
        title = re.sub(r"^#\s*[A-Z]?\d+\s*·\s*", "", first).strip()
        modules.append(
            {
                "id": mid,
                "title": title,
                "file": md.name,
                "dir": rel(d) + "/",
                "track": track["code"],
                "part": part_of[mid][0],
                "partLabel": part_of[mid][0],
                "partName": part_of[mid][1],
                "md": body.lstrip("\n"),
                "exercise": exercises.get(mid),
                "questions": [
                    {k: v for k, v in q.items() if k != "check"} for q in banks[mid]["questions"]
                ],
            }
        )
    present = {m["id"] for m in modules}
    meta = {
        "code": track["code"],
        "name": track["name"],
        "short": track["short"],
        "map": track["map"],
        "blurb": track["blurb"],
        "parts": [
            {"label": label, "name": name, "modules": [pre + n for n in nums if pre + n in present]}
            for label, name, nums in track["parts"]
        ],
    }
    meta["parts"] = [p for p in meta["parts"] if p["modules"]]
    return meta, modules


def main() -> None:
    tracks, modules = [], []
    for t in TRACKS:
        meta, mods = build_track(t)
        if mods:
            tracks.append(meta)
            modules.extend(mods)
    course = {
        "version": 2,
        "tracks": tracks,
        "modules": modules,
        "mastery": 80,
        "minCoverage": 0.6,
    }
    OUT.write_text(json.dumps(course, ensure_ascii=False, separators=(",", ":")))
    n_q = sum(len(m["questions"]) for m in modules)
    per = ", ".join(f"{t['short']} {sum(len(p['modules']) for p in t['parts'])}" for t in tracks)
    size = OUT.stat().st_size // 1024
    print(f"wrote {rel(OUT)} ({size} KB): {len(modules)} modules ({per}), {n_q} questions")


if __name__ == "__main__":
    main()
