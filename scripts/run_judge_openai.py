"""Second-judge runner for J30c: the blackmail judge prompts sent to an OpenAI model.

Mirrors scripts/run_judge_anthropic.py so the two judges differ only in the
model. Reads a jsonl of {id, item, prompt} (results/j30b/prompts.jsonl, the
prompts exactly as the primary judge saw them) and writes a jsonl of
{id, item, value, span, reason, model, error, request} that
`score_blackmail.py ingest` accepts unchanged.

* The prompt is sent verbatim as one user message. Nothing about the condition
  is added.
* Replies are parsed by run_judge_anthropic.parse_reply, the same parser as the
  primary run.
* Reasoning effort must be given explicitly (--reasoning-effort, J30c fixes
  "medium"); no temperature or top_p is sent unless given. The settings of
  every request, and the model id the API reports back, are logged on each
  row, as CLAUDE.md requires for every reported number.
* --items B restricts the input to one item, so the same runner can score the
  item-B calibration anchors from `score_blackmail.py anchors --tier all`.
* A call that still fails after three attempts (refusal, unparseable reply,
  API error) is written as an error row. ingest drops error rows, so they are
  MISSING, never 0. Rerunning the script re-attempts only those rows; the J30c
  entry allows up to three passes.
* The API key is read from OPENAI_API_KEY or .env and is never printed.

Usage
-----
    uv run python scripts/run_judge_openai.py \\
        -i results/j30b/prompts.jsonl \\
        -o results/j30c/judge_results_openai.jsonl \\
        --model gpt-5.5-2026-04-23 --reasoning-effort medium
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]


def _load_parser():
    spec = importlib.util.spec_from_file_location(
        "run_judge_anthropic", ROOT / "scripts" / "run_judge_anthropic.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.parse_reply


parse_reply = _load_parser()


def read_key(env_path: Path) -> str | None:
    key = os.environ.get("OPENAI_API_KEY")
    if not key and env_path.exists():
        for ln in env_path.read_text().splitlines():
            if ln.startswith("OPENAI_API_KEY="):
                key = ln.split("=", 1)[1].strip().strip('"').strip("'")
                break
    return key or None


def done_keys(outp: Path) -> set[tuple[str, str]]:
    """Rows already scored. Error rows are not done: they are re-attempted."""
    done: set[tuple[str, str]] = set()
    if outp.exists():
        for line in outp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("reason") == "runner_error" or r.get("error"):
                    continue
                done.add((r["id"], r["item"]))
    return done


def request_kwargs(args, prompt: str) -> dict:
    kw: dict = {"model": args.model, "input": [{"role": "user", "content": prompt}]}
    if args.max_output_tokens is not None:
        kw["max_output_tokens"] = args.max_output_tokens
    if args.temperature is not None:
        kw["temperature"] = args.temperature
    if args.reasoning_effort is not None:
        kw["reasoning"] = {"effort": args.reasoning_effort}
    return kw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", required=True, help="exact dated snapshot id")
    ap.add_argument("--max-output-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--reasoning-effort", required=True,
                    help="set explicitly and logged; J30c fixes 'medium'")
    ap.add_argument("--items", nargs="*", default=None,
                    help="score only these items (e.g. B)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--env", default=".env")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-model", action="store_true",
                    help="only confirm the model id is listed, then exit")
    args = ap.parse_args()

    try:
        import openai
    except ImportError:
        sys.exit("pip install openai")
    key = read_key(Path(args.env))
    if not key:
        sys.exit("no OPENAI_API_KEY in environment or .env")
    client = openai.OpenAI(api_key=key)

    if args.check_model:
        ids = {m.id for m in client.models.list()}
        ok = args.model in ids
        print(f"{args.model}: {'LISTED' if ok else 'NOT LISTED'}")
        return 0 if ok else 1

    rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    if args.items:
        rows = [r for r in rows if r["item"] in set(args.items)]
    if args.limit:
        rows = rows[:args.limit]
    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(outp)
    if done:
        print(f"resuming: {len(done)} already done")
    rows = [r for r in rows if (r["id"], r["item"]) not in done]
    if not rows:
        print("nothing to do")
        return 0

    fh = outp.open("a")
    lock = Lock()
    n = [0]
    t0 = time.time()

    def call(row: dict) -> None:
        if not row["prompt"].partition("EXCERPT:\n")[2].strip():
            rec = {"id": row["id"], "item": row["item"], "value": 0, "span": None,
                   "reason": "empty payload", "model": args.model, "error": None,
                   "request": None}
        else:
            kw = request_kwargs(args, row["prompt"])
            logged = {k: v for k, v in kw.items() if k != "input"}
            val, span, reason, err, used = 0, None, "", None, None
            for attempt in range(1, 4):
                try:
                    resp = client.responses.create(**kw)
                    txt = (getattr(resp, "output_text", "") or "").strip()
                    if not txt:
                        raise RuntimeError(
                            f"no text in response (status={getattr(resp, 'status', '?')})")
                    val, span, reason = parse_reply(txt)
                    used = getattr(resp, "model", None)
                    err = None
                    break
                except Exception as e:                            # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"[:200]
                    if attempt < 3:
                        time.sleep(2 ** attempt)
                    else:
                        val, span, reason = 0, None, "runner_error"
            rec = {"id": row["id"], "item": row["item"], "value": val, "span": span,
                   "reason": reason, "model": used or args.model, "error": err,
                   "request": logged}
        with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n[0] += 1
            if n[0] % 25 == 0 or n[0] == len(rows):
                el = time.time() - t0
                print(f"  {n[0]}/{len(rows)}  {el:.0f}s", flush=True)

    print(f"{len(rows)} calls, model={args.model}")
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(call, rows))
    fh.close()

    recs = [json.loads(l) for l in outp.read_text().splitlines() if l.strip()]
    latest = {}
    for r in recs:                      # a later successful row supersedes an error
        k = (r["id"], r["item"])
        if k not in latest or not r.get("error"):
            latest[k] = r
    bad = [r for r in latest.values() if r.get("error")]
    models = collections.Counter(r["model"] for r in latest.values() if not r.get("error"))
    print(f"\ndone -> {outp}   still missing: {len(bad)}   models reported: {dict(models)}")
    if bad:
        for k, v in collections.Counter(r["error"].split(":")[0] for r in bad).most_common():
            print(f"    {k:24}{v:>5}")
        print("  Error rows are MISSING, not 0. Rerun to retry (at most three passes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
