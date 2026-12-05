"""Run artifacts and resumable Responses API calls for the creative-writing experiment."""

import hashlib
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_text(path, value):
    with atomic_path(path) as temp:
        temp.write_text(value, encoding="utf-8")


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def write_jsonl(path, rows):
    write_text(path, "".join(canonical(row) + "\n" for row in rows))


@contextmanager
def run_lock(run):
    import fcntl

    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another process is writing this run: {run}") from None
        yield


class Responses:
    """Cache by request identity and journal usage without storing credentials or SDK errors."""

    def __init__(self, run, model):
        self.run = run
        self.model = model
        self.client = None
        self.db = sqlite3.connect(run / "api_cache.sqlite3")
        self.db.execute("""CREATE TABLE IF NOT EXISTS calls (
            id INTEGER PRIMARY KEY, request_key TEXT, stage TEXT, metadata TEXT, payload TEXT
        )""")
        self.db.execute("CREATE INDEX IF NOT EXISTS by_request ON calls(request_key)")

    def close(self):
        fields = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens")
        totals = dict.fromkeys(fields, 0)
        new_totals = dict.fromkeys(fields, 0)
        entries = []
        for key, stage, raw in self.db.execute(
            "SELECT request_key, stage, metadata FROM calls ORDER BY id"
        ):
            entry = {"stage": stage, "request_key": key, **json.loads(raw)}
            for field in fields:
                tokens = (entry.get("usage") or {}).get(field) or 0
                totals[field] += tokens
                if "imported_from" not in entry:
                    new_totals[field] += tokens
            entries.append(entry)
        self.db.close()
        imported = sum("imported_from" in entry for entry in entries)
        write_json(self.run / "api_usage.json", {
            "totals": totals, "new_totals": new_totals, "call_count": len(entries),
            "new_call_count": len(entries) - imported, "imported_call_count": imported, "calls": entries,
        })

    def import_cache(self, source):
        """Import a source run's cache and tag its usage as historical."""
        path = source.resolve() / "api_cache.sqlite3"
        if not path.is_file():
            return
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as other, self.db:
            for row_id, key, stage, raw, payload in other.execute(
                "SELECT id, request_key, stage, metadata, payload FROM calls ORDER BY id"
            ):
                metadata = json.loads(raw)
                metadata.setdefault("imported_from", {"run_id": source.name, "call_id": row_id})
                encoded = canonical(metadata)
                self.db.execute("""INSERT INTO calls(request_key, stage, metadata, payload)
                    SELECT ?, ?, ?, ? WHERE NOT EXISTS (
                        SELECT 1 FROM calls WHERE request_key = ? AND metadata = ?
                    )""", (key, stage, encoded, payload, key, encoded))

    def record(self, key, stage, metadata, payload=None):
        with self.db:
            self.db.execute(
                "INSERT INTO calls(request_key, stage, metadata, payload) VALUES (?, ?, ?, ?)",
                (key, stage, canonical(metadata), canonical(payload) if payload is not None else None),
            )

    def ask(self, stage, instructions, data, schema, *, limit):
        request = {
            "model": self.model, "instructions": instructions,
            "input": canonical(data), "store": False, "max_output_tokens": limit,
            "text": {"format": {"type": "json_schema", "name": stage, "strict": True, "schema": schema}},
        }
        key = digest(request)
        cached = self.db.execute(
            "SELECT payload FROM calls WHERE request_key = ? AND payload IS NOT NULL", (key,)
        ).fetchone()
        if cached:
            return json.loads(cached[0])["value"]
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            raise ValueError("OPENAI_API_KEY is required for uncached Responses API requests.")

        from openai import APIConnectionError, APIError, OpenAI

        if self.client is None:
            self.client = OpenAI(max_retries=0, timeout=180.0)
        for attempt in range(1, 4):
            try:
                response = self.client.responses.create(**request)
            except APIError as error:
                code = getattr(error, "status_code", None)
                transient = isinstance(error, APIConnectionError) or code in (408, 409, 429)
                transient = transient or (code is not None and code >= 500)
                self.record(key, stage, {
                    "requested_model": self.model, "attempt": attempt, "status": "api_error",
                    "http_status": code, "error_type": type(error).__name__,
                    "request_id": getattr(error, "request_id", None),
                })
                if transient and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise ValueError(f"Responses API {stage} failed ({type(error).__name__}, HTTP {code}).") from None

            usage = response.usage
            text = response.output_text
            refusal = any(
                part.type == "refusal"
                for item in response.output if item.type == "message" for part in item.content
            )
            reason = getattr(response.incomplete_details, "reason", None)
            metadata = {
                "requested_model": self.model, "model": response.model,
                "response_id": response.id, "attempt": attempt, "status": response.status,
                "incomplete_reason": reason, "refused": refusal,
                "usage": None if usage is None else {
                    "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                    "total_tokens": usage.total_tokens,
                    "cached_tokens": getattr(usage.input_tokens_details, "cached_tokens", 0),
                    "reasoning_tokens": getattr(usage.output_tokens_details, "reasoning_tokens", 0),
                },
            }
            if refusal or reason in ("content_filter", "max_output_tokens"):
                self.record(key, stage, metadata, {"value": None})
                return None
            if response.status == "completed" and text:
                try:
                    value = json.loads(text)
                except json.JSONDecodeError:
                    metadata["invalid_json"] = True
                else:
                    self.record(key, stage, metadata, {"value": value})
                    return value
            self.record(key, stage, metadata)
            if attempt < 3:
                time.sleep(2 ** attempt)
        raise ValueError(f"Responses API {stage} returned no usable structured response.")
