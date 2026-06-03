"""Phase 3 tests: opt-in result-size guard.

Run:  uv run python tests/result_guard_test.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"ok  {name}")
    else:
        FAIL += 1
        print(f"FAIL {name} :: {detail}")


def _reload():
    """result_guard reads env at call-time, so a fresh import isn't required, but
    we import lazily so env set in main() is honoured."""
    from toolrag import result_guard
    return result_guard


def text_result(s: str) -> dict:
    return {"content": [{"type": "text", "text": s}], "structuredContent": None,
            "isError": False}


def test_off_is_noop() -> None:
    rg = _reload()
    res = text_result("x" * 100000)
    out, m = rg.guard_result(res, "srv/tool", max_tokens=0)
    check("off_returns_same_object", out is res)
    check("off_no_toolrag", "_toolrag" not in out)
    check("off_records_orig_tokens", m["result_tokens_est"] > 0)


def test_small_passthrough() -> None:
    rg = _reload()
    out, m = rg.guard_result(text_result("hello world"), "srv/tool", max_tokens=500)
    # fast path: small result returned untouched (no _toolrag, no copy)
    check("small_no_toolrag", "_toolrag" not in out, str(out.get("_toolrag")))
    check("small_not_truncated_metric", m["result_truncated"] is False, str(m))
    check("small_text_intact", out["content"][0]["text"] == "hello world")
    check("small_returned_tokens_set", "result_returned_tokens_est" in m)


def test_strip_base64_always() -> None:
    rg = _reload()
    big_b64 = "A" * 5000
    res = {"content": [{"type": "image", "data": big_b64, "mimeType": "image/png"}],
           "isError": False}
    out, m = rg.guard_result(res, "srv/tool", max_tokens=100000)  # huge budget
    block = out["content"][0]
    check("media_data_stripped", block.get("data") is None, str(block)[:120])
    check("media_descriptor_added", "_toolrag_omitted" in block)
    check("media_bytes_est", block["_toolrag_omitted"]["bytes_est"] > 0)
    check("strip_counts_in_metrics", m.get("result_stripped_media") == 1)


def test_large_text_truncates_and_spills(tmp: Path) -> None:
    os.environ["TOOLRAG_RESULT_DIR"] = str(tmp)
    os.environ["TOOLRAG_RESULT_SPILL"] = "1"
    rg = _reload()
    head, tail = "HEAD_MARKER ", " TAIL_MARKER"
    body = head + ("z" * 40000) + tail
    out, m = rg.guard_result(text_result(body), "srv/big", max_tokens=200)
    meta = out["_toolrag"]
    check("large_truncated", meta["truncated"] is True, str(meta))
    check("large_spilled", meta["spilled"] is True, str(meta))
    check("large_retrievable", meta["retrievable"] is True)
    txt = out["content"][0]["text"]
    check("headtail_keeps_head", "HEAD_MARKER" in txt, txt[:60])
    check("headtail_keeps_tail", "TAIL_MARKER" in txt, txt[-60:])
    check("returned_smaller_than_orig",
          m["result_returned_tokens_est"] < m["result_tokens_est"])
    # spill file exists, is 0600, and holds the FULL original. The model view
    # exposes only the opaque spill_id; the filesystem path is server-side metrics.
    check("meta_has_spill_id_not_path", "spill_id" in meta and "spill_path" not in meta,
          str(meta))
    check("metrics_carry_spill_path", m.get("result_spill_path") is not None, str(m))
    sp = Path(m["result_spill_path"])
    check("spill_file_exists", sp.exists())
    mode = oct(sp.stat().st_mode & 0o777)
    check("spill_file_0600", mode == "0o600", mode)
    saved = json.loads(sp.read_text())
    check("spill_has_full_body", saved["result"]["content"][0]["text"] == body)


def test_structured_preview(tmp: Path) -> None:
    os.environ["TOOLRAG_RESULT_DIR"] = str(tmp)
    rg = _reload()
    big = {"rows": [{"id": i, "v": "x" * 50} for i in range(2000)]}
    res = {"content": [{"type": "text", "text": "ok"}],
           "structuredContent": big, "isError": False}
    out, m = rg.guard_result(res, "srv/struct", max_tokens=300)
    sc = out["structuredContent"]
    check("structured_previewed", isinstance(sc, dict) and "rows" in sc, str(sc)[:80])
    # the preview keeps shape but not 2000 full rows
    check("structured_preview_shrinks",
          m["result_returned_tokens_est"] < m["result_tokens_est"])


def test_spill_disabled_honest(tmp: Path) -> None:
    os.environ["TOOLRAG_RESULT_DIR"] = str(tmp)
    os.environ["TOOLRAG_RESULT_SPILL"] = "0"
    rg = _reload()
    out, m = rg.guard_result(text_result("q" * 40000), "srv/x", max_tokens=150)
    meta = out["_toolrag"]
    check("nospill_truncated", meta["truncated"] is True)
    check("nospill_not_retrievable", meta["retrievable"] is False, str(meta))
    check("nospill_note_warns", "NOT retrievable" in meta.get("note", ""), meta.get("note"))
    os.environ["TOOLRAG_RESULT_SPILL"] = "1"


def test_read_result_roundtrip(tmp: Path) -> None:
    """Closes the CCR loop: spill a big result, then retrieve it (full + by path)."""
    os.environ["TOOLRAG_RESULT_DIR"] = str(tmp)
    os.environ["TOOLRAG_RESULT_SPILL"] = "1"
    os.environ["TOOLRAG_MAX_RESULT_TOKENS"] = "200"
    rg = _reload()
    body = "NEEDLE " + ("z" * 40000)
    res = {"content": [{"type": "text", "text": body}],
           "structuredContent": {"rows": [{"name": "alice"}, {"name": "bob"}]},
           "isError": False}
    out, m = rg.guard_result(res, "srv/fetch", max_tokens=200)
    sid = out["_toolrag"]["spill_id"]

    # guard_retrievable reflects config
    check("guard_retrievable_true", rg.guard_retrievable() is True)

    # full retrieve returns the ORIGINAL verbatim (not the truncated view)
    full = rg.read_result(sid)
    check("read_full_no_error", "error" not in full, str(full)[:120])
    check("read_full_fqn", full.get("fqn") == "srv/fetch")
    check("read_full_verbatim", full["result"]["content"][0]["text"] == body)
    check("read_full_lossless",
          len(full["result"]["content"][0]["text"]) == len(body))

    # path slice fetches just the field, no flooding
    sl = rg.read_result(sid, ["structuredContent", "rows", 1, "name"])
    check("read_path_value", sl.get("value") == "bob", str(sl))
    check("read_path_echoes", sl.get("path") == ["structuredContent", "rows", 1, "name"])
    check("read_path_no_result_blob", "result" not in sl)
    os.environ.pop("TOOLRAG_MAX_RESULT_TOKENS", None)


def test_read_result_errors(tmp: Path) -> None:
    os.environ["TOOLRAG_RESULT_DIR"] = str(tmp)
    os.environ["TOOLRAG_RESULT_SPILL"] = "1"
    rg = _reload()
    res = {"content": [{"type": "text", "text": "Q" * 40000}],
           "structuredContent": {"a": {"b": [10, 20]}}, "isError": False}
    out, _ = rg.guard_result(res, "srv/e", max_tokens=200)
    sid = out["_toolrag"]["spill_id"]

    # bad id (path traversal / wrong charset / over length) — never hits the fs
    for bad in ["../etc/passwd", "AB12", "", "g" * 4, "a" * 33, "a/b", "dead beef"]:
        r = rg.read_result(bad)
        check(f"bad_id::{bad or 'empty'}", r.get("error") == "bad_id", str(r))

    # well-formed but non-existent ids (incl. 17 hex > the 16-char spill width)
    # are NOT bad_id — they are honestly not_found.
    nf17 = rg.read_result("1234567890abcdef0")
    check("wellformed_long_is_not_found", nf17.get("error") == "not_found", str(nf17))

    # not_found: well-formed id that was never spilled
    nf = rg.read_result("deadbeef")
    check("not_found_error", nf.get("error") == "not_found", str(nf))
    check("not_found_has_id", nf.get("id") == "deadbeef")
    check("not_found_message", "expired" in nf.get("message", "") or
          "never spilled" in nf.get("message", ""), str(nf))

    # bad_path variants
    bp_key = rg.read_result(sid, ["structuredContent", "nope"])
    check("bad_path_key", bp_key.get("error") == "bad_path", str(bp_key))
    check("bad_path_lists_available", "available" in bp_key, str(bp_key))
    bp_oor = rg.read_result(sid, ["structuredContent", "a", "b", 5])
    check("bad_path_out_of_range", bp_oor.get("error") == "bad_path" and
          bp_oor.get("reason") == "index out of range", str(bp_oor))
    bp_neg = rg.read_result(sid, ["structuredContent", "a", "b", -1])
    check("bad_path_negative", bp_neg.get("reason") == "negative index not allowed",
          str(bp_neg))
    bp_type = rg.read_result(sid, ["structuredContent", 0])
    check("bad_path_int_into_dict", bp_type.get("error") == "bad_path" and
          "non-list" in bp_type.get("reason", ""), str(bp_type))
    bp_bool = rg.read_result(sid, [True])
    check("bad_path_bool_rejected", bp_bool.get("error") == "bad_path", str(bp_bool))


def test_read_result_security(tmp: Path) -> None:
    """A symlink planted in the cache dir must NOT be followed (O_NOFOLLOW)."""
    os.environ["TOOLRAG_RESULT_DIR"] = str(tmp)
    rg = _reload()
    secret = tmp / "secret.txt"
    secret.write_text("TOP SECRET")
    link = tmp / "feedface.json"
    try:
        os.symlink(secret, link)
    except OSError:
        check("symlink_setup", True, "symlink unsupported — skipped")
        return
    r = rg.read_result("feedface")
    check("symlink_not_followed", r.get("error") == "not_found", str(r))
    check("symlink_no_leak", "SECRET" not in json.dumps(r))


def test_gateway_get_result_conditional(tmp: Path) -> None:
    """The 4th meta-tool is registered ONLY when the guard can spill, and when
    present it round-trips a spilled result end-to-end through the tool fn."""
    import asyncio
    import time as _t

    from toolrag import gateway as G
    from toolrag.canonical import CanonicalTool
    from toolrag.index import ToolIndex

    sc = {"type": "object", "properties": {"q": {"type": "string"}}}
    idx = ToolIndex([CanonicalTool("srv", "x", "d", sc)])

    def _build():
        G._STATE = G.IndexState(index=idx, specs={"srv": None}, fingerprints={},
                                meta_tokens=0, built_at=_t.time(), generation=1)
        return G.build_server()

    # guard OFF -> tool absent (no dead schema tax)
    os.environ["TOOLRAG_MAX_RESULT_TOKENS"] = "0"
    try:
        mcp = _build()
        check("gw get_result absent when guard off",
              "get_result" not in mcp._tool_manager._tools)
    finally:
        G._STATE = None

    # guard ON + spill -> tool present and works
    os.environ["TOOLRAG_RESULT_DIR"] = str(tmp)
    os.environ["TOOLRAG_RESULT_SPILL"] = "1"
    os.environ["TOOLRAG_MAX_RESULT_TOKENS"] = "200"
    rg = _reload()
    out, _ = rg.guard_result(text_result("MARK " + "z" * 40000), "srv/x", max_tokens=200)
    sid = out["_toolrag"]["spill_id"]
    try:
        mcp = _build()
        check("gw get_result present when guard on",
              "get_result" in mcp._tool_manager._tools)
        fn = mcp._tool_manager._tools["get_result"].fn

        async def _run() -> None:
            r = await fn(sid)
            check("gw get_result full ok", "error" not in r and
                  r["result"]["content"][0]["text"].startswith("MARK"), str(r)[:120])
            r2 = await fn("deadbeef")
            check("gw get_result not_found", r2.get("error") == "not_found", str(r2))
            r3 = await fn(sid, ["content", 0, "type"])
            check("gw get_result path slice", r3.get("value") == "text", str(r3))

        asyncio.run(_run())
    finally:
        G._STATE = None
        os.environ.pop("TOOLRAG_MAX_RESULT_TOKENS", None)


def main() -> int:
    test_off_is_noop()
    test_small_passthrough()
    test_strip_base64_always()
    with tempfile.TemporaryDirectory() as d:
        test_large_text_truncates_and_spills(Path(d))
        test_structured_preview(Path(d))
        test_spill_disabled_honest(Path(d))
        test_read_result_roundtrip(Path(d))
        test_read_result_errors(Path(d))
        test_read_result_security(Path(d))
        test_gateway_get_result_conditional(Path(d))
    print()
    if FAIL:
        print(f"{FAIL} FAILED, {PASS} passed")
        return 1
    print(f"ALL RESULT-GUARD TESTS PASSED ({PASS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
