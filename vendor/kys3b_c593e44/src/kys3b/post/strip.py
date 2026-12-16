r"""STEP 1 -- strip model-artifact preambles from rewritten text, then RECOUNT.

Every rule here is ported verbatim from the 1.5B pipeline.  All are START-ANCHORED: the body
is never touched by `.replace()` or `.lstrip()`.  Which rule applies to which (setting, pass)
is exactly what the 1.5B scripts did:

  non-WRAP arms, pass 1   `WIKI_PREFIX` slice + `strip_instruction_leak`
                          (01_strip_prefix.py:111-113, 01_strip_prefix_diversity.py, _rewrite.py)
  non-WRAP arms, distill  `strip_distill_preamble`  -- the shared 120-char extended rule
                          (pp_io.strip_distill_preamble)
  WRAP arm, both passes   `strip_wrap_preamble`     -- the 300-char OPENERS/STRICT_META rule
                          (01_strip_prefix_wrap.py:104-133)

After stripping, `rewritten_tokens` is recounted with the llama-2 tokenizer
(add_special_tokens=False, no BOS).  Re-running finds nothing left to strip.

The 1.5B scripts stripped in place.  Here the raw production shard is NEVER modified: the
stripped copy is written to a separate directory (04_filtered/<setting>/stripped/<pass>/), so the
rewriting output stays the untouched record of what the model generated.  Only status==2 rows are
ever stripped; no row is dropped here, and an output that strips to '' stays a status==2 row
with 0 tokens (the 1.5B behaviour -- no new filters).
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..io import atomic_write_table

# --------------------------------------------------------------------------- non-WRAP pass 1
WIKI_PREFIX = "Here is a paraphrased version:\n\n"  # exact, case-sensitive, start-anchored
INSTRUCTION_LEAK_ANCHOR = "Important: Do not add any information, claims, or details that are not"


def strip_instruction_leak(text: str) -> tuple[str, bool]:
    """Remove a leaked rephrasing-instruction block from the START of `text`.

    Verbatim from pp_io.strip_instruction_leak.  If the whole document is the leak (no blank
    line), returns ('', True).
    """
    if text and text.startswith(INSTRUCTION_LEAK_ANCHOR):
        cut = text.find("\n\n")
        return (text[cut + 2 :], True) if cut >= 0 else ("", True)
    return text, False


def strip_wiki(text: str) -> tuple[str, bool]:
    did = False
    if text and text.startswith(WIKI_PREFIX):
        text = text[len(WIKI_PREFIX) :]
        did = True
    text, leak = strip_instruction_leak(text)
    return text, bool(did or leak)


# --------------------------------------------------------------------------- non-WRAP distill
DISTILL_MAX_PREAMBLE_CHARS = 120
DISTILL_PREAMBLE_WORDS = ("paraphras", "condensed", "rewrit", "summary", "version")
DISTILL_OPENERS = (
    "here is", "here's", "here are", "certainly", "sure", "below is",
    "of course", "the following is",
)


def strip_distill_preamble(text: str) -> tuple[str, bool]:
    """Verbatim from pp_io.strip_distill_preamble: first-paragraph rule, then first-line rule."""
    if not text:
        return text, False
    # (a) first-paragraph meta preamble
    cut = text.find("\n\n")
    if 0 <= cut <= DISTILL_MAX_PREAMBLE_CHARS:
        head = text[:cut].strip()
        low = head.lower()
        has_word = any(w in low for w in DISTILL_PREAMBLE_WORDS)
        if (
            (head.startswith(("###", "##", "**")) and has_word)
            or (low.startswith(DISTILL_OPENERS) and has_word)
            or (low.startswith("paraphrased") and head.endswith(":"))
        ):
            return text[cut + 2 :], True
    # (b) first-line meta preamble ending in ':'
    nl = text.find("\n")
    if 0 <= nl <= DISTILL_MAX_PREAMBLE_CHARS:
        head = text[:nl].strip()
        low = head.lower()
        has_word = any(w in low for w in DISTILL_PREAMBLE_WORDS)
        if (
            head.endswith(":")
            and has_word
            and (
                head.startswith(("###", "##", "**"))
                or low.startswith(DISTILL_OPENERS)
                or low.startswith("paraphrased")
            )
        ):
            return text[nl + 1 :].lstrip("\n"), True
    return text, False


# --------------------------------------------------------------------------- WRAP, both passes
WRAP_MAX_PREAMBLE_CHARS = 300
WRAP_OPENERS = (
    "Here is", "Here's", "Here are", "Below is", "Below are",
    "Sure, here", "Sure! Here", "Sure, here's", "Sure thing, here",
    "Certainly! Here", "Certainly, here", "Of course! Here", "Of course, here",
    "I have rewritten", "I've rewritten", "I have reworded", "I've reworded",
    "The following is", "This is the rewritten", "This is a rewritten",
    "Rewritten passage", "Rewritten version", "Rewritten text",
    "Here is a paraphrased", "Here's the rewritten", "Here is the rewritten",
)
WRAP_SIGNAL_WORDS = (
    "passage", "rewritten", "rewrite", "reworded", "rephrased", "paraphrase",
    "version", "simplified", "simpler", "plain language", "neutral", "factual",
    "summary", "question", "q&a", "style", "reading level", "young child", "requested",
)
# Deliberately STRONGER than SIGNAL_WORDS so genuine content headers
# ("### Frequently Asked Questions", "### Case Summary", "### Passage") survive.
WRAP_STRICT_META = (
    "paraphras", "rewritten", "rewrite", "reworded", "rephrased",
    "simple version", "simpler version", "simplified version", "plain language",
    "condensed version", "scholarly language", "young child version",
)


def strip_wrap_preamble(text: str) -> tuple[str, bool]:
    """Verbatim from 01_strip_prefix_wrap.py:104-133.

    The qa 'Q:' opening never matches either branch, and content headers without a
    STRICT_META phrase are left untouched.
    """
    if not text:
        return text, False
    nl = text.find("\n\n")
    if nl < 0 or nl > WRAP_MAX_PREAMBLE_CHARS:
        return text, False
    head = text[:nl]
    low = head.lower()
    # (a) sentence-opener preamble (case-sensitive opener + any signal word)
    if head.startswith(WRAP_OPENERS) and any(k in low for k in WRAP_SIGNAL_WORDS):
        return text[nl + 2 :], True
    # (b) markdown/bold header or a bare 'Paraphrased ...'/'Rewritten passage ...' label,
    #     gated on a STRICT_META phrase
    if (
        head.lstrip().startswith(("###", "##", "**"))
        or low.startswith("paraphrased")
        or low.startswith("rewritten passage")
    ) and any(s in low for s in WRAP_STRICT_META):
        return text[nl + 2 :], True
    return text, False  # opens with content -> leave untouched


# --------------------------------------------------------------------------- dispatch
def rule_for(setting: str, pass_name: str):
    """Which strip rule the 1.5B pipeline applied to this (setting, pass)."""
    if setting == "wrap-inspired":
        return strip_wrap_preamble
    return strip_wiki if pass_name == "p1" else strip_distill_preamble


def _rule_breakdown(rule, text: str) -> str | None:
    """Which part of a rule fired, for the report only (never changes what is stripped)."""
    if rule is strip_wiki:
        if text.startswith(WIKI_PREFIX):
            rest = text[len(WIKI_PREFIX) :]
            return "wiki_prefix+instruction_leak" if rest.startswith(INSTRUCTION_LEAK_ANCHOR) else "wiki_prefix"
        return "instruction_leak" if text.startswith(INSTRUCTION_LEAK_ANCHOR) else None
    return None


def strip_shard(src, dest, setting: str, pass_name: str, ltok) -> dict:
    """Strip + recount one RAW shard into `dest`, atomically.  `src` is never modified.

    Resumable: if `dest` already exists it is not rewritten; instead the rule is re-applied to the
    raw text and `dest` is checked against it row for row (doc_id, status, text, and token counts
    of unchanged rows), so a resumed run reports exactly what a fresh run would.
    """
    from pathlib import Path

    from ..io import check

    rule = rule_for(setting, pass_name)
    src, dest = Path(src), Path(dest)
    t = pq.read_table(src, use_threads=False)
    status = t.column("status").to_numpy(zero_copy_only=False)
    texts = t.column("rewritten").to_pylist()
    toks = t.column("rewritten_tokens").to_numpy(zero_copy_only=False).astype(np.int64).copy()

    s2 = np.flatnonzero(status == 2)
    changed, tok_before = [], 0
    new_texts = list(texts)
    parts: dict = {}
    empty_before = 0
    for j in s2.tolist():
        tok_before += int(toks[j])
        if not texts[j]:
            empty_before += 1
        s, did = rule(texts[j])
        if did:
            new_texts[j] = s
            changed.append(j)
            part = _rule_breakdown(rule, texts[j]) or rule.__name__
            parts[part] = parts.get(part, 0) + 1

    resumed = dest.exists()
    if resumed:
        d = pq.read_table(dest, use_threads=False)
        check(d.num_rows == t.num_rows, f"{dest}: {d.num_rows} rows != raw {t.num_rows}")
        check(d.column("doc_id").equals(t.column("doc_id")), f"{dest}: doc_id differs from raw")
        check(d.column("status").equals(t.column("status")), f"{dest}: status differs from raw")
        check(d.column("rewritten").to_pylist() == new_texts, f"{dest}: text != rule(raw)")
        dtoks = d.column("rewritten_tokens").to_numpy(zero_copy_only=False).astype(np.int64)
        keep = np.ones(t.num_rows, bool)
        keep[changed] = False
        check(bool(np.array_equal(dtoks[keep], toks[keep])), f"{dest}: unchanged-row tokens moved")
        toks = dtoks.copy()
    else:
        if changed:
            from ..tokens import count_batch

            recounted = count_batch(ltok, [new_texts[j] for j in changed])
            for j, nt in zip(changed, recounted):
                toks[j] = nt
        cols = {name: t.column(name) for name in t.schema.names}
        tt = t.schema.field("rewritten").type
        kt = t.schema.field("rewritten_tokens").type
        cols["rewritten"] = pa.array(new_texts, type=tt)
        cols["rewritten_tokens"] = pa.array(toks.astype(kt.to_pandas_dtype()), type=kt)
        atomic_write_table(pa.table(cols, schema=t.schema), dest)

    tok_after = int(toks[s2].sum()) if s2.size else 0
    empty_after = sum(1 for j in s2.tolist() if not new_texts[j])
    return dict(
        rows=int(t.num_rows),
        n_status0=int((status == 0).sum()),
        n_status1=int((status == 1).sum()),
        n_status2=int(s2.size),
        n_stripped=len(changed),
        stripped_by_rule=parts,
        n_empty_s2_before=int(empty_before),
        n_empty_s2_after=int(empty_after),
        tok_before_s2=int(tok_before),
        tok_after_s2=int(tok_after),
        tok_saved=int(tok_before - tok_after),
        train_tokens_s2=int(tok_after + s2.size),
        tok_status1_raw=int(toks[status == 1].sum()),
        resumed=bool(resumed),
    )
