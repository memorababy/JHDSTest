"""Text normalization, chunking, query tokenization, and safe FTS5 builders."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable

from .config import (
    MAX_SENTENCE_WORDS,
    MIN_SENTENCE_WORDS,
    SHORT_CHUNK_WORDS,
    WINDOW_OVERLAP_WORDS,
    WINDOW_WORDS,
)

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "had",
    "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "itself", "just", "me", "more", "most", "my", "myself", "no", "not", "now",
    "of", "on", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself",
})

_WORD_SPAN_RE = re.compile(r"\S+")
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_SENTENCE_END_RE = re.compile(r"(?:[.!?。！？]+(?:\s+|$)|\n+)")
_CLAUSE_END_RE = re.compile(r"(?:[,;:]\s+|\s+(?:and|but|while|because)\s+)", flags=re.IGNORECASE)


def content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash over the exact original text."""
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def normalize_search_text(text: str) -> str:
    """Return a lowercased, Unicode-normalized copy used solely for matching."""
    if not text:
        return ""
    # Replace null bytes or surrogates safely for SQLite FTS indexing
    cleaned = text.replace("\x00", " ")
    nfkd = unicodedata.normalize("NFKD", cleaned)
    stripped = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFKC", stripped).casefold()


def _word_spans(text: str, base_offset: int = 0) -> list[tuple[int, int]]:
    return [(base_offset + m.start(), base_offset + m.end()) for m in _WORD_SPAN_RE.finditer(text)]


def _window_spans(
    text: str,
    start: int,
    end: int,
    window_words: int = WINDOW_WORDS,
    overlap_words: int = WINDOW_OVERLAP_WORDS,
) -> list[tuple[int, int]]:
    sub = text[start:end]
    words = _word_spans(sub, base_offset=start)
    if not words:
        return []
    if len(words) <= window_words:
        return [(words[0][0], words[-1][1])]
    step = max(1, window_words - overlap_words)
    chunks: list[tuple[int, int]] = []
    idx = 0
    while idx < len(words):
        win = words[idx : idx + window_words]
        chunks.append((win[0][0], win[-1][1]))
        if idx + window_words >= len(words):
            break
        idx += step
    return chunks


_CLAUSE_PUNCT_OR_CONJ_RE = re.compile(
    r"(?:\s*,\s*(?:and|but|so)\s+|[,;:]\s+(?!focusing\b|including\b|using\b)|\s+(?=(?:and|but|while|so|although)\s+))",
    flags=re.IGNORECASE,
)


def _split_clauses_in_span(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a long (>18-word) sentence at clause boundaries without leaving dangling conjunctions or tiny openers."""
    sub = text[start:end]
    spans: list[tuple[int, int]] = []
    cursor = start
    for m in _CLAUSE_PUNCT_OR_CONJ_RE.finditer(sub):
        matched = m.group(0)
        matched_strip = matched.lstrip()
        if matched_strip and matched_strip[0] in ",;:":
            if re.match(r"^\s*,\s*(?:and|but|so)\s+$", matched, flags=re.IGNORECASE):
                seg_end = start + m.start()
            else:
                seg_end = start + m.end()
        else:
            seg_end = start + m.start()
        if seg_end <= cursor:
            continue
        seg = text[cursor:seg_end]
        seg_stripped = seg.strip()
        # Do not split right after a short 1-3 word opener or dialogue prefix ("Sam: Yeah,", "Not yet,")
        seg_words = _word_spans(seg_stripped)
        non_prefix_words = seg_words[1:] if (seg_words and seg_stripped.split()[0].endswith(":")) else seg_words
        if len(non_prefix_words) <= 2 or (len(seg_words) <= 3 and seg_stripped.endswith(",")):
            continue
        if seg_stripped:
            ltrim = len(seg) - len(seg.lstrip())
            rtrim = len(seg) - len(seg.rstrip())
            if cursor + ltrim < seg_end - rtrim:
                spans.append((cursor + ltrim, seg_end - rtrim))
        if matched_strip and matched_strip[0] not in ",;:":
            if re.match(r"^\s*(?:and|but|so)\s+$", matched, flags=re.IGNORECASE):
                cursor = start + m.end()
            else:
                cursor = start + m.start() + (len(matched) - len(matched.lstrip()))
        else:
            cursor = start + m.end()
    if cursor < end:
        tail = text[cursor:end]
        if tail.strip():
            ltrim = len(tail) - len(tail.lstrip())
            rtrim = len(tail) - len(tail.rstrip())
            if cursor + ltrim < end - rtrim:
                spans.append((cursor + ltrim, end - rtrim))
    return spans if len(spans) > 1 else [(start, end)]


def chunk_text(
    original_text: str,
    window_words: int = 24,
    overlap_words: int = 10,
    split_clauses: bool = True,
) -> list[tuple[int, int]]:
    """Split arbitrary text into focused sentence/clause chunks or overlapping word windows.

    Returns exact (start, end) character spans into `original_text` so
    `original_text[start:end]` recovers the exact substring.
    """
    if not original_text or not original_text.strip():
        return []

    total_words = _word_spans(original_text)
    if not total_words:
        return []
    if len(total_words) <= 18 and "\n" not in original_text.strip():
        sent_splits = [m.end() for m in _SENTENCE_END_RE.finditer(original_text)]
        if len(sent_splits) <= 1:
            return [(total_words[0][0], total_words[-1][1])]

    # Split into raw sentence spans using punctuation / newlines
    raw_spans: list[tuple[int, int]] = []
    cursor = 0
    for m in _SENTENCE_END_RE.finditer(original_text):
        seg_end = m.end()
        seg = original_text[cursor:seg_end]
        if seg.strip():
            ltrim = len(seg) - len(seg.lstrip())
            rtrim = len(seg) - len(seg.rstrip())
            s0, e0 = cursor + ltrim, seg_end - rtrim
            if split_clauses and len(_word_spans(original_text[s0:e0])) > 18:
                raw_spans.extend(_split_clauses_in_span(original_text, s0, e0))
            else:
                raw_spans.append((s0, e0))
        cursor = seg_end
    if cursor < len(original_text):
        tail = original_text[cursor:]
        if tail.strip():
            ltrim = len(tail) - len(tail.lstrip())
            rtrim = len(tail) - len(tail.rstrip())
            s0, e0 = cursor + ltrim, len(original_text) - rtrim
            if split_clauses and len(_word_spans(original_text[s0:e0])) > 18:
                raw_spans.extend(_split_clauses_in_span(original_text, s0, e0))
            else:
                raw_spans.append((s0, e0))

    if not raw_spans:
        return [(total_words[0][0], total_words[-1][1])]

    # Merge tiny adjacent segments (< MIN_SENTENCE_WORDS) and window overly long ones
    chunks: list[tuple[int, int]] = []
    pending_start: int | None = None
    pending_end: int | None = None
    pending_words = 0

    def flush_pending() -> None:
        nonlocal pending_start, pending_end, pending_words
        if pending_start is not None and pending_end is not None:
            chunks.append((pending_start, pending_end))
        pending_start = None
        pending_end = None
        pending_words = 0

    max_span = max(window_words, 26)
    _speaker_line_re = re.compile(r"^(?:\*\*)?[A-Z][A-Za-z0-9 _.\-()]{0,28}:\s*(?:\*\*)?\s*\S")
    for s_start, s_end in raw_spans:
        seg_txt = original_text[s_start:s_end]
        w_count = len(_word_spans(seg_txt))
        is_new_speaker_line = (
            pending_end is not None
            and "\n" in original_text[pending_end:s_start]
            and bool(_speaker_line_re.match(seg_txt))
        )
        if is_new_speaker_line:
            flush_pending()

        if w_count > max_span:
            flush_pending()
            chunks.extend(
                _window_spans(
                    original_text,
                    s_start,
                    s_end,
                    window_words=window_words,
                    overlap_words=overlap_words,
                )
            )
            continue

        same_line = pending_end is not None and "\n" not in original_text[pending_end:s_start]
        if pending_start is None:
            pending_start = s_start
            pending_end = s_end
            pending_words = w_count
        elif same_line and (
            pending_words < MIN_SENTENCE_WORDS
            or (pending_words + w_count <= 22 and w_count < MIN_SENTENCE_WORDS)
            or (_speaker_line_re.match(original_text[pending_start:pending_end]) and pending_words + w_count <= 24)
        ):
            pending_end = s_end
            pending_words += w_count
        elif (
            not same_line
            and not _speaker_line_re.match(original_text[pending_start:pending_end])
            and (
                pending_words < MIN_SENTENCE_WORDS
                or (pending_words + w_count <= 18 and w_count < MIN_SENTENCE_WORDS)
            )
        ):
            pending_end = s_end
            pending_words += w_count
        else:
            flush_pending()
            pending_start = s_start
            pending_end = s_end
            pending_words = w_count

    flush_pending()

    # Merge tiny (<5-word) trailing orphan fragments into the previous chunk when safe
    if len(chunks) >= 2:
        merged: list[tuple[int, int]] = []
        for c_start, c_end in chunks:
            w_cnt = len(_word_spans(original_text[c_start:c_end]))
            if (
                merged
                and w_cnt < 5
                and "\n" not in original_text[merged[-1][1] : c_start]
                and (len(_word_spans(original_text[merged[-1][0] : c_end])) <= 32)
            ):
                merged[-1] = (merged[-1][0], c_end)
            else:
                merged.append((c_start, c_end))
        chunks = merged

    return chunks


def split_query_chunks(text: str) -> list[str]:
    """Split long query text into chunk strings for multi-chunk vector search."""
    spans = chunk_text(
        text,
        window_words=WINDOW_WORDS,
        overlap_words=WINDOW_OVERLAP_WORDS,
        split_clauses=False,
    )
    if not spans:
        stripped = text.strip()
        return [stripped] if stripped else []
    return [text[s:e] for s, e in spans]


def tokenize_words(search_text: str) -> list[str]:
    """Extract normalized alphanumeric/unicode word tokens."""
    return [m.group(0) for m in _TOKEN_RE.finditer(search_text)]


def content_tokens(search_text: str) -> list[str]:
    """Return meaningful tokens (preferring non-stopwords when present)."""
    tokens = tokenize_words(search_text)
    if not tokens:
        return []
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) >= 2]
    return filtered if filtered else tokens


def _fts_quote(token: str) -> str:
    return '"' + token.replace('"', '""') + '"'


def build_fts_word_query(search_text: str, max_terms: int = 18) -> str | None:
    """Build a crash-proof FTS5 OR query string over normalized word tokens."""
    tokens = content_tokens(search_text)
    if not tokens:
        return None
    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            unique.append(_fts_quote(tok))
            if len(unique) >= max_terms:
                break
    return " OR ".join(unique) if unique else None


def build_fts_trigram_query(search_text: str, max_terms: int = 16) -> str | None:
    """Build a fast FTS5 trigram OR query using whole tokens >= 3 chars for substring/partial matching."""
    tokens = content_tokens(search_text)
    if not tokens:
        tokens = tokenize_words(search_text)
    terms: list[str] = []
    seen: set[str] = set()
    for tok in sorted(tokens, key=len, reverse=True):
        if len(tok) >= 3 and tok not in seen:
            seen.add(tok)
            terms.append(_fts_quote(tok))
            if len(terms) >= max_terms:
                break
    return " OR ".join(terms) if terms else None


def build_fts_typo_trigram_query(search_text: str, max_trigrams: int = 14) -> str | None:
    """Fallback 3-char sliding trigram OR query for misspelled words when exact tokens miss."""
    tokens = content_tokens(search_text)
    if not tokens:
        tokens = tokenize_words(search_text)
    trigrams: list[str] = []
    seen: set[str] = set()
    for tok in sorted(tokens, key=len, reverse=True):
        if len(tok) < 4:
            continue
        grams = [tok[i : i + 3] for i in range(len(tok) - 2)]
        for g in grams:
            if g not in seen:
                seen.add(g)
                trigrams.append(_fts_quote(g))
                if len(trigrams) >= max_trigrams:
                    return " OR ".join(trigrams)
    return " OR ".join(trigrams) if trigrams else None


def extract_query_ngrams(search_text: str, max_n: int = 4) -> list[str]:
    """Extract 1..max_n word n-grams for exact entity/alias lookup."""
    tokens = tokenize_words(search_text)
    if not tokens:
        return []
    ngrams: list[str] = []
    seen: set[str] = set()
    limit = min(len(tokens), 64)
    for n in range(1, min(max_n, limit) + 1):
        for i in range(limit - n + 1):
            gram = " ".join(tokens[i : i + n])
            if gram not in seen:
                seen.add(gram)
                ngrams.append(gram)
    return ngrams


def compute_context_signature(search_text: str, peer_names: Iterable[str]) -> str:
    """Compute a compact context signature to prevent merging distinct homonyms."""
    peers = sorted({normalize_search_text(p) for p in peer_names if p.strip()})
    toks = [t for t in content_tokens(search_text) if len(t) >= 4][:6]
    parts = peers[:4] + toks[:4]
    if not parts:
        return ""
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


BAD_ENTITY_WORDS = STOPWORDS | frozenset({
    "also", "last", "next", "first", "second", "third", "every", "each", "many",
    "several", "another", "other", "such", "even", "only", "very", "really",
    "actually", "basically", "honestly", "seriously", "anyway", "finally",
    "recently", "suddenly", "meanwhile", "later", "soon", "still", "always",
    "never", "sometimes", "usually", "currently", "previously", "originally",
    "earlier", "mostly", "yes", "yeah", "yep", "nope", "nah", "wow", "whoa", "awesome", "nice",
    "cool", "crazy", "barely", "literally", "wait", "pretty", "sounds",
    "okay", "ok", "hey", "hello", "hi", "well", "btw", "fyi", "please",
    "thanks", "thank", "maybe", "perhaps",
    "reminder", "note", "notes", "update", "summary", "profile", "info",
    "information", "details", "overview", "background", "bio", "record",
    "entry", "data", "text", "stored", "memory", "memories", "fact", "facts",
    "thing", "things", "stuff", "item", "items", "lot", "lots", "bit",
    "old", "new", "good", "bad", "big", "small", "huge", "large", "little",
    "long", "short", "high", "low", "final", "basic", "weighted", "creative",
    "street", "avenue", "road", "lane", "drive", "boulevard", "way",
    "today", "yesterday", "tomorrow", "weekend", "evening", "morning",
    "afternoon", "night", "day", "days", "week", "weeks", "month", "months",
    "year", "years", "season", "time", "times", "one", "two", "three", "four",
    "five", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
})

_LEADING_POSSESSIVE_ARTICLE_RE = re.compile(
    r"^(?:my|your|his|her|our|their|its|the|a|an|this|that|these|those)\s+",
    flags=re.IGNORECASE,
)


_LEADING_BAD_ENTITY_WORDS = STOPWORDS | frozenset({
    "remember", "forget", "recall", "last", "next", "every", "each", "another",
})


def is_valid_entity_name(name: str, source_text_norm: str | None = None) -> bool:
    """Validate that an extracted entity is a genuine meaningful entity, never a stopword/filler."""
    cleaned = name.strip(" \t\r\n.,;:!?\"()[]{}")
    if not cleaned or len(cleaned) < 2 or len(cleaned) > 80:
        return False
    if cleaned.endswith(("'s", "’s", "'", "’")):
        return False
    norm = normalize_search_text(cleaned).strip()
    if not norm or len(norm) < 2:
        return False
    if norm.isdigit():
        return False
    if norm in BAD_ENTITY_WORDS or norm in {"remember", "forget", "recall", "team", "stint"}:
        return False
    if _LEADING_POSSESSIVE_ARTICLE_RE.match(norm):
        return False
    parts = norm.split()
    if len(parts) >= 2 and parts[0] in _LEADING_BAD_ENTITY_WORDS:
        return False
    if all(p in BAD_ENTITY_WORDS for p in parts):
        return False
    if source_text_norm is not None:
        if not re.search(rf"(?<!\w){re.escape(norm)}(?!\w)", source_text_norm):
            return False
    return True

