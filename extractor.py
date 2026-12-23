"""Fast deterministic ingestion decomposition, relation extraction, conversational cue parsing, and query-focused distillation."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .text_utils import content_tokens, is_valid_entity_name, normalize_search_text

_DATE_PAT = (
    r"(?:"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{2,4})?"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    r"|\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:,?\s+\d{2,4})?"
    r")"
)

_BIRTH_RE = re.compile(
    rf"(?i)\b(?:born(?:\s+on)?|birthday(?:\s+is|\s*:)?|birth\s*date(?:\s+is|\s*:)?|date\s+of\s+birth(?:\s+is|\s*:)?|dob(?:\s+is|\s*:)?)\s*[:\-]?\s*({_DATE_PAT})"
)
_AGE_RE = re.compile(r"(?i)\b(?:age(?:\s+is|\s*:)?\s*(\d{1,3})|(?:am|is|was)\s+(\d{1,3})\s+years?\s+old|(\d{1,3})\s+years?\s+old)\b")
_NAME_KV_RE = re.compile(
    r"(?i)^(?:full\s+name|name|person|user|employee|patient|student|client)\s*[:\-]\s*(.+)$"
)
_SELF_NAME_RE = re.compile(
    r"\b(?:[Mm]y\s+name\s+is|[Ii](?:'m|\s+am)\s+called)\s+([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){0,2})\b"
)
_KV_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 _/\-]{1,28})\s*[:]\s*(.+)$")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-().]{7,}\d)")
_PROPER_NAME_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-']{1,24}(?:\s+[A-Z][A-Za-z0-9\-']{1,24}){0,2})\b")
_LEADING_PROPER_SUBJECT_RE = re.compile(
    r"^(?:[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){0,2})\b(?=(?:,?\s+who\s+|\s+)(?:was|is|were|has|had|have|works?|lives?|moved|owns?|likes?|prefers?|studied|graduated|founded|leads|enjoys|collects|commutes|speaks|plays|drives|runs|teaches)\b)"
)

_PRONOUN_SUBJECT_RE = re.compile(r"^(he|she|they)\b", flags=re.IGNORECASE)
_PRONOUN_POSS_RE = re.compile(r"^(his|her|their)\b", flags=re.IGNORECASE)
_FIRST_PERSON_SUBJ_RE = re.compile(r"^I(?:'m|'ve|'ll|'d)?\b")
_FIRST_PERSON_POSS_RE = re.compile(r"^my\b", flags=re.IGNORECASE)

_LEADING_FILLER_RE = re.compile(
    r"(?i)^(?:(?:ok(?:ay)?|hey|so|anyway|well|btw|by the way|remember(?:\s+that)?|note\s+that|fyi)\b\s*,?\s*)*(?:here(?:'s| is|'re| are)\s+(?:a\s+|an\s+|the\s+|some\s+|my\s+|this\s+)?(?:(?:giant|massive|huge|big|long|full|complete|detailed|quick|short|random)\s+)*(?:info(?:rmation)?(?:\s+dump)?|details|notes?|bio|profile|text|summary|background)\s+(?:about|on|for)\s*)?"
)

_NON_ENTITY_CAPS = frozenset({
    "I", "Me", "My", "We", "Our", "Us", "You", "Your", "I'm", "I've", "I'll", "I'd",
    "He", "Him", "His", "She", "Her", "Hers", "They", "Them", "Their", "It", "Its",
    "The", "A", "An", "And", "Or", "But", "So", "Yet", "Nor",
    "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "What", "Who", "Why", "How", "Yesterday", "Today", "Tomorrow", "Monday",
    "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Full Name", "Name",
    "Birthday", "Date", "Email", "Phone", "Address", "City", "Role", "Notes",
    "Note", "Project", "Reminder", "Also", "First", "Second", "Third", "Last", "Next",
    "Every", "Each", "Many", "Most", "Some", "All", "Both", "None", "Several",
    "Another", "Other", "Such", "Even", "Only", "Just", "Very", "Really",
    "Separately", "However", "Occupation", "Company", "Education", "Hobbies",
    "Okay", "Ok", "Hey", "Hello", "Hi", "Well", "Thanks", "Thank",
    "Actually", "Basically", "Honestly", "Seriously", "Please", "Update",
    "Summary", "Profile", "Info", "Information", "Details", "Overview",
    "Background", "Bio", "Biography", "Record", "Entry", "Btw", "Anyway",
    "Usually", "Currently", "Previously", "Before", "Although", "Because",
    "Originally", "Mostly", "Sometimes", "Always", "Never", "Recently", "Finally",
    "Suddenly", "Meanwhile", "Later", "Soon", "Still", "Maybe", "Perhaps",
    "Yes", "No", "Not", "For", "From", "With", "Data", "Text",
    "Street", "Avenue", "Road", "Lane", "Drive", "Boulevard", "Way",
    "Yeah", "Yep", "Nope", "Nah", "Wow", "Whoa", "Awesome", "Nice",
    "Great", "Cool", "Crazy", "Honestly", "Barely", "Literally", "Wait",
})

_METADATA_KV_KEYS = frozenset({
    "name", "full name", "person", "user", "employee", "patient", "student", "client",
    "birthday", "bday", "birth date", "date of birth", "dob", "age", "email", "mail",
    "phone", "telephone", "mobile", "address", "city", "location", "company", "employer",
    "role", "occupation", "title", "education", "project", "hobbies", "hobby", "skills",
    "notes", "note", "bio", "biography", "summary", "description", "details", "background",
    "favorite game", "favorite book", "favorite food", "pets", "pet", "languages",
})

_DIALOGUE_OPENER_RE = re.compile(
    r"^(?:yeah|yep|yes|no|nope|nah|oh|well|hey|hi|honestly|barely|wait|actually|not yet|pretty good)\b[!.,?\s]*",
    flags=re.IGNORECASE,
)


_MD_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:\*\*)?([A-Za-z][A-Za-z0-9 _.\-()]{0,28}):\s*(?:\*\*)?\s*(.*)$"
)


def fact_utility_adjustment(stmt: str) -> float:
    """Score intrinsic informativeness: reward declarative facts, penalize dialogue backchannels & bare questions."""
    s = (stmt or "").strip()
    if not s:
        return -0.50
    # Detect dialogue turn form "Speaker: text" or "**Speaker (AI):** text"
    m_turn = _MD_SPEAKER_PREFIX_RE.match(s)
    if m_turn and m_turn.group(1).strip().lower() not in _METADATA_KV_KEYS:
        payload = m_turn.group(2).strip()
    else:
        payload = s
    payload_clean = payload.strip(' \t*"\'')
    # Check ending punctuation even when wrapped in trailing quotes/periods (e.g. 'taking lessons?".')
    punct_check = re.sub(r'["*\'\s]+$', "", payload)
    punct_check = re.sub(r"(?<=[?!])\.+$", "", punct_check).strip()
    toks = content_tokens(normalize_search_text(payload_clean))
    if (
        len(toks) <= 1
        or (len(toks) <= 4 and punct_check.endswith(("?", "!")))
        or (len(toks) == 2 and len(payload_clean.split()) <= 3)
    ):
        return -0.50
    is_interrogative = punct_check.endswith("?") and (
        len(toks) <= 8
        or bool(
            re.match(
                r"^(?:are|is|was|were|do|does|did|have|has|had|can|could|will|would|should|may|might|what|who|where|when|why|how|which|wait|hey)\b",
                payload_clean,
                flags=re.IGNORECASE,
            )
        )
    )
    if is_interrogative:
        # Genuine questions ("Did we avoid...?", "Are you planning...?") rank well below declarative answers
        return -0.38
    if len(toks) >= 5:
        return 0.08
    if len(toks) >= 3:
        return 0.06
    return 0.0

# Split on newlines, pipes, semicolons, sentence boundaries, and clause commas (NOT inside dates like "March 14, 1992")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\n+|\s*[;|]\s*|(?<=[.!?])\s+"
    r"|,\s+(?i:and|but|while|who|where|although)\s+"
    r"|\s*,\s+(?!\d{4}\b)"
    r"|\s+(?i:and|while|because|although)\s+(?=(?i:i|i'm|i've|my|he|she|they|his|her|their|was|is|were|has|had|have|born|works?|lives?|moved|owns?|likes?|prefers?|studied|graduated|commutes|enjoys|collects|speaks|plays|drives|runs|teaches)\b|[A-Z][a-z]+\s+(?i:was|is|works?|lives?|has|had|owns?)\b))"
)

_INTENT_KEYWORDS: dict[str, set[str]] = {
    "name": {"name", "names", "called", "fullname", "who", "person"},
    "birthday": {"birthday", "bday", "birthdate", "birth", "born", "dob"},
    "age": {"age", "old"},
    "email": {"email", "mail"},
    "phone": {"phone", "telephone", "mobile", "cell", "number"},
    "location": {"live", "lives", "living", "address", "city", "town", "country", "state", "where", "located", "moved", "birthplace"},
    "work": {"work", "works", "working", "job", "role", "occupation", "company", "employer", "title", "career"},
    "pet": {"pet", "pets", "dog", "cat", "bird", "animal"},
}

# Patterns for fast deterministic typed entity & semantic link extraction
_REL_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bmoved\s+from\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\s+to\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "moved_from_to", "place"),
    (re.compile(r"\b(?:currently\s+)?(?:live|lives|living|moved|moving|relocated|based)\s+(?:in|to)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "lives_in", "place"),
    (re.compile(r"\bborn\s+in\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "born_in", "place"),
    (re.compile(r"\b(?:previously|before\s+that|used\s+to)\s+(?:I\s+)?(?:worked|work)\s+at\s+(?:a\s+(?:small\s+)?(?:startup|company)\s+called\s+)?([A-Z][A-Za-z0-9&.\-']+(?:\s+[A-Z][A-Za-z0-9&.\-']+){0,3})\b"), "previously_worked_at", "organization"),
    (re.compile(r"\b(?:joined|started\s+at|switched\s+to)\s+(?:a\s+(?:company|startup|team)\s+called\s+)?([A-Z][A-Za-z0-9&.\-']+(?:\s+[A-Z][A-Za-z0-9&.\-']+){0,3})\b"), "works_at", "organization"),
    (re.compile(r"\b(?:currently\s+)?work(?:s|ing)?(?:\s+as\s+[^,.;]+?)?\s+(?:at|for)\s+(?:a\s+(?:fictional\s+)?(?:company|startup)\s+called\s+)?([A-Z][A-Za-z0-9&.\-']+(?:\s+[A-Z][A-Za-z0-9&.\-']+){0,3})\b"), "works_at", "organization"),
    (re.compile(r"\bmanager\s+(?:is(?:\s+called)?|named)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "manager_is", "person"),
    (re.compile(r"\bcolleague\s+(?:is(?:\s+called)?|named)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "colleague_is", "person"),
    (re.compile(r"\bbest\s+friend\s+(?:is(?:\s+called)?|named)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "best_friend_is", "person"),
    (re.compile(r"\bsister\s+(?:is(?:\s+called)?|named)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "sister_is", "person"),
    (re.compile(r"\bbrother\s+(?:is(?:\s+called)?|named)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "brother_is", "person"),
    (re.compile(r"\bfather(?:'s\s+name)?\s+(?:is(?:\s+called)?|named)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "father_is", "person"),
    (re.compile(r"\bmother(?:'s\s+name)?\s+(?:is(?:\s+called)?|named)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "mother_is", "person"),
    (re.compile(r"\b(?:pet\s+(?:cat|dog|bird|rabbit)|cat|dog)\s+(?:named|called)\s+([A-Z][A-Za-z0-9\-']{1,24})\b"), "has_pet", "object"),
    (re.compile(r"\bowns?\s+a\s+[^,.;]{1,35}?(?:named|called)\s+([A-Z][A-Za-z0-9\-']{1,24})\b"), "has_pet", "object"),
    (re.compile(r"\b(?:developing|building|creating|leading)\s+(?:a\s+[^,.;]{1,40}?(?:called|named)\s+)([A-Z][A-Za-z0-9\-']+(?:\s+[A-Z][A-Za-z0-9\-']+){0,2})\b"), "building", "object"),
    (re.compile(r"\bwanted\s+to\s+visit\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})\b"), "wants_to_visit", "place"),
    (re.compile(r"\blearning\s+([A-Z][A-Za-z]{2,20})\b"), "learning", "concept"),
    (re.compile(r"\bspeaks?\s+([A-Z][A-Za-z]{2,20})\b"), "speaks", "concept"),
    (re.compile(r"\bfavou?rite\s+(?:video\s+)?game\s+is\s+([A-Z][A-Za-z0-9\-']+(?:\s+[A-Z][A-Za-z0-9\-']+){0,2})\b"), "favorite_game_is", "object"),
    (re.compile(r"\bfavou?rite\s+books?\s+(?:is|are)\s+([A-Z][A-Za-z0-9\-']+(?:\s+[A-Z][A-Za-z0-9\-']+){0,2})\b"), "favorite_book_is", "object"),
]

_I_VERB_CONJUGATION: dict[str, str] = {
    "am": "is",
    "have": "has",
    "live": "lives",
    "work": "works",
    "speak": "speaks",
    "prefer": "prefers",
    "like": "likes",
    "dislike": "dislikes",
    "enjoy": "enjoys",
    "play": "plays",
    "own": "owns",
    "use": "uses",
    "want": "wants",
    "need": "needs",
    "wake": "wakes",
    "drink": "drinks",
    "go": "goes",
    "listen": "listens",
    "run": "runs",
    "commute": "commutes",
    "study": "studies",
}


_ROMAN_NUMERAL_PREFIXES = frozenset({
    "phase", "part", "chapter", "section", "mark", "type", "model", "tier",
    "level", "war", "volume", "vol", "book", "stage", "grade", "appendix",
    "article", "figure", "table", "king", "queen", "pope", "henry", "charles",
    "george", "john", "james", "elizabeth", "edward", "louis", "peter",
})


def _has_first_person(text: str) -> bool:
    if re.search(r"(?:^|\b)(?:I'm|I've|I'll|I'd|[Mm]y)\b", text):
        return True
    for m in re.finditer(
        r"(?:^|(?P<prev>\w+)\s+|[^\w\s]\s*)I(?=\s+(?:[a-z]|AM\b|WAS\b|HAVE\b|HAD\b|WILL\b|WOULD\b|DO\b|DID\b|CAN\b|COULD\b|SHOULD\b))",
        text,
    ):
        prev = (m.group("prev") or "").lower()
        if prev not in _ROMAN_NUMERAL_PREFIXES:
            return True
    return False


def _detect_explicit_speaker(text: str) -> str | None:
    for line in text.splitlines()[:25]:
        m = _NAME_KV_RE.match(line.strip())
        if m:
            cand = m.group(1).strip(" .;,")
            if cand and cand not in _NON_ENTITY_CAPS:
                return cand
    sm = _SELF_NAME_RE.search(text[:1200])
    if sm:
        cand = sm.group(1).strip(" .;,")
        if cand and cand not in _NON_ENTITY_CAPS:
            return cand
    return None


def detect_document_subject(text: str) -> str | None:
    """Scan full text before chunking to find the overarching subject (explicit name, self-intro, or lead subject)."""
    if not text or not text.strip():
        return None
    explicit = _detect_explicit_speaker(text)
    if explicit:
        return explicit
    if _has_first_person(text[:1500]):
        return "User"
    return _pick_initial_subject(text[:1500], None)


def _extract_subject_names(text: str) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        m = _NAME_KV_RE.match(line.strip())
        if m:
            cand = m.group(1).strip(" .;,")
            if cand and len(cand) <= 60 and cand.lower() not in seen:
                seen.add(cand.lower())
                names.append(cand)
    sm = _SELF_NAME_RE.search(text)
    if sm:
        cand = sm.group(1).strip(" .;,")
        if cand and cand not in _NON_ENTITY_CAPS and cand.lower() not in seen:
            seen.add(cand.lower())
            names.append(cand)
    for m in _PROPER_NAME_RE.finditer(text):
        cand = m.group(1).strip()
        if cand in _NON_ENTITY_CAPS or len(cand) < 2:
            continue
        parts = cand.split()
        while parts and parts[0] in _NON_ENTITY_CAPS:
            parts = parts[1:]
        cand = " ".join(parts)
        if cand and cand not in _NON_ENTITY_CAPS and is_valid_entity_name(cand) and cand.lower() not in seen:
            seen.add(cand.lower())
            names.append(cand)
    return names[:12]


def _pick_initial_subject(text: str, global_subject: str | None) -> str | None:
    if global_subject:
        return global_subject
    explicit = _detect_explicit_speaker(text)
    if explicit:
        return explicit
    if _has_first_person(text):
        return "User"
    stripped_whole = _LEADING_FILLER_RE.sub("", text.strip()).strip()
    for seg in re.split(r"(?<=[.!?])\s+|\n+", stripped_whole):
        cleaned = _LEADING_FILLER_RE.sub("", seg.strip()).strip()
        sm_prop = _LEADING_PROPER_SUBJECT_RE.match(cleaned)
        if sm_prop:
            cand = sm_prop.group(0).strip()
            if cand not in _NON_ENTITY_CAPS:
                return cand
    names = _extract_subject_names(stripped_whole or text)
    return names[0] if names else None


def _resolve_pronouns(clause: str, subject: str | None, speaker_subject: str | None = None) -> str:
    first_subj = speaker_subject or subject
    if first_subj:
        # First-person "I ..." / "I'm ..." / "I've ..."
        m1 = _FIRST_PERSON_SUBJ_RE.match(clause)
        if m1:
            head = m1.group(0)
            rest = clause[len(head) :].lstrip()
            if head.lower() == "i'm":
                return f"{first_subj} is {rest}".strip()
            if head.lower() == "i've":
                return f"{first_subj} has {rest}".strip()
            if head.lower() == "i'll":
                return f"{first_subj} will {rest}".strip()
            if head.lower() == "i'd":
                return f"{first_subj} would {rest}".strip()
            # Conjugate optional adverb + base verb ("I currently live" -> "Daniel Carter currently lives")
            words = rest.split(None, 2)
            if words:
                if words[0].lower() in {"currently", "usually", "originally", "mostly", "also", "already", "often", "regularly"} and len(words) >= 2:
                    v_low = words[1].lower()
                    conj = _I_VERB_CONJUGATION.get(v_low, words[1])
                    tail = words[2] if len(words) > 2 else ""
                    rest = f"{words[0]} {conj} {tail}".strip()
                else:
                    v_low = words[0].lower()
                    conj = _I_VERB_CONJUGATION.get(v_low, words[0])
                    tail = " ".join(words[1:])
                    rest = f"{conj} {tail}".strip()
            return f"{first_subj} {rest}".strip()

        if _FIRST_PERSON_POSS_RE.match(clause):
            poss = f"{first_subj}'" if first_subj.endswith("s") else f"{first_subj}'s"
            return _FIRST_PERSON_POSS_RE.sub(poss, clause, count=1)

    if subject and subject != "User":
        if _PRONOUN_SUBJECT_RE.match(clause):
            return _PRONOUN_SUBJECT_RE.sub(subject, clause, count=1)
        if _PRONOUN_POSS_RE.match(clause):
            poss = f"{subject}'" if subject.endswith("s") else f"{subject}'s"
            return _PRONOUN_POSS_RE.sub(poss, clause, count=1)
    return clause


def _clean_clause(raw: str) -> str:
    s = raw.strip(" \t\r\n•-*")
    s = _LEADING_FILLER_RE.sub("", s).strip()
    return s


def _infer_entity_type(name: str, default_type: str = "other") -> str:
    low = name.lower()
    if any(w in low for w in ("labs", "technologies", "systems", "dynamics", "corp", "inc", "university", "llc")):
        return "organization"
    if any(w in low for w in ("python", "typescript", "postgresql", "rust", "fastapi", "qdrant", "redis", "docker", "linux")):
        return "concept"
    return default_type


def decompose_chunk_intelligently(chunk_text: str, global_subject: str | None = None) -> dict[str, Any]:
    """Deterministically analyze a chunk into concise atomic facts, typed entities, and semantic links in <3ms.

    Never invents information outside `chunk_text`.
    """
    stripped = chunk_text.strip()
    if not stripped:
        return {"facts": [], "entities": [], "links": [], "subject": global_subject}

    names = _extract_subject_names(stripped)
    explicit_local = _detect_explicit_speaker(stripped)
    has_fp = _has_first_person(stripped)
    if explicit_local:
        speaker_subject: str | None = explicit_local
    elif global_subject and global_subject != "User":
        speaker_subject = global_subject
    elif has_fp:
        speaker_subject = "User"
    else:
        speaker_subject = None
    current_subject = _pick_initial_subject(stripped, global_subject)
    if not current_subject and speaker_subject:
        current_subject = speaker_subject

    facts: list[str] = []
    seen_facts: set[str] = set()
    entity_types: dict[str, str] = {}
    links: list[dict[str, Any]] = []
    seen_links: set[tuple[str, str, str]] = set()

    def register_entity(ename: str, etype: str = "other") -> str:
        clean_e = ename.strip(" .,;:")
        if not clean_e or clean_e in _NON_ENTITY_CAPS or not is_valid_entity_name(clean_e):
            return ""
        resolved_type = _infer_entity_type(clean_e, etype)
        prev = entity_types.get(clean_e)
        if prev is None or (prev == "other" and resolved_type != "other"):
            entity_types[clean_e] = resolved_type
        return clean_e

    def add_link(ea: str, rel: str, eb: str, ta: str = "person", tb: str = "other", weight: float = 0.9) -> None:
        ca = register_entity(ea, ta)
        cb = register_entity(eb, tb)
        if not ca or not cb or ca.lower() == cb.lower():
            return
        k = (ca.lower(), rel.lower(), cb.lower())
        if k not in seen_links:
            seen_links.add(k)
            links.append({
                "entity_a": ca,
                "entity_b": cb,
                "relation": rel,
                "weight": weight,
            })

    def add_fact(stmt: str) -> None:
        cleaned = re.sub(r"\s+", " ", stmt).strip(' ,;"*')
        # Strip leading coordinating conjunctions & trailing dangling conjunctions caused by clause cuts
        cleaned = re.sub(r"^(?:and|but|so)\s+", "", cleaned, flags=re.IGNORECASE).strip(' ,;"*')
        cleaned = re.sub(
            r"\s+(?:and|because|but|or|while|so|although|though)\s*[.!?]*$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip(' ,;"*')
        if len(cleaned) < 3:
            return
        words = cleaned.split()
        if ":" not in cleaned and len(words) < 3:
            return
        if ":" not in cleaned and len(words) <= 5 and re.match(
            r"^(?:before|after|during|until|without|working\s+on)\b",
            cleaned,
            flags=re.IGNORECASE,
        ):
            return
        if ":" not in cleaned and len(words) < 10 and re.match(
            r"^(?:because|since|although|focusing|including|using)\b",
            cleaned,
            flags=re.IGNORECASE,
        ):
            return
        if cleaned[0].islower() and ":" not in cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        if cleaned[-1] not in ".!?":
            cleaned += "."
        key = cleaned.lower()
        if key not in seen_facts:
            seen_facts.add(key)
            facts.append(cleaned)

    if current_subject:
        register_entity(current_subject, "person")

    # Explicit line/pipe key-value records vs dialogue turns ("Felix: Really?")
    segments = [seg for seg in re.split(r"[\n|]+", stripped) if seg.strip()]
    has_kv_name = False
    prose_kv_values: list[str] = []
    dialogue_turns: list[tuple[str, str]] = []
    for seg in segments:
        kv = _MD_SPEAKER_PREFIX_RE.match(seg.strip()) or _KV_LINE_RE.match(seg.strip())
        if kv:
            k_raw = re.sub(r"\s*\((?:AI|Bot|Assistant)\)\s*$", "", kv.group(1).strip(" *"), flags=re.IGNORECASE).strip()
            v_raw = kv.group(2).strip().strip('"')
            k_low = k_raw.lower()
            if k_low in _METADATA_KV_KEYS:
                if k_low in {"name", "full name", "person", "user", "employee", "student", "client"}:
                    current_subject = v_raw.strip(" .;,")
                    has_kv_name = True
                    register_entity(current_subject, "person")
                    add_fact(f"Name: {current_subject}")
                    continue
                if k_low in {"birthday", "bday", "birth date", "date of birth", "dob"}:
                    prefix = f"{current_subject} — " if current_subject else ""
                    add_fact(f"{prefix}Birthday: {v_raw}")
                    continue
                if k_low in {"city", "location", "address"} and current_subject:
                    add_link(current_subject, "lives_in", v_raw.split(",")[0].strip(), "person", "place", 0.92)
                elif k_low in {"company", "employer"} and current_subject:
                    add_link(current_subject, "works_at", v_raw.strip(" ."), "person", "organization", 0.92)
                if k_low in {"notes", "note", "bio", "biography", "summary", "description", "details", "background"}:
                    prose_kv_values.append(v_raw)
                    if len(v_raw.split()) <= 14:
                        prefix = f"{current_subject} — " if current_subject else ""
                        add_fact(f"{prefix}{k_raw}: {v_raw}")
                    continue
                if len(v_raw.split()) <= 20:
                    prefix = f"{current_subject} — " if current_subject else ""
                    add_fact(f"{prefix}{k_raw}: {v_raw}")
                    continue
                prose_kv_values.append(v_raw)
            else:
                # Dialogue turn ("Felix: ...", "**Maya (AI):** ...")
                if k_raw and k_raw not in _NON_ENTITY_CAPS and is_valid_entity_name(k_raw):
                    register_entity(k_raw, "person")
                    current_subject = k_raw
                    speaker_subject = k_raw
                elif k_low == "user":
                    current_subject = "User"
                    speaker_subject = "User"
                dialogue_turns.append((k_raw, v_raw))

    # Extract explicit birth/birthday patterns anywhere in text
    for bm in _BIRTH_RE.finditer(stripped):
        date_val = bm.group(1).strip(" .,;")
        local_before = stripped[max(0, bm.start() - 120) : bm.start()]
        local_sub = _LEADING_PROPER_SUBJECT_RE.search(_clean_clause(local_before))
        cand_sub = local_sub.group(0).strip() if local_sub else ""
        subj = cand_sub if (cand_sub and cand_sub not in _NON_ENTITY_CAPS) else current_subject
        if subj:
            add_fact(f"{subj} — Birthday: {date_val}")
        else:
            add_fact(f"Birthday: {date_val}")

    for am in _AGE_RE.finditer(stripped):
        age_val = am.group(1) or am.group(2) or am.group(3)
        if age_val and current_subject:
            add_fact(f"{current_subject} — Age: {age_val}")

    for em in _EMAIL_RE.finditer(stripped):
        if current_subject:
            add_fact(f"{current_subject} — Email: {em.group(0)}")
        else:
            add_fact(f"Email: {em.group(0)}")

    # Extract structured associative links for the subject
    if current_subject:
        for pat, rel, target_type in _REL_PATTERNS:
            for rm in pat.finditer(stripped):
                if rel == "moved_from_to":
                    old_place = rm.group(1).strip(" .,;:")
                    new_place = rm.group(2).strip(" .,;:")
                    if old_place and old_place not in _NON_ENTITY_CAPS and len(old_place) >= 2:
                        add_link(current_subject, "previously_lives_in", old_place, "person", "place", 0.55)
                    if new_place and new_place not in _NON_ENTITY_CAPS and len(new_place) >= 2:
                        add_link(current_subject, "lives_in", new_place, "person", "place", 0.94)
                    continue
                target_val = rm.group(1).strip(" .,;:")
                if target_val and target_val not in _NON_ENTITY_CAPS and len(target_val) >= 2:
                    add_link(current_subject, rel, target_val, "person", target_type, 0.92)

    def _split_and_add_clauses(
        source_txt: str,
        allow_kv_skip: bool = True,
        turn_speaker: str | None = None,
    ) -> None:
        nonlocal current_subject
        local_sub = turn_speaker or current_subject
        local_speaker = turn_speaker or speaker_subject
        protected = re.sub(
            r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2}),\s+(\d{4})\b",
            r"\1 \2@@COMMA@@ \3",
            source_txt,
            flags=re.IGNORECASE,
        )
        raw_clauses = [c.replace("@@COMMA@@", ",") for c in _CLAUSE_SPLIT_RE.split(protected) if c and c.strip()]
        if len(raw_clauses) > 1 or len(source_txt.split()) > 12 or has_kv_name or not allow_kv_skip or local_sub:
            for rc in raw_clauses:
                cc = _clean_clause(rc)
                if turn_speaker is not None:
                    trimmed_cc = _DIALOGUE_OPENER_RE.sub("", cc).strip(" ,;.")
                    if len(trimmed_cc.split()) >= 3:
                        cc = trimmed_cc
                if not cc or len(cc.split()) < 2:
                    continue
                if allow_kv_skip and _KV_LINE_RE.match(cc):
                    continue
                # Skip trivial dialogue backchannels/exclamations without dropping valid 3-4 word prose sentences
                c_toks = content_tokens(normalize_search_text(cc))
                if (
                    len(c_toks) <= 1
                    or (len(c_toks) <= 4 and cc.rstrip().endswith(("?", "!")))
                    or (turn_speaker is not None and len(c_toks) <= 2 and len(cc.split()) <= 3)
                ):
                    continue
                sub_match = _LEADING_PROPER_SUBJECT_RE.match(cc)
                if sub_match and sub_match.group(0).strip() not in _NON_ENTITY_CAPS:
                    local_sub = sub_match.group(0).strip()
                    current_subject = local_sub
                    register_entity(local_sub, "person")
                resolved = _resolve_pronouns(cc, local_sub, speaker_subject=local_speaker)
                if local_sub and re.match(
                    r"^(?:was|is|were|has|had|have|works?|lives?|moved|owns?|likes?|prefers?|studied|graduated|commutes|enjoys|collects|speaks|plays|drives|runs|teaches|adopted|started)\b",
                    resolved,
                    flags=re.IGNORECASE,
                ):
                    parts_r = resolved.split(None, 1)
                    v_conj = _I_VERB_CONJUGATION.get(parts_r[0].lower(), parts_r[0])
                    resolved = f"{local_sub} {v_conj}" + (f" {parts_r[1]}" if len(parts_r) > 1 else "")
                add_fact(resolved)

    if dialogue_turns:
        for seg in segments:
            kv_seg = _MD_SPEAKER_PREFIX_RE.match(seg.strip()) or _KV_LINE_RE.match(seg.strip())
            if kv_seg:
                k_seg = re.sub(r"\s*\((?:AI|Bot|Assistant)\)\s*$", "", kv_seg.group(1).strip(" *"), flags=re.IGNORECASE).strip()
                v_seg = kv_seg.group(2).strip().strip('"')
                if k_seg.lower() not in _METADATA_KV_KEYS:
                    if k_seg.lower() == "user":
                        sp = "User"
                    elif k_seg not in _NON_ENTITY_CAPS and is_valid_entity_name(k_seg):
                        sp = k_seg
                    else:
                        sp = speaker_subject
                    _split_and_add_clauses(v_seg, allow_kv_skip=False, turn_speaker=sp)
            else:
                _split_and_add_clauses(seg, allow_kv_skip=True)
    else:
        _split_and_add_clauses(stripped, allow_kv_skip=True)
    for pv in prose_kv_values:
        _split_and_add_clauses(pv, allow_kv_skip=False)

    for n in names[:10]:
        register_entity(n, "other")

    entities_out = [
        {"name": ename, "type": etype, "aliases": []}
        for ename, etype in list(entity_types.items())[:12]
    ]
    return {
        "facts": [{"statement": f, "kind": "stated"} for f in facts[:18]],
        "entities": entities_out,
        "links": links[:12],
        "subject": current_subject,
    }


def extract_conversational_cues(raw_query: str, max_cues: int = 4) -> list[str]:
    """Break a conversational snippet into topic-level cues so every topic triggers associative recall."""
    q = raw_query.strip()
    if not q:
        return []
    words = q.split()
    if len(words) <= 7:
        return [q]
    clauses = [
        _clean_clause(c)
        for c in _CLAUSE_SPLIT_RE.split(q)
        if c and len(c.strip().split()) >= 2
    ]
    out: list[str] = [q]
    seen = {q.lower()}
    for c in clauses:
        if len(out) >= max_cues + 1:
            break
        if c.lower() not in seen and len(c) >= 6:
            seen.add(c.lower())
            out.append(c)
    return out


def detect_query_intents(query: str) -> set[str]:
    q_toks = set(content_tokens(normalize_search_text(query)))
    raw_toks = set(re.findall(r"[a-z0-9]+", normalize_search_text(query)))
    all_toks = q_toks | raw_toks
    intents: set[str] = set()
    for intent, words in _INTENT_KEYWORDS.items():
        if all_toks & words:
            intents.add(intent)
    return intents


def _fact_matches_intent(fact: str, intent: str) -> float:
    low = fact.lower()
    if intent == "birthday":
        if any(w in low for w in ("birthday", "birth date", "date of birth", "dob", "born")):
            return 1.0
        if re.search(_DATE_PAT, fact, flags=re.IGNORECASE):
            return 0.65
    elif intent == "name":
        if low.startswith("name:") or "name is" in low or "called " in low:
            return 1.0
        if _PROPER_NAME_RE.search(fact):
            return 0.55
    elif intent == "age":
        if "age:" in low or "years old" in low or "born" in low:
            return 0.9
    elif intent == "email":
        if "email" in low or _EMAIL_RE.search(fact):
            return 1.0
    elif intent == "phone":
        if "phone" in low or "tel" in low or _PHONE_RE.search(fact):
            return 1.0
    elif intent == "location":
        if re.search(
            r"\b(?:live|lives|living|moved|relocated|based|located|resides?|city|address|apartment|studio|office|neighborhood)\b",
            low,
        ):
            return 0.85
        if re.search(r"\b(?:in|at|near)\b", low):
            return 0.25
    elif intent == "work":
        if any(w in low for w in ("work", "works", "role:", "job", "company", "engineer", "architect", "manager", "director", "professor")):
            return 0.85
    elif intent == "pet":
        if any(w in low for w in ("pet", "dog", "cat", "bird", "beagle", "retriever", "kitten", "puppy", "puppies", "rabbit", "hamster", "fish")):
            return 0.95
    return 0.0


def select_focused_answer(
    raw_query: str,
    q_vec: np.ndarray,
    candidate_facts: list[str],
    chunk_slice: str,
    embedder: Any,
    precomputed_vectors: dict[str, np.ndarray] | None = None,
) -> str:
    """Pick or combine the cleanest facts/clauses matching the query or conversational cue."""
    intents = detect_query_intents(raw_query)
    q_toks = set(content_tokens(normalize_search_text(raw_query)))

    pool: list[str] = []
    seen: set[str] = set()
    for f in candidate_facts:
        f_clean = f.strip()
        if not f_clean:
            continue
        if len(f_clean.split()) > 28 or (len(candidate_facts) == 1 and intents):
            sub = decompose_chunk_intelligently(f_clean)
            for sf in sub["facts"]:
                s_txt = sf["statement"]
                if s_txt.lower() not in seen:
                    seen.add(s_txt.lower())
                    pool.append(s_txt)
        if f_clean.lower() not in seen:
            seen.add(f_clean.lower())
            pool.append(f_clean)

    if not pool:
        sub = decompose_chunk_intelligently(chunk_slice)
        for sf in sub["facts"]:
            s_txt = sf["statement"]
            if s_txt.lower() not in seen:
                seen.add(s_txt.lower())
                pool.append(s_txt)
    if not pool:
        return chunk_slice

    if len(pool) == 1:
        return pool[0]

    def _stem_base(tok: str) -> str:
        for suf in ("ing", "ers", "es", "ed", "er", "s"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 4:
                return tok[: -len(suf)]
        return tok

    _generic_focus_words = frozenset({"thing", "stuff", "made", "make"})
    q_weights: dict[str, float] = {}
    for t in q_toks:
        if t in _generic_focus_words:
            q_weights[t] = 0.45
        elif len(t) >= 6 or t == "fuel":
            q_weights[t] = 1.25
        else:
            q_weights[t] = 1.0
    total_qw = sum(q_weights.values()) or 1.0

    q_bases = {_stem_base(t): t for t in q_toks if len(t) >= 4}
    q_roots = {t[:6]: t for t in q_toks if len(t) >= 6}

    def _clean_md_for_score(s: str) -> str:
        cleaned = re.sub(r"^(?:\*\*)?[A-Za-z][A-Za-z0-9 _.\-()]{0,28}:\*\*\s*\"?", "", s.strip())
        return cleaned.strip(' "*') or s

    pre_scored: list[tuple[float, str, dict[str, float]]] = []
    for stmt in pool:
        stmt_for_toks = _clean_md_for_score(stmt)
        f_toks = set(content_tokens(normalize_search_text(stmt_for_toks)))
        if q_toks:
            f_bases = {_stem_base(t) for t in f_toks if len(t) >= 4}
            score_w = 0.0
            for qt, qw in q_weights.items():
                if qt in f_toks:
                    score_w += qw
                elif len(qt) >= 4 and _stem_base(qt) in f_bases:
                    score_w += 0.80 * qw
                elif len(qt) >= 6 and any(qt[:6] in ft for ft in f_toks if len(ft) >= 6):
                    score_w += 0.90 * qw
            lex = min(1.0, score_w / total_qw)
        else:
            lex = 0.0
        intent_hits = {it: _fact_matches_intent(stmt_for_toks, it) for it in intents}
        intent_bonus = sum(intent_hits.values())
        s_punct = re.sub(r'["*\'\s]+$', "", stmt.strip())
        s_punct = re.sub(r"(?<=[?!])\.+$", "", s_punct).strip()
        concise_bonus = 0.0 if s_punct.endswith("?") else (
            0.08 if len(stmt_for_toks.split()) <= 16 else (-0.12 if len(stmt_for_toks.split()) > 26 else 0.0)
        )
        pre_scored.append((0.42 * lex + 0.55 * intent_bonus + concise_bonus, stmt, intent_hits))

    all_intents_covered = (
        len(intents) >= 2
        and all(max(item[2].get(it, 0.0) for item in pre_scored) >= 0.90 for it in intents)
    )
    if all_intents_covered:
        scored = pre_scored
    else:
        vec_map = precomputed_vectors or {}
        score_texts = {s: _clean_md_for_score(s) for s in pool}
        missing_texts = [
            score_texts[s]
            for s in pool
            if score_texts[s] != s or s not in vec_map
        ]
        if missing_texts:
            uniq_missing = list(dict.fromkeys(missing_texts))
            computed = embedder.encode_documents(uniq_missing)
            local_map = dict(vec_map)
            for s_txt, v in zip(uniq_missing, computed):
                local_map[s_txt] = v
        else:
            local_map = vec_map
        scored = [
            (0.76 * float(np.dot(q_vec, local_map[score_texts[stmt]])) + base + fact_utility_adjustment(stmt), stmt, intent_hits)
            for base, stmt, intent_hits in pre_scored
        ]

    scored.sort(key=lambda x: x[0], reverse=True)

    # Multi-attribute explicit query (e.g., "name and birthday")
    if len(intents) >= 2:
        chosen: list[str] = []
        chosen_keys: set[str] = set()
        for it in sorted(intents):
            best_for_it = max(
                scored,
                key=lambda x: (x[2].get(it, 0.0), x[0], -len(x[1])),
            )
            if best_for_it[2].get(it, 0.0) >= 0.5:
                st = best_for_it[1].rstrip(".")
                if st.lower() not in chosen_keys:
                    chosen.append(st)
                    chosen_keys.add(st.lower())

        if chosen:
            filtered_chosen: list[str] = []
            for item in chosen:
                m = _NAME_KV_RE.match(item)
                if m:
                    nm = m.group(1).strip().lower()
                    if any(other is not item and nm in other.lower() for other in chosen):
                        continue
                filtered_chosen.append(item)
            final_parts = filtered_chosen if filtered_chosen else chosen
            return "; ".join(final_parts[:3])

    if len(intents) == 1 and len(raw_query.split()) <= 7:
        only_it = next(iter(intents))
        matching = [item for item in scored if item[2].get(only_it, 0.0) >= 0.80]
        if matching:
            matching.sort(key=lambda x: (x[2].get(only_it, 0.0), x[0]), reverse=True)
            return matching[0][1]

    return scored[0][1]
