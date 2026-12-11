"""Turn exported student-office correspondence into an unapproved import draft.

The draft is a starting point for human anonymization and evidence review. It is
written as ``anonymized: false`` with empty answerability fields, so the existing
``import-office`` command refuses it until a person has checked every case.
"""

import csv
import email
import hashlib
import html
import mailbox
import re
from dataclasses import dataclass
from datetime import datetime
from email import policy
from email.utils import getaddresses, parseaddr, parsedate_to_datetime
from pathlib import Path

from src.knowledge_base.models import PreparedCorpus

from .controlled import write_new

REPOSITORY = Path(__file__).resolve().parents[2]

# Order matters: longer identifiers are replaced before shorter digit patterns.
PII_PATTERNS: list[tuple[str, str, re.Pattern]] = [
    (
        "email",
        "[E-NASLOV]",
        re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.UNICODE),
    ),
    (
        "iban",
        "[IBAN]",
        re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?\d{4}){3,7}(?:[ ]?\d{1,4})?\b"),
    ),
    ("emso", "[EMŠO]", re.compile(r"(?<!\d)\d{13}(?!\d)")),
    (
        "phone",
        "[TELEFON]",
        re.compile(r"(?<![\w+])(?:(?:\+|00)386[\s/-]?|0)\d(?:[\s/-]?\d){6,8}(?!\d)"),
    ),
    ("identifier", "[ŠTEVILKA]", re.compile(r"(?<!\d)\d{8}(?!\d)")),
]

GREETING = re.compile(
    r"^(\s*(?:pozdravljen\w*|spoštovan\w*|živjo|zdravo|dober dan|dobro jutro|"
    r"hej|hi|hello|dear))\b(.*)$",
    re.IGNORECASE,
)
# A name after a greeting: optional titles, then one to four capitalized words
# that end the greeting with punctuation or the line ("Spoštovana ga. Novak,").
GREETING_NAME = re.compile(
    r"^[\s,]*((?i:(?:ga|g|gospa|gospod|prof|dr|doc|izr|mr|mrs|ms)\.?\s+)*"
    r"[A-ZČŠŽĆĐ][\w.-]*(?:\s+[A-ZČŠŽĆĐ][\w.-]*){0,3})\s*([,!.:]|$)(.*)$"
)
CLOSINGS = (
    r"(lep pozdrav|lp|lepo pozdravljen\w*|hvala in lep pozdrav|hvala in lp|"
    r"s spoštovanjem|kind regards|best regards|regards|best wishes|cheers)"
)
CLOSING = re.compile(rf"^\s*{CLOSINGS}\b[\s,!.]*", re.IGNORECASE)
INLINE_CLOSING = re.compile(
    rf"(?<=[.!?])\s+{CLOSINGS}\b[\s,!.]*(.{{0,60}})$", re.IGNORECASE
)
QUOTE_START = re.compile(
    r"^\s*(-{2,}\s*(original message|izvirno sporočilo|prvotno sporočilo|"
    r"forwarded message|posredovano sporočilo)|_{10,}|(from|od|sent|poslano):\s)",
    re.IGNORECASE,
)
ATTRIBUTION = re.compile(r"^\s*(on|dne|v)\b", re.IGNORECASE)
ATTRIBUTION_END = re.compile(r"(wrote|napisal\w*|pisal\w*)\s*:?\s*$", re.IGNORECASE)
REPLY_PREFIX = re.compile(r"^\s*((re|fw|fwd|odg|pos|vs|aw)\s*:\s*)+", re.IGNORECASE)
CAPITALIZED = re.compile(r"\b[A-ZČŠŽĆĐ][a-zčšžćđ]{2,}\b")


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Replace recognizable identifiers with typed placeholders and count them."""
    counts: dict[str, int] = {}
    for kind, placeholder, pattern in PII_PATTERNS:
        text, replaced = pattern.subn(placeholder, text)
        if replaced:
            counts[kind] = counts.get(kind, 0) + replaced
    return text, counts


def find_pii(text: str) -> list[str]:
    """Name identifier types that still occur; names themselves are not detectable."""
    return [kind for kind, _, pattern in PII_PATTERNS if pattern.search(text)]


def html_text(markup: str) -> str:
    """Keep line breaks of simple HTML mail bodies without an HTML dependency."""
    markup = re.sub(r"(?is)<(script|style).*?</\1>", "", markup)
    markup = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h\d)>", "\n", markup)
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def clean_body(text: str) -> tuple[str, int]:
    """Drop quoted history, signatures and greeting names; return removed-name count."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept: list[str] = []
    names = 0
    for index, line in enumerate(lines):
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if line.strip() == "--" or QUOTE_START.match(line):
            break
        if ATTRIBUTION.match(line) and (
            ATTRIBUTION_END.search(line) or ATTRIBUTION_END.search(following)
        ):
            break
        if line.lstrip().startswith(">"):
            continue
        closing = CLOSING.match(line)
        if closing and len(line.strip()) <= 40:
            kept.append(closing.group(1).strip().capitalize())
            break
        greeting = GREETING.match(line)
        if greeting and not any(part.strip() for part in kept):
            name = GREETING_NAME.match(greeting.group(2))
            if name:
                names += 1
                rest = name.group(3).strip()
                line = f"{greeting.group(1).strip()} [IME]{name.group(2) or ','}"
                line += f" {rest}" if rest else ""
        inline = INLINE_CLOSING.search(line)
        if inline:
            names += bool(re.search(r"[^\W\d_]", inline.group(2)))
            kept.append(f"{line[: inline.start()]} {inline.group(1).capitalize()}")
            break
        kept.append(line.rstrip())
    body = "\n".join(kept).strip()
    return re.sub(r"\n{3,}", "\n\n", body), names


@dataclass
class Mail:
    """Minimal message fields needed to pair a question with an office reply."""

    position: int
    message_id: str
    links: list[str]
    sender: str
    recipients: list[str]
    subject: str
    date: datetime | None
    body: str


def parse_mail(raw: bytes, position: int) -> Mail:
    """Read headers and the plain (or HTML) body of one RFC 822 message."""
    message = email.message_from_bytes(raw, policy=policy.default)
    part = message.get_body(preferencelist=("plain", "html"))
    body = ""
    if part is not None:
        body = part.get_content()
        if part.get_content_type() == "text/html":
            body = html_text(body)
    links = re.findall(
        r"<[^>]+>",
        f"{message.get('In-Reply-To', '')} {message.get('References', '')}",
    )
    try:
        date = parsedate_to_datetime(message["Date"]) if message["Date"] else None
    except (TypeError, ValueError):
        date = None
    return Mail(
        position=position,
        message_id=(message.get("Message-ID") or f"<position-{position}>").strip(),
        links=links,
        sender=parseaddr(message.get("From", ""))[1].lower(),
        recipients=[
            address.lower()
            for _, address in getaddresses(
                message.get_all("To", []) + message.get_all("Cc", [])
            )
            if address
        ],
        subject=REPLY_PREFIX.sub("", str(message.get("Subject", "")))
        .strip()
        .casefold(),
        date=date,
        body=body,
    )


def read_mails(source: Path) -> list[Mail]:
    """Accept one .mbox file, one .eml file or a folder of .eml files."""
    if source.is_dir():
        files = sorted(source.rglob("*.eml"))
        if not files:
            raise ValueError("The input folder contains no .eml files")
        return [
            parse_mail(path.read_bytes(), index) for index, path in enumerate(files)
        ]
    if source.suffix.lower() == ".eml":
        return [parse_mail(source.read_bytes(), 0)]
    if source.suffix.lower() == ".mbox":
        box = mailbox.mbox(source, create=False)
        try:
            return [
                parse_mail(message.as_bytes(), index)
                for index, message in enumerate(box)
            ]
        finally:
            box.close()
    raise ValueError("Use .mbox, .eml, a folder of .eml files, or .csv")


def is_office(address: str, office: list[str]) -> bool:
    """Match full addresses, or whole domains written as ``@domain``."""
    return any(
        address == entry or (entry.startswith("@") and address.endswith(entry))
        for entry in office
    )


def threads(mails: list[Mail], office: list[str]) -> list[list[Mail]]:
    """Group by reply headers, then by subject and student address as a fallback."""
    parent = {mail.message_id: mail.message_id for mail in mails}

    def root(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(first: str, second: str) -> None:
        parent[root(first)] = root(second)

    for mail in mails:
        for link in mail.links:
            if link in parent:
                join(mail.message_id, link)
    by_subject: dict[tuple[str, str], str] = {}
    for mail in mails:
        student = (
            next((item for item in mail.recipients if not is_office(item, office)), "")
            if is_office(mail.sender, office)
            else mail.sender
        )
        if not mail.subject or not student:
            continue
        key = (mail.subject, student)
        if key in by_subject:
            join(mail.message_id, by_subject[key])
        else:
            by_subject[key] = mail.message_id
    groups: dict[str, list[Mail]] = {}
    for mail in mails:
        groups.setdefault(root(mail.message_id), []).append(mail)
    return [
        sorted(
            group,
            key=lambda mail: (
                mail.date is None,
                mail.date.timestamp() if mail.date else 0,
                mail.position,
            ),
        )
        for group in sorted(groups.values(), key=lambda group: group[0].position)
    ]


def mail_pairs(source: Path, office: list[str]) -> tuple[list[dict], dict]:
    """Pair each thread's first student message with the first later office reply."""
    if not office:
        raise ValueError("Email input needs at least one --office-address")
    office = [entry.lower() for entry in office]
    mails, ids = [], set()
    for mail in read_mails(source):
        if mail.message_id not in ids:
            ids.add(mail.message_id)
            mails.append(mail)
    pairs, skipped, follow_ups = [], {"no_student_question": 0, "no_office_reply": 0}, 0
    for group in threads(mails, office):
        question = next(
            (
                index
                for index, mail in enumerate(group)
                if not is_office(mail.sender, office)
            ),
            None,
        )
        if question is None:
            skipped["no_student_question"] += 1
            continue
        reply = next(
            (mail for mail in group[question + 1 :] if is_office(mail.sender, office)),
            None,
        )
        if reply is None:
            skipped["no_office_reply"] += 1
            continue
        follow_ups += max(0, len(group) - question - 2)
        pairs.append(
            {
                "key": group[question].message_id,
                "question": group[question].body,
                "response": reply.body,
            }
        )
    return pairs, {
        "messages": len(mails),
        "skipped_threads": skipped,
        "follow_up_messages_ignored": follow_ups,
    }


def csv_pairs(source: Path) -> tuple[list[dict], dict]:
    """Read a spreadsheet export with ``question`` and ``response`` columns."""
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"question", "response"} <= set(rows[0]):
        raise ValueError("CSV input needs 'question' and 'response' columns")
    pairs = [
        {
            "key": f"row-{index}",
            "question": row["question"],
            "response": row["response"],
        }
        for index, row in enumerate(rows, 1)
        if (row.get("question") or "").strip() and (row.get("response") or "").strip()
    ]
    return pairs, {"rows": len(rows), "skipped_rows": len(rows) - len(pairs)}


def corpus_words(corpus: PreparedCorpus) -> set[str]:
    """Words that appear in the public sources and are therefore not personal names."""
    return {
        word.casefold()
        for doc in corpus.documents
        for chunk in doc.chunks
        for word in re.findall(r"[^\W\d_]+", chunk.text)
    }


def possible_names(text: str, known: set[str]) -> list[str]:
    """Flag mid-sentence capitalized words that do not occur in the public sources."""
    flagged = set()
    for match in CAPITALIZED.finditer(text):
        before = text[: match.start()].rstrip(" \t")
        sentence_start = not before or before[-1] in ".!?:\n"
        if not sentence_start and match.group().casefold() not in known:
            flagged.add(match.group())
    return sorted(flagged)


def check_output(path: Path) -> None:
    """Keep correspondence-derived files out of tracked repository folders."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPOSITORY) and not resolved.is_relative_to(
        REPOSITORY / "data" / "private"
    ):
        raise ValueError(
            "Write correspondence drafts under data/private/ or outside the repository"
        )


def draft_office_cases(
    source: Path,
    corpus: PreparedCorpus,
    output: Path,
    *,
    office: list[str] | None = None,
    name: str = "student-office draft",
    candidates: int = 5,
) -> dict:
    """Write draft cases, retrieval candidates and a redaction report to a new folder."""
    check_output(output)
    if output.exists():
        raise ValueError("Output must be a new path")
    if source.suffix.lower() == ".csv":
        pairs, intake = csv_pairs(source)
    else:
        pairs, intake = mail_pairs(source, office or [])
    known = corpus_words(corpus)
    cases, review, totals, seen = [], {}, {}, set()
    for pair in pairs:
        question, greeting_q = clean_body(pair["question"])
        response, greeting_r = clean_body(pair["response"])
        question, found_q = redact(question)
        response, found_r = redact(response)
        if len(question) < 2 or not response or question.casefold() in seen:
            intake["duplicates_or_empty"] = intake.get("duplicates_or_empty", 0) + 1
            continue
        seen.add(question.casefold())
        identifier = "office-" + hashlib.sha256(pair["key"].encode()).hexdigest()[:12]
        for counts in (
            found_q,
            found_r,
            {"greeting_or_signature_name": greeting_q + greeting_r},
        ):
            for kind, count in counts.items():
                totals[kind] = totals.get(kind, 0) + count
        cases.append(
            {
                "id": identifier,
                "question": question[:2000],
                "original_response": response,
                "reference_answer": response[:12000],
                "source_ids": [],
                "required_source_groups": [],
                "category": "unspecified",
                "difficulty": "easy",
                "answerable": None,
                "expected_status": None,
                "family_id": identifier,
                "split": "test",
            }
        )
        review[identifier] = {
            "question_truncated": len(question) > 2000,
            "possible_names": possible_names(f"{question}\n{response}", known),
        }
    if not cases:
        raise ValueError("No question/reply pairs were found in the input")

    from src.rag.offline import offline_service

    suggestions = {}
    with offline_service(corpus) as service:
        for case in cases:
            suggestions[case["id"]] = [
                {
                    "chunk_id": hit.chunk.id,
                    "title": hit.source.title,
                    "article": hit.chunk.article,
                    "page": hit.chunk.page,
                    "excerpt": " ".join(hit.chunk.text.split())[:400],
                }
                for hit in service.retriever.search(case["question"], candidates)
            ]
    draft = {
        "name": name,
        "data_origin": "real",
        "anonymized": False,
        "cases": cases,
    }
    report = {
        "input": intake,
        "cases": len(cases),
        "redactions": totals,
        "corpus_id": corpus.corpus_id,
        "per_case": review,
        "next_steps": [
            "Read every question and response; remove names, course/teacher details "
            "or circumstances that could identify a student.",
            "Check 'possible_names'; it is a heuristic, not a guarantee.",
            "Set answerable, expected_status, category, difficulty and split.",
            "Choose source_ids from evidence-candidates.md after reading the sources.",
            "Rewrite reference_answer so the selected sources support it.",
            "Only then set anonymized to true and run import-office.",
        ],
    }
    write_new(output / "draft-cases.json", draft)
    write_new(output / "intake-report.json", report)
    write_new(output / "evidence-candidates.json", suggestions)
    with (output / "evidence-candidates.md").open("x", encoding="utf-8") as stream:
        stream.write(render_candidates(cases, suggestions, review))
    return report


def render_candidates(cases: list[dict], suggestions: dict, review: dict) -> str:
    """Readable checklist for choosing evidence; candidates are lexical, not answers."""
    lines = [
        "# Evidence candidates",
        "",
        "Offline lexical retrieval suggestions. They are not verified evidence;",
        "read the source before adding a chunk ID to `source_ids`.",
        "",
    ]
    for case in cases:
        lines += [f"## {case['id']}", "", "**Question**", "", case["question"], ""]
        flagged = review[case["id"]]["possible_names"]
        if flagged:
            lines += [f"Possible names to check: {', '.join(flagged)}", ""]
        hits = suggestions[case["id"]]
        if not hits:
            lines += ["No lexical candidates; the answer may be absent.", ""]
        for hit in hits:
            where = ", ".join(
                part
                for part in (
                    f"article {hit['article']}" if hit["article"] else "",
                    f"page {hit['page']}",
                )
                if part
            )
            lines += [
                f"- `{hit['chunk_id']}` — {hit['title']} ({where})",
                f"  > {hit['excerpt']}",
            ]
        lines.append("")
    return "\n".join(lines)
