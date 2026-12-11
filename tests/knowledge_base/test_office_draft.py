"""Correspondence drafting and question profiling with invented, non-personal fixtures."""

import json
import mailbox
import socket
from email.message import EmailMessage

import pytest

from src.evaluation.__main__ import main
from src.evaluation.controlled import ControlledDataset, ControlledItem, passage
from src.evaluation.models import corpus_digest
from src.evaluation.office_draft import (
    REPOSITORY,
    clean_body,
    draft_office_cases,
    find_pii,
    redact,
)
from src.evaluation.question_profile import evidence_overlap, profile_questions
from src.evaluation.student_office import import_office_cases
from src.knowledge_base.catalog import prepare_text
from src.knowledge_base.models import PreparedCorpus, SourceSpec

OFFICE = "pisarna@example.test"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Drafting uses only local lexical retrieval."""

    def fail(*args, **kwargs):
        """Fail immediately on attempted network access."""
        raise AssertionError("No network in drafting tests")

    monkeypatch.setattr(socket.socket, "connect", fail)


@pytest.fixture
def corpus(tmp_path):
    """Invented unit-test prose, never a university regulation."""
    text = (
        "Testni dokument opisuje poskusni obrazec. Poskusni obrazec je moder "
        "in se hrani v testni mapi. To ni fakultetni pravilnik."
    )
    doc = prepare_text(
        SourceSpec(key="fixture", title="Invented test fixture", local_path="f.txt"),
        "fixture",
        text.encode(),
        "txt",
        [],
    )
    prepared = PreparedCorpus(corpus_id="fixture", documents=[doc])
    (tmp_path / "corpus.json").write_text(prepared.model_dump_json(), "utf-8")
    return prepared


def mail(sender, to, subject, body, message_id, reply_to=None, date="1"):
    """Build one invented message."""
    message = EmailMessage()
    message["From"] = sender
    message["To"] = to
    message["Subject"] = subject
    message["Message-ID"] = message_id
    message["Date"] = f"Mon, {date} Jun 2026 10:00:00 +0200"
    if reply_to:
        message["In-Reply-To"] = reply_to
    message.set_content(body)
    return message


def test_redaction_replaces_identifiers_and_keeps_regulation_numbers():
    """Dates, article numbers and ECTS values must survive redaction."""
    text = (
        "Pišite na ana.test@example.test ali 041 123 456 ali +386 1 234 5678. "
        "EMŠO 0101990500123, vpisna 63990001, IBAN SI56 0110 0600 0012 345. "
        "Rok je 05. 03. 2026 po 12. členu, 60 ECTS."
    )
    cleaned, counts = redact(text)
    assert counts == {
        "email": 1,
        "iban": 1,
        "emso": 1,
        "phone": 2,
        "identifier": 1,
    }
    assert "05. 03. 2026" in cleaned and "12. členu" in cleaned and "60 ECTS" in cleaned
    assert find_pii(cleaned) == []
    assert find_pii("kontakt: oseba@example.test") == ["email"]


def test_clean_body_removes_greeting_name_signature_and_quotes():
    """Only the new message text remains."""
    body = (
        "Pozdravljeni, Testna Oseba!\n\nKje je poskusni obrazec?\n\n"
        "Lep pozdrav,\nTestna Oseba\n1. letnik\n"
    )
    cleaned, names = clean_body(body)
    assert cleaned == "Pozdravljeni [IME]!\n\nKje je poskusni obrazec?\n\nLep pozdrav"
    assert names == 1
    one_line = "Pozdravljeni, zanima me, kje je obrazec? Lp, Testna Oseba"
    assert clean_body(one_line) == (
        "Pozdravljeni, zanima me, kje je obrazec? Lp",
        1,
    )
    assert clean_body("Spoštovana ga. Testna, prosim za pomoč.") == (
        "Spoštovana [IME], prosim za pomoč.",
        1,
    )
    assert clean_body("Dober dan. Kje je obrazec?")[0] == "Dober dan. Kje je obrazec?"
    reply = (
        "Obrazec je v testni mapi.\n\n"
        "On Mon, 1 Jun 2026 at 10:00, Someone <x@example.test>\nwrote:\n> Kje?"
    )
    assert clean_body(reply)[0] == "Obrazec je v testni mapi."
    outlook = "Odgovor.\n\nOd: Nekdo\nPoslano: ponedeljek\nKje?"
    assert clean_body(outlook)[0] == "Odgovor."
    assert clean_body("Spoštovani,\n\nVprašanje.")[0] == "Spoštovani,\n\nVprašanje."


def test_mbox_draft_pairs_threads_and_stays_unapproved(corpus, tmp_path):
    """Header threading, subject fallback and missing replies are all handled."""
    box_path = tmp_path / "export.mbox"
    box = mailbox.mbox(box_path)
    student = "student@example.test"
    box.add(
        mail(
            student,
            OFFICE,
            "Obrazec",
            "Pozdravljeni,\n\nKakšne barve je poskusni obrazec? Moja številka je 041 123 456.\n\nLp,\nTestni Študent",
            "<q1@example.test>",
        )
    )
    box.add(
        mail(
            OFFICE,
            student,
            "Re: Obrazec",
            "Poskusni obrazec je moder.\n\nLep pozdrav,\nPisarna\n\n> Kakšne barve?",
            "<a1@example.test>",
            reply_to="<q1@example.test>",
            date="2",
        )
    )
    box.add(
        mail(
            "drugi@example.test",
            OFFICE,
            "Mapa",
            "Kje se hrani obrazec, ki ga je omenil Zupančič?",
            "<q2@example.test>",
        )
    )
    box.add(
        mail(
            OFFICE,
            "drugi@example.test",
            "RE: Mapa",
            "V testni mapi.",
            "<a2@example.test>",
            date="3",
        )
    )
    box.add(
        mail("tretji@example.test", OFFICE, "Brez", "Ni odgovora?", "<q3@example.test>")
    )
    box.flush()
    box.close()

    output = tmp_path / "draft"
    report = draft_office_cases(box_path, corpus, output, office=[OFFICE])
    draft = json.loads((output / "draft-cases.json").read_text("utf-8"))
    assert report["cases"] == 2
    assert report["input"]["skipped_threads"] == {
        "no_student_question": 0,
        "no_office_reply": 1,
    }
    assert report["redactions"]["phone"] == 1
    first, second = draft["cases"]
    assert "[TELEFON]" in first["question"] and "Študent" not in first["question"]
    assert first["original_response"] == "Poskusni obrazec je moder.\n\nLep pozdrav"
    assert second["original_response"] == "V testni mapi."
    assert draft["anonymized"] is False and first["answerable"] is None
    assert first["split"] == "test" and first["family_id"] == first["id"]
    assert report["per_case"][second["id"]]["possible_names"] == ["Zupančič"]
    candidates = json.loads((output / "evidence-candidates.json").read_text("utf-8"))
    assert candidates[first["id"]][0]["chunk_id"] == corpus.documents[0].chunks[0].id
    assert "Evidence candidates" in (output / "evidence-candidates.md").read_text(
        "utf-8"
    )

    verification = tmp_path / "verification.json"
    verification.write_text("{}", "utf-8")
    with pytest.raises(ValueError, match="anonymized"):
        import_office_cases(output / "draft-cases.json", corpus, verification)


def test_csv_draft_cli_and_output_guards(corpus, tmp_path):
    """Spreadsheet exports work and drafts never land in tracked folders."""
    source = tmp_path / "cases.csv"
    source.write_text(
        "question,response\nKakšne barve je obrazec?,Moder.\n,prazno\n", "utf-8"
    )
    assert (
        main(
            [
                "draft-office",
                "--input",
                str(source),
                "--corpus",
                str(tmp_path / "corpus.json"),
                "--output",
                str(tmp_path / "csv-draft"),
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "csv-draft" / "intake-report.json").read_text())
    assert report["cases"] == 1 and report["input"]["skipped_rows"] == 1
    with pytest.raises(ValueError, match="data/private"):
        draft_office_cases(source, corpus, REPOSITORY / "evaluation" / "draft")
    with pytest.raises(ValueError, match="office-address"):
        draft_office_cases(tmp_path / "x.mbox", corpus, tmp_path / "other")


def test_import_rejects_remaining_identifiers(corpus, tmp_path):
    """A batch declared anonymized is still checked for obvious identifiers."""
    verification = tmp_path / "verification.json"
    doc = corpus.documents[0]
    verification.write_text(
        json.dumps(
            {
                "ok": True,
                "corpus_id": "fixture",
                "snapshot_id": "fixture-snapshot",
                "mongo_chunks": len(doc.chunks),
                "sources": [
                    {
                        "document_id": doc.source_id,
                        "title": doc.source.title,
                        "source_url": None,
                        "pages": len(doc.pages),
                        "chunks": len(doc.chunks),
                    }
                ],
            }
        ),
        "utf-8",
    )
    case = {
        "id": "fixture-1",
        "question": "Kje je obrazec? Pišite na oseba@example.test",
        "original_response": "Izmišljen odgovor.",
        "reference_answer": "V testni mapi.",
        "answerable": True,
        "expected_status": "evidence_found",
        "family_id": "fixture-1",
        "split": "test",
    }
    source = tmp_path / "input.json"
    source.write_text(
        json.dumps(
            {
                "name": "Synthetic software fixture",
                "data_origin": "real",
                "anonymized": True,
                "cases": [case],
            }
        ),
        "utf-8",
    )
    with pytest.raises(ValueError, match="identifiers remain \\(email\\)"):
        import_office_cases(source, corpus, verification)


def test_question_profile_separates_origins(corpus, tmp_path):
    """Copied wording scores high; paraphrase scores lower; refusals have no evidence."""
    doc = corpus.documents[0]
    ref = passage(doc, doc.chunks[0])
    common = {
        "expected_answer": "Moder.",
        "source_ids": [ref.source_id],
        "supporting_passages": [ref],
        "answerable": True,
        "expected_status": "evidence_found",
    }
    dataset = ControlledDataset(
        name="profile fixture",
        corpus_id="fixture",
        corpus_sha256=corpus_digest(corpus),
        generation_description="Invented test fixture",
        items=[
            ControlledItem(
                id="copied",
                question="Kakšne barve je poskusni obrazec?",
                generation_method="synthetic",
                family_id="a",
                **common,
            ),
            ControlledItem(
                id="paraphrase",
                question="Katero barvo ima tisti papir za vajo?",
                generation_method="paraphrased",
                family_id="b",
                **common,
            ),
            ControlledItem(
                id="none",
                question="Kdo je zmagal na tekmi?",
                expected_answer="Ni podatka.",
                answerable=False,
                expected_status="no_evidence",
                generation_method="manual",
                family_id="c",
            ),
        ],
    )
    assert evidence_overlap("Kakšne barve je poskusni obrazec?", [ref.text]) == 0.5
    assert evidence_overlap("vprašanje", []) is None
    profile = profile_questions(dataset)
    rows = {row["id"]: row for row in profile["items"]}
    assert rows["copied"]["evidence_overlap"] > rows["paraphrase"]["evidence_overlap"]
    assert rows["none"]["evidence_overlap"] is None
    summary = profile["by_origin"]["document_derived"]
    assert summary["n"] == 3 and summary["with_evidence"] == 2
    assert summary["share_answerable"] == round(2 / 3, 4)

    (tmp_path / "dataset.json").write_text(dataset.model_dump_json(), "utf-8")
    output = tmp_path / "profile.json"
    assert (
        main(
            [
                "profile-questions",
                "--dataset",
                str(tmp_path / "dataset.json"),
                "--corpus",
                str(tmp_path / "corpus.json"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text("utf-8"))["overall"]["n"] == 3
    assert "| document_derived |" in output.with_suffix(".md").read_text("utf-8")
