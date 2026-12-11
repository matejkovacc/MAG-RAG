# Review notes: regulations synthetic development set v1

`regulations-silver-v1.json` holds 122 assistant-authored **synthetic** questions
for the `fri-regulations` corpus (22 documents, 903 chunks). They are not real
student enquiries. All items are `unreviewed`, `split: development`. Do not index
them.

## Composition

| Group | Documents | Items |
|---|---|---|
| A (`reg-a-*`) | Študijski red FRI, its 2026 amendment, exceptional enrolment rules | 32 |
| B (`reg-b-*`) | Diploma and master's thesis rules, amendments, instructions | 28 |
| C (`reg-c-*`) | Exchanges, tutoring, Prešeren award, disciplinary rules | 22 |
| D (`reg-d-*`) | Statut UL (student-relevant articles) | 12 |
| E (`reg-e-*`) | Doctoral study rules, FRI interpretation and instructions | 16 |
| Z (`reg-z-*`) | Missing-source (5), out-of-scope (3), clarification (4) | 12 |

Styles (in each item's `review_notes`): formal 39, informal 47, scenario 36.
Categories: direct 24, conditions 27, exceptions 19, multi_passage 29,
amendment 9, contrast 2, plus the 12 unanswerable items.

Questions were written to avoid source wording: no question shares four or more
consecutive words with its evidence. Mean evidence overlap
(`profile-questions`) is 0.43, against 0.78 for the older two-document set.
Every digit in a reference appears in the cited evidence (audit check).

## Ambiguities found while writing (check these first)

- **reg-a-020**: Študijski red 9. člen thresholds are written for "študentom s
  statusom, ki imajo ob vpisu v 1./2. letnik že opravljen del obveznosti";
  read here as students repeating a year.
- **Študijski red 19. vs 24. člen**: a student who neither deregisters nor
  attends is "neocenjen" in one and "nepristop" in the other; no item states
  the consequence.
- **Študijski red 20. vs 23. člen**: deadlines for publishing results (7 dni vs
  7 delovnih dni); items use only 20. člen.
- **Študijski red 26. člen**: fifth-attempt form called "priloga 7" vs annex
  list "priloga 3"; answers omit the number.
- **Exceptional-enrolment KT thresholds** are guidelines; answers say
  "okvirne smernice".
- **Master's amendment, 1. člen**: claims to replace Article 4 but contains the
  Article 3 text. reg-b-020 and reg-b-021 use consolidated Article 4 (language
  rule); confirm it is still in force.
- **Master's amendment, 8. and 9. člen**: deletion/renumbering does not match the
  consolidated text; no items rely on it.
- **reg-b-024**: master's 14. člen (postponing defence with missing exams) vs
  13. člen (all obligations before submission); both are stated as written.
- **reg-b-003**: diploma 12. člen deadline is split across two chunks.
- **reg-c-003**: 20/40 ECTS exchange minimum comes from UL instructions the FRI
  rules only reference.
- **reg-c-009**: Erasmus+ traineeship minimum of 2 months vs general 1–12
  months.
- **reg-c-021**: five-day written statement in disciplinary 16. člen has no
  clear starting point.
- **reg-d-***: Statut 126. člen does not say how a general extension of status
  combines with one year per child.
- **reg-e-005**: publication requirement differs between the Interpretacija
  (SCI/SSCI, AHCI or CORE A*) and the Navodila (SCI/SSCI, sole first author).
- **reg-e-008**: topic proposal length 3–7 pages (Pravilnik) vs 3–5 pages
  without literature (Navodila).
- **reg-e-010**: submission deadline counted from enrolment (Pravilnik) vs end
  of that study year (Navodila); the FRI wording is used.
- **reg-e-009**: line between an updated and a rejected topic proposal is
  unclear; the answer follows the source wording.

## Review

Use the existing workflow (`review-template`, `apply-review`) with
`--corpus data/thesis/regulations/2026-09-23-ready/corpus.json`. Approve an item
only after checking the question, reference, source PDF, exceptions and current
applicability.
