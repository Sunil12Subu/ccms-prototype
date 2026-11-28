"""
Decision logic: who must answer, which department files the counter affidavit,
how sure we are, and whether a human must look.

Order of trust (learned from the data, see README "What the data showed"):
  party      - respondent types from the knowledge base; the ML model only
               decides when the respondent list is mixed.
  department - a department named by the first State respondent, then the
               department implied by that officer/body, then the ML model on
               the prayer. Later respondents are never used: in the data they
               are formal parties and were wrong 28 times out of 28.
"""
from .extract import Petition
from . import kb
from .model import TextModels, features

PARTY_NAME = {"STATE": "State", "CENTRAL": "Central", "PRIVATE": "Private"}
REVIEW_BELOW = 0.80  # set from the grouped-CV calibration in scripts/evaluate.py


def classify(pet: Petition, models: TextModels) -> dict:
    review_reasons = list(pet.problems)
    resp = pet.respondents
    types = [kb.respondent_type(r) for r in resp]
    known = [t for t in types if t != "UNKNOWN"]
    x = features(pet.subject, resp)
    ml_party, ml_party_p = models.predict_party(x)

    # ---------------- party ----------------
    if not known:
        party, conf_p = ml_party, min(ml_party_p, 0.5)
        review_reasons.append("could not identify any respondent")
        basis = "model only"
    elif len(set(known)) == 1 or known[0] == "STATE":
        # One kind of respondent, or the Government is respondent 1.
        party = PARTY_NAME[known[0]]
        conf_p = 0.98 if ml_party == party else 0.75
        basis = f"respondent 1 is {party}" if len(set(known)) > 1 else f"all respondents are {party}"
        if ml_party != party:
            review_reasons.append(f"model reads the prayer as {ml_party}")
    elif known[0] == "CENTRAL" and "STATE" not in known:
        # Union body first, only private parties after it (Central 27 of 29 in the data).
        party = "Central"
        conf_p = 0.95 if ml_party == party else 0.75
        basis = "respondent 1 is a Union body; later respondents are private"
        if ml_party != party:
            review_reasons.append(f"model reads the prayer as {ml_party}")
    elif known[0] == "PRIVATE" and "STATE" in known:
        # CCMS's own labels are split ~50/50 here, even for identical prayers.
        party = ml_party if ml_party in ("State", "Private") else "State"
        conf_p = min(ml_party_p, 0.6)
        basis = "private respondent 1, Government later in the list"
        review_reasons.append("private party is respondent 1 and the Government is a later respondent")
    else:
        # Central first with State/Private later, or Private first with Central later.
        present = {PARTY_NAME[t] for t in known}
        party = ml_party if ml_party in present else PARTY_NAME[known[0]]
        conf_p = ml_party_p * 0.9
        basis = "mixed respondents, decided on the prayer"
        if "STATE" in known and "CENTRAL" in known:
            # Labels split ~2:1 here; in practice both may have to file a counter.
            review_reasons.append("Union and State Government are both respondents")

    # ---------------- department ----------------
    department, conf_d, dept_from, dept_from_subject = None, 1.0, None, False
    if party == "State":
        idx = next((i for i, t in enumerate(types) if t == "STATE"), None)
        first_state = resp[idx] if idx is not None else ""
        named = kb.named_department(first_state, pet.subject) if first_state else None
        office = kb.office_department(first_state) if first_state else None
        ml_dept, ml_dept_p = models.predict_dept(x)
        if named:
            department, dept_from = named, idx
            conf_d = 0.97 if ml_dept == named else 0.85
        elif office:
            department, dept_from = office, idx
            conf_d = 0.95 if ml_dept == office else 0.75
        elif kb.subject_department(pet.subject):
            department = kb.subject_department(pet.subject)
            agrees = ml_dept == department
            conf_d = 0.9 if agrees else (0.75 if ml_dept_p > 0.5 else 0.85)
            dept_from_subject = True
        else:
            department, conf_d = ml_dept, ml_dept_p
            review_reasons.append("no department named; inferred from the prayer by the model")
        if department != ml_dept and conf_d < 0.9:
            review_reasons.append(f"model suggests {ml_dept}")

    confidence = round(conf_p * conf_d, 2)
    if confidence < REVIEW_BELOW and not review_reasons:
        review_reasons.append("low confidence")

    # ---------------- evidence ----------------
    evidence = []
    mixed = len(set(known)) > 1 and known[0] != "STATE"
    if mixed:
        # The decision rested on the whole list, so show the whole list.
        evidence += [f"Respondent {i}: {r}" for i, r in enumerate(resp[:5], 1)]
    else:
        decisive = dept_from if dept_from is not None else (0 if resp else None)
        if decisive is not None:
            evidence.append(f"Respondent {decisive + 1}: {resp[decisive]}")
    if pet.prayer:
        evidence.append(f"Prayer: {pet.prayer}")

    reason = basis if party != "State" else (
        f"{basis}; department " + ("named in the cause title" if dept_from is not None and named
                                   else "implied by the officer/body" if dept_from is not None
                                   else "matched to the subject of the prayer" if dept_from_subject
                                   else "predicted from the prayer by the model"))
    return {
        "party": party,
        "department": department,
        "confidence": confidence,
        "needs_review": bool(review_reasons) or confidence < REVIEW_BELOW,
        "evidence": " | ".join(evidence),
        "reason": reason + (f" - review: {'; '.join(review_reasons)}" if review_reasons else ""),
    }
