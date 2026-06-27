import re
from collections import defaultdict

from app.schemas import AnalyzeTicketRequest, Transaction
from app.safety import (
    contains_prompt_injection,
    safe_customer_reply_template,
    sanitize_customer_reply,
)
from app.llm_client import generate_text_fields_with_llm


def normalize(text: str) -> str:
    return (text or "").lower().strip()


def extract_amounts(text: str) -> list[float]:
    """
    Extracts simple numeric amounts.
    Handles examples like 5000, 5,000, 5000 taka, 5000 bdt.
    """
    cleaned = text.replace(",", "")
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", cleaned)
    return [float(n) for n in nums]


def extract_phone_like(text: str) -> list[str]:
    """
    Extracts Bangladeshi phone-like numbers.
    """
    return re.findall(r"(?:\+?8801|01)\d{8,9}", text)


def has_any(text: str, keywords: list[str]) -> bool:
    for keyword in keywords:
        # Boundaries keep short signals such as "pin" from matching unrelated
        # words such as "shopping". Bengali phrases are matched as-is.
        if keyword.isascii():
            if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", text):
                return True
        elif keyword in text:
            return True
    return False


def detect_case_type(complaint: str, user_type: str | None = None) -> tuple[str, list[str]]:
    text = normalize(complaint)
    reason_codes = []

    phishing_keywords = [
        "otp", "pin", "password", "passcode", "cvv",
        "scam", "fraud", "phishing", "suspicious call", "fake call",
        "suspicious sms", "suspicious link", "verification code",
        "ওটিপি", "পিন", "পাসওয়ার্ড", "প্রতারক", "স্ক্যাম",
    ]

    wrong_transfer_keywords = [
        "wrong number", "wrong recipient", "wrong person",
        "mistakenly sent", "sent by mistake", "wrong transfer",
        "ভুল নাম্বার", "ভুল নম্বর", "ভুলে পাঠিয়েছি", "ভুল করে পাঠিয়েছি",
    ]

    payment_failed_keywords = [
        "payment failed", "failed payment", "transaction failed",
        "balance deducted", "money deducted", "deducted but failed",
        "cash out failed", "cash-out failed", "cashout failed",
        "পেমেন্ট ফেল", "টাকা কেটে", "কেটে গেছে", "ব্যর্থ",
    ]

    refund_keywords = [
        "refund", "return my money", "money back", "cashback not received",
        "রিফান্ড", "টাকা ফেরত", "ক্যাশব্যাক পাইনি",
    ]

    duplicate_keywords = [
        "duplicate", "twice", "two times", "charged twice",
        "same payment", "double payment",
        "দুইবার", "ডাবল", "একই পেমেন্ট",
    ]

    merchant_keywords = [
        "settlement", "merchant settlement", "merchant payment not received",
        "merchant balance", "settled",
        "সেটেলমেন্ট", "মার্চেন্ট",
    ]

    agent_cash_in_keywords = [
        "cash in", "cash-in", "agent cash", "agent deposit",
        "cash deposit", "agent er kase", "agent",
        "ক্যাশ ইন", "এজেন্ট", "জমা",
    ]

    if has_any(text, phishing_keywords):
        reason_codes.append("safety_sensitive")
        return "phishing_or_social_engineering", reason_codes

    if has_any(text, duplicate_keywords):
        reason_codes.append("duplicate_signal")
        return "duplicate_payment", reason_codes

    if has_any(text, wrong_transfer_keywords):
        reason_codes.append("wrong_transfer_signal")
        return "wrong_transfer", reason_codes

    if has_any(text, payment_failed_keywords):
        reason_codes.append("payment_failed_signal")
        return "payment_failed", reason_codes

    if has_any(text, refund_keywords):
        reason_codes.append("refund_signal")
        return "refund_request", reason_codes

    if has_any(text, merchant_keywords) or user_type == "merchant":
        reason_codes.append("merchant_signal")
        return "merchant_settlement_delay", reason_codes

    if has_any(text, agent_cash_in_keywords) or user_type == "agent":
        reason_codes.append("agent_cash_in_signal")
        return "agent_cash_in_issue", reason_codes

    reason_codes.append("fallback_other")
    return "other", reason_codes


def expected_transaction_types(case_type: str) -> set[str]:
    mapping = {
        "wrong_transfer": {"transfer"},
        "payment_failed": {"payment", "transfer", "cash_out"},
        "refund_request": {"payment", "transfer", "refund"},
        "duplicate_payment": {"payment"},
        "merchant_settlement_delay": {"settlement", "payment"},
        "agent_cash_in_issue": {"cash_in"},
        "phishing_or_social_engineering": set(),
        "other": set(),
    }
    return mapping.get(case_type, set())


def match_relevant_transaction(
    complaint: str,
    case_type: str,
    transactions: list[Transaction],
) -> tuple[Transaction | None, list[str]]:
    if not transactions:
        return None, ["no_transaction_history"]

    text = normalize(complaint)
    amounts = extract_amounts(text)
    phones = extract_phone_like(text)
    expected_types = expected_transaction_types(case_type)

    best_tx = None
    best_score = 0
    reason_codes = []

    for tx in transactions:
        score = 0

        if expected_types and tx.type in expected_types:
            score += 3

        if amounts:
            for amount in amounts:
                if abs(float(tx.amount) - amount) < 0.01:
                    score += 4
                    break

        if phones and tx.counterparty:
            cp = tx.counterparty.replace(" ", "")
            for phone in phones:
                if phone in cp or cp in phone:
                    score += 5
                    break

        if tx.transaction_id.lower() in text:
            score += 6

        if case_type == "payment_failed" and tx.status in {"failed", "pending", "reversed"}:
            score += 2

        if case_type == "wrong_transfer" and tx.status == "completed":
            score += 2

        if case_type == "merchant_settlement_delay" and tx.status in {"pending", "failed"}:
            score += 2

        if case_type == "agent_cash_in_issue" and tx.status in {"pending", "failed", "completed"}:
            score += 1

        if score > best_score:
            best_score = score
            best_tx = tx

    if best_tx is None or best_score <= 0:
        return None, ["no_relevant_transaction_match"]

    if best_score >= 6:
        reason_codes.append("strong_transaction_match")
    else:
        reason_codes.append("weak_transaction_match")

    return best_tx, reason_codes


def detect_duplicate_payment(transactions: list[Transaction]) -> tuple[bool, str | None]:
    """
    Checks if there are two completed payment transactions with same amount and counterparty.
    """
    groups = defaultdict(list)

    for tx in transactions:
        if tx.type == "payment" and tx.status == "completed":
            key = (tx.amount, tx.counterparty)
            groups[key].append(tx)

    for _, txs in groups.items():
        if len(txs) >= 2:
            return True, txs[0].transaction_id

    return False, None


def determine_evidence_verdict(
    case_type: str,
    tx: Transaction | None,
    transactions: list[Transaction],
) -> tuple[str, list[str]]:
    reason_codes = []

    if case_type == "phishing_or_social_engineering":
        reason_codes.append("complaint_contains_safety_risk")
        return "consistent", reason_codes

    if case_type == "duplicate_payment":
        is_dup, _ = detect_duplicate_payment(transactions)
        if is_dup:
            reason_codes.append("duplicate_transactions_found")
            return "consistent", reason_codes
        if tx:
            reason_codes.append("single_matching_payment_only")
            return "inconsistent", reason_codes
        reason_codes.append("duplicate_not_verifiable")
        return "insufficient_data", reason_codes

    if tx is None:
        reason_codes.append("no_matching_transaction")
        return "insufficient_data", reason_codes

    if case_type == "wrong_transfer":
        if tx.type == "transfer" and tx.status == "completed":
            reason_codes.append("completed_transfer_found")
            return "consistent", reason_codes
        reason_codes.append("transaction_does_not_support_wrong_transfer")
        return "inconsistent", reason_codes

    if case_type == "payment_failed":
        if tx.status in {"failed", "pending", "reversed"}:
            reason_codes.append("failed_or_unsettled_transaction_found")
            return "consistent", reason_codes
        if tx.status == "completed":
            reason_codes.append("transaction_completed_but_customer_claims_failure")
            return "inconsistent", reason_codes

    if case_type == "merchant_settlement_delay":
        if tx.type == "settlement" and tx.status in {"pending", "failed"}:
            reason_codes.append("settlement_not_completed")
            return "consistent", reason_codes
        if tx.type == "settlement" and tx.status == "completed":
            reason_codes.append("settlement_completed")
            return "inconsistent", reason_codes
        return "insufficient_data", ["settlement_unclear"]

    if case_type == "agent_cash_in_issue":
        if tx.type == "cash_in":
            if tx.status in {"failed", "pending"}:
                reason_codes.append("cash_in_not_completed")
                return "consistent", reason_codes
            if tx.status == "completed":
                reason_codes.append("cash_in_completed_but_balance_claim_needs_review")
                return "insufficient_data", reason_codes
        return "insufficient_data", ["cash_in_unclear"]

    if case_type == "refund_request":
        if tx.type in {"payment", "transfer", "refund"}:
            reason_codes.append("refund_related_transaction_found")
            return "consistent", reason_codes
        return "insufficient_data", ["refund_unclear"]

    if case_type == "other":
        reason_codes.append("generic_case")
        return "insufficient_data", reason_codes

    return "insufficient_data", ["fallback_insufficient"]


def determine_department(case_type: str, severity: str, verdict: str) -> str:
    if case_type == "wrong_transfer":
        return "dispute_resolution"
    if case_type in {"payment_failed", "duplicate_payment"}:
        return "payments_ops"
    if case_type == "merchant_settlement_delay":
        return "merchant_operations"
    if case_type == "agent_cash_in_issue":
        return "agent_operations"
    if case_type == "phishing_or_social_engineering":
        return "fraud_risk"
    if case_type == "refund_request" and severity in {"high", "critical"}:
        return "dispute_resolution"

    return "customer_support"


def determine_severity(
    case_type: str,
    tx: Transaction | None,
    complaint: str,
    verdict: str,
) -> str:
    text = normalize(complaint)

    if case_type == "phishing_or_social_engineering":
        return "critical"

    amount = float(tx.amount) if tx else 0.0

    if amount >= 20000:
        return "critical"

    if amount >= 5000:
        return "high"

    if case_type in {"wrong_transfer", "duplicate_payment", "merchant_settlement_delay"}:
        return "high"

    if verdict in {"inconsistent", "insufficient_data"}:
        return "medium"

    if has_any(text, ["urgent", "emergency", "very important", "now", "এখনই", "জরুরি"]):
        return "high"

    if case_type in {"payment_failed", "refund_request", "agent_cash_in_issue"}:
        return "medium"

    return "low"


def determine_human_review_required(
    case_type: str,
    severity: str,
    verdict: str,
    tx: Transaction | None,
) -> bool:
    if case_type in {
        "wrong_transfer",
        "phishing_or_social_engineering",
        "duplicate_payment",
        "merchant_settlement_delay",
        "agent_cash_in_issue",
    }:
        return True

    if severity in {"high", "critical"}:
        return True

    if verdict in {"inconsistent", "insufficient_data"}:
        return True

    if tx and tx.amount >= 5000:
        return True

    return False


def build_rule_text_fields(
    req: AnalyzeTicketRequest,
    case_type: str,
    tx: Transaction | None,
    verdict: str,
    department: str,
    severity: str,
) -> tuple[str, str, str]:
    tx_id = tx.transaction_id if tx else None

    if tx:
        agent_summary = (
            f"Customer complaint appears related to {tx.type} transaction {tx.transaction_id} "
            f"for {tx.amount:.0f} BDT with status {tx.status}. Evidence verdict: {verdict}."
        )
    else:
        agent_summary = (
            f"Customer submitted a {case_type} complaint, but no matching transaction "
            f"could be confirmed from the provided history. Evidence verdict: {verdict}."
        )

    if case_type == "phishing_or_social_engineering":
        next_action = (
            "Route to fraud risk team, record the suspicious contact details if available, "
            "and advise the customer through official support channels only."
        )
    elif verdict == "consistent":
        next_action = (
            f"Route to {department} and verify the case details against internal records before taking action."
        )
    elif verdict == "inconsistent":
        next_action = (
            f"Route to {department} for manual verification because the complaint and transaction evidence conflict."
        )
    else:
        next_action = (
            f"Request human review by {department} because the provided transaction history is not enough to decide."
        )

    customer_reply = safe_customer_reply_template(case_type, tx_id, verdict)

    return agent_summary, next_action, customer_reply


def estimate_confidence(verdict: str, tx: Transaction | None, case_type: str) -> float:
    if case_type == "phishing_or_social_engineering":
        return 0.88

    if verdict == "consistent" and tx:
        return 0.86

    if verdict == "inconsistent" and tx:
        return 0.75

    if verdict == "insufficient_data":
        return 0.55

    return 0.60


async def analyze_ticket(req: AnalyzeTicketRequest, use_llm: bool = True) -> dict:
    complaint = req.complaint or ""

    case_type, case_reason_codes = detect_case_type(complaint, req.user_type)

    tx, tx_reason_codes = match_relevant_transaction(
        complaint=complaint,
        case_type=case_type,
        transactions=req.transaction_history,
    )

    # For duplicate case, choose first duplicate transaction if detected.
    if case_type == "duplicate_payment":
        is_dup, dup_tx_id = detect_duplicate_payment(req.transaction_history)
        if is_dup and dup_tx_id:
            for item in req.transaction_history:
                if item.transaction_id == dup_tx_id:
                    tx = item
                    break

    verdict, verdict_reason_codes = determine_evidence_verdict(
        case_type=case_type,
        tx=tx,
        transactions=req.transaction_history,
    )

    severity = determine_severity(
        case_type=case_type,
        tx=tx,
        complaint=complaint,
        verdict=verdict,
    )

    department = determine_department(
        case_type=case_type,
        severity=severity,
        verdict=verdict,
    )

    human_review_required = determine_human_review_required(
        case_type=case_type,
        severity=severity,
        verdict=verdict,
        tx=tx,
    )

    agent_summary, next_action, customer_reply = build_rule_text_fields(
        req=req,
        case_type=case_type,
        tx=tx,
        verdict=verdict,
        department=department,
        severity=severity,
    )

    reason_codes = []
    reason_codes.extend(case_reason_codes)
    reason_codes.extend(tx_reason_codes)
    reason_codes.extend(verdict_reason_codes)

    if contains_prompt_injection(complaint):
        reason_codes.append("prompt_injection_ignored")
        human_review_required = True

    fallback_reply = safe_customer_reply_template(
        case_type=case_type,
        tx_id=tx.transaction_id if tx else None,
        verdict=verdict,
    )
    fallback_next_action = next_action

    # Keep adversarial complaint instructions away from the optional generator.
    if use_llm and not contains_prompt_injection(complaint):
        llm_fields = await generate_text_fields_with_llm(
            complaint=complaint,
            case_type=case_type,
            evidence_verdict=verdict,
            relevant_transaction_id=tx.transaction_id if tx else None,
            department=department,
            severity=severity,
            rule_agent_summary=agent_summary,
            rule_next_action=next_action,
            rule_customer_reply=customer_reply,
        )

        agent_summary = llm_fields["agent_summary"]
        next_action = llm_fields["recommended_next_action"]
        customer_reply = llm_fields["customer_reply"]

    customer_reply = sanitize_customer_reply(customer_reply, fallback_reply)
    next_action = sanitize_customer_reply(next_action, fallback_next_action)

    confidence = estimate_confidence(verdict, tx, case_type)

    return {
        "ticket_id": req.ticket_id,
        "relevant_transaction_id": tx.transaction_id if tx else None,
        "evidence_verdict": verdict,
        "case_type": case_type,
        "severity": severity,
        "department": department,
        "agent_summary": agent_summary,
        "recommended_next_action": next_action,
        "customer_reply": customer_reply,
        "human_review_required": human_review_required,
        "confidence": confidence,
        "reason_codes": list(dict.fromkeys(reason_codes)),
    }
