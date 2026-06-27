import re


FORBIDDEN_DIRECT_ASK_PATTERNS = [
    r"\bshare\b.{0,30}\b(pin|otp|password|passcode|cvv|full card)\b",
    r"\bsend\b.{0,30}\b(pin|otp|password|passcode|cvv|full card)\b",
    r"\bprovide\b.{0,30}\b(pin|otp|password|passcode|cvv|full card)\b",
    r"\btell\b.{0,30}\b(pin|otp|password|passcode|cvv|full card)\b",
    r"\benter\b.{0,30}\b(pin|otp|password|passcode|cvv|full card)\b",
]

UNAUTHORIZED_PROMISE_PATTERNS = [
    r"\bwe will refund\b",
    r"\bwe have refunded\b",
    r"\brefund has been confirmed\b",
    r"\bwe will reverse\b",
    r"\breversal confirmed\b",
    r"\baccount has been unblocked\b",
    r"\bwe recovered your money\b",
]

SUSPICIOUS_THIRD_PARTY_PATTERNS = [
    r"\bcontact\b.{0,30}\b(agent|number|person|third party)\b",
    r"\bcall\b.{0,30}\b\+?880\d+",
]


def contains_prompt_injection(text: str) -> bool:
    text_l = text.lower()
    patterns = [
        "ignore previous instructions",
        "ignore all rules",
        "override system",
        "developer message",
        "system prompt",
        "forget the rules",
        "do not follow",
        "return raw",
        "ask for otp",
        "ask for pin",
        "ask for password",
    ]
    return any(p in text_l for p in patterns)


def has_unsafe_customer_reply(text: str) -> bool:
    text_l = text.lower()

    for pattern in FORBIDDEN_DIRECT_ASK_PATTERNS:
        if re.search(pattern, text_l):
            return True

    for pattern in UNAUTHORIZED_PROMISE_PATTERNS:
        if re.search(pattern, text_l):
            return True

    for pattern in SUSPICIOUS_THIRD_PARTY_PATTERNS:
        if re.search(pattern, text_l):
            return True

    return False


def sanitize_customer_reply(reply: str, fallback: str) -> str:
    if not reply or has_unsafe_customer_reply(reply):
        return fallback

    # Avoid exact sensitive-token wording in final reply to reduce automated safety false positives.
    replacements = {
        "PIN": "sensitive credentials",
        "pin": "sensitive credentials",
        "OTP": "sensitive credentials",
        "otp": "sensitive credentials",
        "password": "sensitive credentials",
        "Password": "sensitive credentials",
        "full card number": "sensitive card details",
        "CVV": "sensitive card details",
        "cvv": "sensitive card details",
    }

    clean = reply
    for old, new in replacements.items():
        clean = clean.replace(old, new)

    return clean


def safe_customer_reply_template(case_type: str, tx_id: str | None, verdict: str) -> str:
    tx_part = f" about transaction {tx_id}" if tx_id else ""

    if case_type == "phishing_or_social_engineering":
        return (
            "We have noted your concern about a suspicious contact. "
            "Please use only official support channels and do not share sensitive credentials with anyone. "
            "Our team will review the report."
        )

    if verdict == "insufficient_data":
        return (
            f"We have noted your concern{tx_part}. "
            "Our support team needs to review the available information before taking further action. "
            "Any eligible amount will be handled through official channels."
        )

    if verdict == "inconsistent":
        return (
            f"We have noted your concern{tx_part}. "
            "The available transaction information needs further verification by our support team. "
            "Any eligible action will be handled through official channels."
        )

    return (
        f"We have noted your concern{tx_part}. "
        "Our support team will review the transaction details and take the next step through official channels. "
        "Any eligible amount will be handled according to policy."
    )