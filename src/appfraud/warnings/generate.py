"""Customer-facing warning copy.

The default writer is a template so the product runs with no API key and no
model download. Set WARNING_LLM=openai (and OPENAI_API_KEY) or WARNING_LLM=hf
(and WARNING_HF_MODEL, plus an optional transformers install) to rewrite the
same facts. If that call fails, the template is returned instead.

Copy is deliberately uncertain: a high score is a reason to check, not a
finding that the customer or the payee has done something dishonest.
"""

from __future__ import annotations

import json
import os
import urllib.request

TYPOLOGY_BLURBS: dict[str, str] = {
    "purchase": (
        "A common purchase scam asks for a bank transfer for goods, tickets, or a rental "
        "that never arrives."
    ),
    "investment": (
        "Investment scams often start with a small payment and then ask for more, "
        "sometimes after showing a profit that is not real."
    ),
    "romance": (
        "Romance scams build trust with someone you have not met in person, then ask "
        "for money for a crisis, travel, or an investment."
    ),
    "impersonation_police_bank": (
        "The police and your bank will not ask you to move money to a safe account, "
        "or to keep a transfer secret."
    ),
    "impersonation_other": (
        "Scammers also pretend to be HMRC, a solicitor, a delivery firm, or a relative "
        "who needs help urgently."
    ),
    "invoice_mandate": (
        "Invoice and mandate scams send a bill that looks like a supplier you know, "
        "but the account number has been changed. Check changes using a phone number "
        "you already have on file."
    ),
    "ceo": (
        "CEO fraud is an urgent payment request that appears to come from a senior "
        "colleague and skips the usual approval process."
    ),
    "advance_fee": (
        "Advance-fee scams ask for an up-front payment to unlock a refund, loan, prize, "
        "job, or other payout."
    ),
}

TYPOLOGY_CONFIDENCE_MIN = 0.34

_SYSTEM = (
    "You write short UK bank warnings about a Faster Payment the customer is about "
    "to send. Use only the facts you are given. Plain British English, short sentences, "
    "no exclamation marks, no accusations. Say the payment could be a scam and that "
    "the message is a prompt to check, not a finding. Do not invent a phone call, "
    "a website, or a loss amount."
)


def _gbp(amount: float) -> str:
    return f"£{amount:,.2f}"


def template_warning(
    *,
    decision: str,
    reasons: list[dict],
    amount_gbp: float,
    suggested_typology: str | None,
    typology_confidence: float | None,
) -> str | None:
    if decision == "allow":
        return None
    if decision == "hold":
        intro = "We've paused this payment so you can check it. It looks unusual and could be a scam."
    else:
        intro = "This payment looks unusual and could be a scam. Please read this before you send the money."

    upward = [r for r in reasons if r.get("direction") == "increases_risk" and r.get("text")]
    lines = [f"- {r['text']}" for r in upward[:3]]
    if not lines:
        lines = ["- The pattern of this payment is unusual compared with your recent payments."]

    if (
        suggested_typology
        and suggested_typology in TYPOLOGY_BLURBS
        and typology_confidence is not None
        and typology_confidence >= TYPOLOGY_CONFIDENCE_MIN
    ):
        hint = (
            "The closest scam pattern this resembles is "
            f"{suggested_typology.replace('_', ' ')}. {TYPOLOGY_BLURBS[suggested_typology]} "
            "That is a hint for what to check, not a finding."
        )
    else:
        hint = (
            "The payment pattern is unusual. That does not by itself mean the payee is dishonest."
        )

    return "\n".join(
        [
            intro,
            "",
            f"You asked to send {_gbp(amount_gbp)}.",
            "",
            "We noticed:",
            *lines,
            "",
            hint,
            "",
            "What to do:",
            "Check the payee using a phone number or website you already know, not one from a "
            "message, email, or advert. If someone is rushing you, stop. You can call your bank "
            "on the number on the back of your card.",
            "",
            "This warning is a prompt to check. It is not a finding that this payment is a scam.",
        ]
    )


def _acceptable_llm_text(text: str) -> bool:
    cleaned = " ".join(text.split())
    if len(cleaned) < 40 or len(cleaned) > 1200:
        return False
    lower = cleaned.lower()
    if "this is a scam" in lower:
        return False
    if "!" in cleaned:
        return False
    return "scam" in lower


def _openai_rewrite(prompt: str) -> str | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 320,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))
    text = payload["choices"][0]["message"]["content"]
    return str(text).strip()


def _hf_rewrite(prompt: str) -> str | None:
    model_name = os.environ.get("WARNING_HF_MODEL", "").strip()
    if not model_name:
        return None
    from transformers import pipeline

    generator = pipeline("text2text-generation", model=model_name)
    result = generator(prompt[:1500], max_new_tokens=220)
    return str(result[0]["generated_text"]).strip()


def build_warning(
    *,
    decision: str,
    reasons: list[dict],
    amount_gbp: float,
    suggested_typology: str | None,
    typology_confidence: float | None,
) -> tuple[str | None, str | None]:
    """Return (warning text, source). Source is template, llm, or None when allowed."""
    template = template_warning(
        decision=decision,
        reasons=reasons,
        amount_gbp=amount_gbp,
        suggested_typology=suggested_typology,
        typology_confidence=typology_confidence,
    )
    if template is None:
        return None, None

    mode = os.environ.get("WARNING_LLM", "").strip().lower()
    if mode in {"", "0", "false", "off", "template"}:
        return template, "template"

    prompt = (
        "Rewrite this bank warning. Keep every factual point. Do not add facts.\n\n" + template
    )
    try:
        if mode in {"openai", "1", "true"}:
            rewritten = _openai_rewrite(prompt)
        elif mode == "hf":
            rewritten = _hf_rewrite(prompt)
        else:
            rewritten = None
    except Exception:
        rewritten = None

    if rewritten and _acceptable_llm_text(rewritten):
        return rewritten, "llm"
    return template, "template"
