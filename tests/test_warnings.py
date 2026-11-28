import os

from appfraud.warnings.generate import build_warning


def test_template_warning_is_uncertain_and_offline(monkeypatch):
    monkeypatch.delenv("WARNING_LLM", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def _explode(*_args, **_kwargs):
        raise AssertionError("template mode must not open a network call")

    monkeypatch.setattr("urllib.request.urlopen", _explode)
    text, source = build_warning(
        decision="hold",
        reasons=[
            {
                "direction": "increases_risk",
                "text": "Confirmation of Payee found no match on the account name.",
            }
        ],
        amount_gbp=4200,
        suggested_typology="impersonation_police_bank",
        typology_confidence=0.62,
    )
    assert source == "template"
    assert text is not None
    lowered = text.lower()
    assert "could be a scam" in lowered
    assert "this is a scam" not in lowered
    assert "!" not in text
    assert "prompt to check" in lowered
    assert "safe account" in lowered
    assert "£4,200.00" in text

    allowed, allowed_source = build_warning(
        decision="allow",
        reasons=[],
        amount_gbp=20,
        suggested_typology=None,
        typology_confidence=None,
    )
    assert allowed is None
    assert allowed_source is None
    assert "OPENAI_API_KEY" not in os.environ
