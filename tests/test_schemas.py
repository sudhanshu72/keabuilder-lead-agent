"""
Schema sanity tests. These don't hit the LLM; they only validate that the
Pydantic shapes work the way the rest of the code expects them to.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas import IntentClassification, LeadInfo


def test_lead_info_defaults_to_all_none() -> None:
    info = LeadInfo()
    assert info.name is None
    assert info.email is None
    assert info.business_type is None


def test_intent_classification_minimal() -> None:
    obj = IntentClassification(intent="interested", confidence=0.8)
    assert obj.intent == "interested"
    assert obj.confidence == 0.8
    assert isinstance(obj.extracted_info, LeadInfo)


def test_intent_classification_with_extracted_info() -> None:
    obj = IntentClassification(
        intent="ready_to_book",
        confidence=0.95,
        extracted_info=LeadInfo(
            name="Asha Patel",
            email="asha@example.com",
            business_type="real estate agent",
        ),
        rationale="explicit booking request",
    )
    assert obj.extracted_info.name == "Asha Patel"
    assert obj.extracted_info.email == "asha@example.com"


@pytest.mark.parametrize("bad_value", [-0.1, 1.5, 2.0])
def test_confidence_must_be_in_unit_interval(bad_value: float) -> None:
    with pytest.raises(ValidationError):
        IntentClassification(intent="interested", confidence=bad_value)


def test_invalid_intent_rejected() -> None:
    with pytest.raises(ValidationError):
        IntentClassification(intent="not_a_real_intent", confidence=0.5)
