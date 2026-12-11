"""GitHub #14: the mis-tag guard can only switch the Planner's security_rule tag OFF (bank/customer/financial
wording with no health word). Free, no network."""
import pytest

from agents import security_rule_kind


@pytest.mark.parametrize("q", [
    "Do we need to encrypt customer account data our bank keeps on servers?",
    "How should a bank protect electronic customer records from hackers?",
    "How do we protect cash handling files from ransomware?",
])
def test_bank_wording_without_a_health_word_turns_the_tag_off(q):
    assert security_rule_kind({"query": q, "fact_kind": "security_rule"}) is False


@pytest.mark.parametrize("q", [
    "safeguard electronic claims data against ransomware",
    "Our billing company holds patient accounts for a bank-owned clinic; how do we protect the patient records from hackers?",
    "keeping electronic PHI safe from hackers",
])
def test_health_or_neutral_wording_keeps_the_tag(q):
    assert security_rule_kind({"query": q, "fact_kind": "security_rule"}) is True
