"""The eligibility rule: may this organisation apply?"""
from fundmatch.models import FundingCall


def make_call(foreign_orgs_allowed: bool | None) -> FundingCall:
    return FundingCall(number="PA-1", title="A call", synopsis="", foreign_orgs_allowed=foreign_orgs_allowed,
                       quote="", quote_verified=False)


def test_us_organisation_is_eligible_even_if_foreign_ones_are_not():
    # given a call closed to foreign organisations
    call = make_call(foreign_orgs_allowed=False)
    # when a US organisation asks
    result = call.is_eligible(is_us=True)
    # then it may apply
    assert result is True


def test_non_us_organisation_is_eligible_when_allowed():
    # given a call open to foreign organisations
    call = make_call(foreign_orgs_allowed=True)
    # when a non-US organisation asks
    result = call.is_eligible(is_us=False)
    # then it may apply
    assert result is True


def test_non_us_organisation_is_not_eligible_when_not_allowed():
    # given a call closed to foreign organisations
    call = make_call(foreign_orgs_allowed=False)
    # when a non-US organisation asks
    result = call.is_eligible(is_us=False)
    # then it may not apply
    assert result is False


def test_non_us_organisation_gets_none_when_the_rule_is_unknown():
    # given a call that does not say whether foreign organisations may apply
    call = make_call(foreign_orgs_allowed=None)
    # when a non-US organisation asks
    result = call.is_eligible(is_us=False)
    # then the answer is "unknown", not yes or no
    assert result is None
