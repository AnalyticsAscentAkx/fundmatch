"""The data FundMatch works with."""
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class FundingCall:
    number: str
    title: str
    synopsis: str | None
    foreign_orgs_allowed: bool | None  # None = the call text does not say
    quote: str
    quote_verified: bool
    # Not part of the eligibility rule, but the agent needs them for the link, deadline and ranking.
    id: str | int = ""
    close_date: date | str | None = None
    distance: float = 0.0

    def is_eligible(self, is_us: bool) -> bool | None:
        """True, False, or None when the call does not say if foreign organisations may apply."""
        return True if is_us else self.foreign_orgs_allowed
