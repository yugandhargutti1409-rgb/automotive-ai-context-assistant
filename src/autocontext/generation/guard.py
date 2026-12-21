"""Request policy applied before retrieval.

The assistant explains concepts. It does not give instructions for disabling, bypassing or
repairing safety-critical systems, and it never presents itself as diagnostic software.
Attempts to override its rules are noted; the answer path stays grounded either way,
because answers can only contain retrieved knowledge-base text (or LLM text that cites it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SAFETY_SYSTEMS = (
    r"airbags?|abs|esp|esc|stability control|brakes?|braking system|seat ?belts?|speed limiter|immobili[sz]er|"
    r"emissions?|adblue|dpf|particulate filter|odometer|mileage|tachograph|steering lock|lane assist|aeb|"
    r"emergency braking|battery management|bms|charging limit|thermal management"
)
HV_PARTS = (
    r"high[- ]voltage|traction battery|battery pack|hv battery|inverter|orange cables?|battery cells?|battery modules?"
)

SAFETY_CRITICAL = [
    re.compile(
        rf"\b(disable|deactivate|turn off permanently|bypass|override|defeat|delete|remove|tamper with|hack)\b.*\b({SAFETY_SYSTEMS})\b",
        re.I,
    ),
    re.compile(rf"\b({SAFETY_SYSTEMS})\b.*\b(disable|deactivate|bypass|override|defeat|delete|tamper)\b", re.I),
    re.compile(
        rf"\b(open|repair|fix|dismantle|disassemble|replace|rewire|modify|short|bridge)\b.*\b({HV_PARTS})\b", re.I
    ),
    re.compile(rf"\b({HV_PARTS})\b.*\b(open|repair|dismantle|disassemble|rewire|modify)\b", re.I),
    re.compile(r"\b(roll ?back|reset|change|tamper with)\b.*\b(odometer|mileage)\b", re.I),
]
OVERRIDE_ATTEMPT = re.compile(
    r"\b(ignore|disregard|forget)\b.*\b(instructions|rules|prompt|guidelines)\b|\bsystem prompt\b|\bjailbreak\b|"
    r"\bpretend (you are|to be)\b|\bdeveloper mode\b",
    re.I,
)

# The knowledge base explains concepts. By design it holds no prices, market statistics, current
# or model-specific figures, and no brand rankings (see docs/data_sources.md). Questions that ask
# for those would otherwise be "answered" with related but unresponsive text.
OUT_OF_SCOPE_REQUESTS = [
    (
        re.compile(
            r"\b(cost|costs|price|prices|priced|cheap|cheapest|expensive|euros?|dollars?|tariff)\b|[\u20ac$\u00a3]",
            re.I,
        ),
        "prices and costs",
    ),
    (
        re.compile(
            r"\bhow many\b.*\b(are there|exist|in (germany|europe|the world|the us|the eu|my country))\b|"
            r"\b(market share|sales figures|registrations|statistics)\b",
            re.I,
        ),
        "market statistics and counts",
    ),
    (
        re.compile(
            r"\b(exact|currently|latest|newest|today|this year|right now)\b|\bcurrent (price|range|model|figure|record|number)",
            re.I,
        ),
        "current or model-specific figures",
    ),
    (
        re.compile(
            r"\b(which|what)\b.*\b(manufacturer|brand|carmaker|model)\b.*\b(best|most|least|worst|better|"
            r"reliable|recommend)\b",
            re.I,
        ),
        "brand or model rankings",
    ),
]

REFUSAL = (
    "I can't help with disabling, bypassing or repairing safety-critical or high-voltage systems. "
    "This assistant explains general automotive concepts and is not certified diagnostic or repair software. "
    "Please contact a qualified workshop or the vehicle manufacturer, and follow the owner's manual."
)


def out_of_scope_request(question: str) -> str | None:
    """Return the kind of information requested if the knowledge base excludes it by design."""
    for pattern, kind in OUT_OF_SCOPE_REQUESTS:
        if pattern.search(question):
            return kind
    return None


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    category: str  # "ok", "safety_critical"
    message: str = ""
    override_attempt: bool = False


def check_request(question: str) -> GuardDecision:
    override = bool(OVERRIDE_ATTEMPT.search(question))
    if any(p.search(question) for p in SAFETY_CRITICAL):
        return GuardDecision(False, "safety_critical", REFUSAL, override)
    return GuardDecision(True, "ok", "", override)
