"""LLM-udkast til offentlige developer responses + automatisk faktatjek.

Bruger Claude via Anthropic API, hvis ANTHROPIC_API_KEY er sat. Ellers laves
et skabelonbaseret udkast, så prototypen altid virker.
"""
import os
import re

from aspects import ASPECTS

DEFAULT_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You draft OFFICIAL developer responses to Steam user reviews for a game studio's community team.
A human community manager will review, edit and approve every draft before it is posted publicly.

Rules (policy):
- Write in English, 50-110 words, plain text, no markdown, no emojis, no sign-off name.
- Acknowledge the player's specific concerns in your own words. Be calm and non-defensive.
- Never argue with or refute the player's opinion.
- Only state facts that appear in FACTS. Never invent patch dates, version numbers, features or fixes.
- Do not promise fixes, timelines, refunds, compensation, free items or keys.
- If a KNOWN ISSUE matches the complaint, you may say the team is aware and describe its status exactly as given.
- If a SUPPORT CHANNEL is given, invite the player to use it for account-specific problems.
- Never mention risk scores, models, churn, or that the reply was drafted by AI.
Return only the response text."""


def build_facts(row, known_issues=None, support_channel=""):
    aspects = [ASPECTS[c[4:]]["label"] for c in ASPECTS_COLS(row) if row.get(c, 0) == 1]
    return {
        "game": row.get("app_name", ""),
        "recommended": bool(row.get("voted_up", 0)),
        "playtime_hours_at_review": round(float(row.get("author_playtime_at_review", 0) or 0) / 60, 1),
        "review_text": str(row.get("review", ""))[:2500],
        "detected_topics": aspects,
        "known_issues": known_issues or [],
        "support_channel": support_channel,
    }


def ASPECTS_COLS(row):
    return [f"asp_{k}" for k in ASPECTS if f"asp_{k}" in row]


def _facts_block(f):
    ki = "\n".join(f"- {k.get('topic','')}: {k.get('status','')}" for k in f["known_issues"]) or "- none"
    return (f"GAME: {f['game']}\nRECOMMENDED: {'yes' if f['recommended'] else 'no'}\n"
            f"PLAYTIME AT REVIEW: {f['playtime_hours_at_review']} hours\n"
            f"DETECTED TOPICS: {', '.join(f['detected_topics']) or 'none'}\n"
            f"KNOWN ISSUES (official status):\n{ki}\n"
            f"SUPPORT CHANNEL: {f['support_channel'] or 'none'}\n\nREVIEW:\n\"\"\"{f['review_text']}\"\"\"")


def llm_available():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def draft_with_claude(facts, model=DEFAULT_MODEL, tone=""):
    import anthropic
    client = anthropic.Anthropic()
    user = "FACTS:\n" + _facts_block(facts)
    if tone:
        user += f"\n\nEXTRA INSTRUCTION FROM COMMUNITY MANAGER: {tone}"
    msg = client.messages.create(model=model, max_tokens=400, system=SYSTEM_PROMPT,
                                 messages=[{"role": "user", "content": user}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


TEMPLATE_LINES = {
    "Bugs / crashes": "We're sorry the crashes and bugs have been getting in the way of your sessions.",
    "Performance / optimering": "Thanks for flagging the performance problems - smooth framerates matter a lot to us too.",
    "Servere / forbindelse": "Disconnects and server trouble are really frustrating, and we appreciate you reporting them.",
    "Snyd / cheaters": "Running into cheaters ruins matches, and we understand why that drove you away.",
    "Matchmaking / balance": "We hear you on matchmaking and balance - this kind of feedback directly informs our tuning.",
    "Monetisering / pay-to-win": "We understand your concerns about monetization and how it affects fairness.",
    "Mangel på indhold": "We get that the game can feel repetitive once you've seen what's there.",
    "Opdatering ødelagde spillet": "We're sorry the recent changes made the game less fun for you.",
    "Toxic community": "Nobody should be harassed in our matches, and we're sorry that was your experience.",
    "Pris / værdi": "We understand the game didn't feel worth the price for you.",
}


def draft_template(facts):
    topics = facts["detected_topics"]
    lines = [TEMPLATE_LINES[t] for t in topics[:2] if t in TEMPLATE_LINES]
    if not lines:
        lines = ["Thank you for taking the time to share your experience."]
    issues = facts["known_issues"]
    if issues:
        k = issues[0]
        lines.append(f"The team is aware of the {k.get('topic','issue').lower()} problem: {k.get('status','')}")
    else:
        lines.append("We've passed your feedback on to the team.")
    if facts["support_channel"]:
        lines.append(f"If you're still having trouble, please reach out via {facts['support_channel']} so we can look at your case directly.")
    return " ".join(lines)


def generate_draft(facts, use_llm=True, tone=""):
    if use_llm and llm_available():
        try:
            return draft_with_claude(facts, tone=tone), "Claude"
        except Exception as e:  # netværk, nøgle, model-navn ...
            return draft_template(facts), f"Skabelon (LLM-fejl: {type(e).__name__})"
    return draft_template(facts), "Skabelon"


PROMISE_PATTERNS = [r"\bwill (be )?(fix|fixed|patch|patched|resolve|resolved)\b", r"\bguarantee", r"\bnext (week|month|patch|update)\b",
                    r"\brefund", r"\bcompensat", r"\bfree (item|skin|key|dlc|copy)", r"\bsoon\b", r"\bpromise"]


def grounding_check(draft, facts):
    """Simple automatiske tjek. Returnerer liste af advarsler (tom = OK)."""
    warnings = []
    words = len(draft.split())
    if words > 130:
        warnings.append(f"For langt ({words} ord; politik: maks. ~110).")
    if words < 20:
        warnings.append(f"Meget kort ({words} ord).")
    for p in PROMISE_PATTERNS:
        if re.search(p, draft, re.I):
            warnings.append(f"Mulig løfte/kompensation: '{re.search(p, draft, re.I).group(0)}'")
    allowed = " ".join([facts["review_text"], facts["support_channel"]] +
                       [f"{k.get('topic','')} {k.get('status','')}" for k in facts["known_issues"]])
    for num in set(re.findall(r"\b\d+(?:\.\d+)*\b", draft)):
        if num not in allowed:
            warnings.append(f"Tal/version '{num}' findes ikke i fakta - tjek at det ikke er opdigtet.")
    if re.search(r"\b(AI|model|churn|risk score|algorithm)\b", draft, re.I):
        warnings.append("Nævner AI/model/risiko - må ikke stå i et offentligt svar.")
    return warnings


def edit_distance_words(a, b):
    """Normaliseret Levenshtein på ordniveau (0 = uændret, 1 = helt omskrevet)."""
    x, y = a.split(), b.split()
    if not x and not y:
        return 0.0
    prev = list(range(len(y) + 1))
    for i, wx in enumerate(x, 1):
        cur = [i] + [0] * len(y)
        for j, wy in enumerate(y, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wx != wy))
        prev = cur
    return prev[-1] / max(len(x), len(y))
