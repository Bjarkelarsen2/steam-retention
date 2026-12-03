"""Regelbaseret aspekt-tagging af engelske Steam-reviews ("main reasons").

Det er en gennemsigtig baseline. I rapporten bør den valideres mod
~300 manuelt labelede reviews (gold labels, flere labellere, Cohen's kappa)
og evt. sammenlignes med en LLM zero-shot-klassifikation på samme aspektliste.
"""
import re

ASPECTS = {
    "bugs_crashes": {
        "label": "Bugs / crashes",
        "terms": [r"\bbugs?\b", r"\bbuggy\b", r"\bcrash(es|ed|ing)?\b", r"\bglitch(es|y)?\b",
                  r"\bbroken\b", r"\bfreez(e|es|ing)\b", r"\bunplayable\b", r"\berror\b"],
    },
    "performance": {
        "label": "Performance / optimering",
        "terms": [r"\bfps\b", r"\blag(gy|s|ging)?\b", r"\bstutter", r"\boptimi[sz]", r"\bframe ?rate\b",
                  r"\bperformance\b", r"\bloading\b"],
    },
    "servers": {
        "label": "Servere / forbindelse",
        "terms": [r"\bservers?\b", r"\bdisconnect", r"\bconnection\b", r"\bping\b", r"\bdesync",
                  r"\bqueue\b", r"\boffline\b", r"\bnetcode\b"],
    },
    "cheaters": {
        "label": "Snyd / cheaters",
        "terms": [r"\bcheat(er|ers|ing|s)?\b", r"\bhack(er|ers|s)?\b", r"\baimbot", r"\banti-?cheat\b",
                  r"\bwallhack"],
    },
    "matchmaking_balance": {
        "label": "Matchmaking / balance",
        "terms": [r"\bmatchmaking\b", r"\bbalanc(e|ed|ing)\b", r"\bnerf(ed|s)?\b", r"\bbuff(ed|s)?\b",
                  r"\bovertuned\b", r"\bmeta\b", r"\bunfair\b", r"\bsbmm\b"],
    },
    "monetization": {
        "label": "Monetisering / pay-to-win",
        "terms": [r"\bpay ?(2|to) ?win\b", r"\bp2w\b", r"\bmicrotransactions?\b", r"\bmtx\b", r"\bgreed(y)?\b",
                  r"\bcash ?grab\b", r"\bbattle ?pass\b", r"\bloot ?box", r"\bpaywall", r"\bcosmetics? (are|is) (too )?expensive"],
    },
    "content": {
        "label": "Mangel på indhold",
        "terms": [r"\bno content\b", r"\black of content\b", r"\bnothing to do\b", r"\brepetitive\b",
                  r"\bgrind(y|ing)?\b", r"\bboring\b", r"\bsame maps?\b", r"\bdead game\b", r"\bempty\b"],
    },
    "updates": {
        "label": "Opdatering ødelagde spillet",
        "terms": [r"\b(last|latest|new|recent) (update|patch)\b", r"\bupdate (ruined|broke|killed)",
                  r"\bpatch (ruined|broke|killed)", r"\bused to be\b", r"\bsince the update\b", r"\brework"],
    },
    "community": {
        "label": "Toxic community",
        "terms": [r"\btoxic\b", r"\bharass", r"\bracis[mt]\b", r"\bgriefer", r"\bflam(e|ing)\b"],
    },
    "price_value": {
        "label": "Pris / værdi",
        "terms": [r"\boverpriced\b", r"\bnot worth\b", r"\bfull price\b", r"\bwait for (a )?sale\b",
                  r"\btoo expensive\b", r"\bwaste of money\b"],
    },
}

# Signaler der altid kræver menneskelig gennemgang (HITL zone 2)
SENSITIVE_TERMS = [
    r"\brefund", r"\blawsuit\b", r"\blawyer\b", r"\bsue\b", r"\bchargeback\b", r"\bscam\b",
    r"\bfraud\b", r"\bbanned?\b", r"\bdata (leak|breach)\b", r"\bseizure", r"\bepilep",
    r"\bsuicid", r"\bkill (myself|yourself)\b", r"\bthreat",
]

_COMPILED = {k: [re.compile(t, re.I) for t in v["terms"]] for k, v in ASPECTS.items()}
_SENSITIVE = [re.compile(t, re.I) for t in SENSITIVE_TERMS]


def tag_aspects(text: str) -> dict:
    text = text or ""
    return {f"asp_{k}": int(any(p.search(text) for p in pats)) for k, pats in _COMPILED.items()}


def sensitive_hits(text: str) -> list:
    text = text or ""
    return [p.pattern for p in _SENSITIVE if p.search(text)]


def aspect_label(col: str) -> str:
    key = col.replace("asp_", "")
    return ASPECTS.get(key, {}).get("label", key)
