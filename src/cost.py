"""Cost-of-error: forventet profit af at svare en reviewer (developer response).

Notation (pr. reviewer):
  p      kalibreret sandsynlighed for churn
  gamma  sandsynlighed for at et svar faktisk holder på en churner
  V      værdi af en fastholdt spiller (fx forventet fremtidigt forbrug, DKK)
  c      omkostning ved at svare (medarbejdertid + LLM)
  d      ekstra omkostning ved et unødigt svar (falsk positiv: tid, risiko for
         at et offentligt svar trækker negativ opmærksomhed)

Forventet profit ved at svare:
  EP = p*gamma*V - c - (1-p)*d
Svar hvis EP > 0  <=>  p > (c + d) / (gamma*V + d)
"""
import numpy as np


def expected_profit(p, V, gamma, c, d):
    p = np.asarray(p, dtype=float)
    return p * gamma * V - c - (1 - p) * d


def optimal_threshold(V, gamma, c, d):
    denom = gamma * V + d
    return float(np.clip((c + d) / denom, 0, 1)) if denom > 0 else 1.0


def realized_profit(y, contact, V, gamma, c, d):
    """Realiseret (forventet) profit på et testsæt med kendte labels."""
    y = np.asarray(y); contact = np.asarray(contact, dtype=bool)
    tp = (y == 1) & contact
    fp = (y == 0) & contact
    return float(tp.sum() * (gamma * V - c) - fp.sum() * (c + d))


def profit_curve(y, p, V, gamma, c, d):
    """Profit som funktion af andel kontaktede, når man kontakter i faldende p."""
    y = np.asarray(y); p = np.asarray(p)
    order = np.argsort(-p)
    ys = y[order]
    gain = np.where(ys == 1, gamma * V - c, -(c + d))
    cum = np.concatenate([[0.0], np.cumsum(gain)])
    frac = np.arange(len(cum)) / len(ys)
    return frac, cum


def max_profit(y, p, V, gamma, c, d):
    frac, cum = profit_curve(y, p, V, gamma, c, d)
    i = int(np.argmax(cum))
    return float(cum[i]), float(frac[i])
