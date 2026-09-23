"""Hybrid verification: fusing proactive watermark evidence with reactive detection.

This is the component that makes the framework a hybrid method in the sense of
the project objective -- an integration of several computer-vision techniques
(wavelet analysis, algebraic singular-value embedding, cryptographic chaining
and learned convolutional discrimination) into one decision procedure.

Decision logic
--------------
Three evidence sources are available for a given piece of content:

  W  watermark evidence   -- fraction of blocks whose pooled Hamming statistic
                             exceeds the tamper threshold. Available only when
                             the content carries a recoverable watermark.
  T  temporal evidence    -- hash-chain break rate. Available only when chain
                             metadata accompanies the content.
  R  reactive evidence    -- learned detector score. Always available.

The verifier first establishes *provenance state*:

  ATTESTED     watermark recovered with low BER -> W and T are meaningful
  UNATTESTED   no recoverable watermark          -> only R is meaningful
  DEGRADED     watermark present but BER high    -> W is unreliable; R weighted up

and then combines the available evidence accordingly. Reporting the provenance
state alongside the score matters: "no attestation" is not evidence of
manipulation, and a verifier that conflates the two would let an adversary
discredit authentic unwatermarked footage simply by pointing at a missing
watermark.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, Optional


class Provenance(str, Enum):
    ATTESTED = "attested"
    DEGRADED = "degraded"
    UNATTESTED = "unattested"


@dataclass
class Verdict:
    provenance: str
    score: float                 # P(content semantically altered), in [0, 1]
    label: str                   # "authentic" | "tampered" | "inconclusive"
    watermark_evidence: Optional[float]
    temporal_evidence: Optional[float]
    reactive_evidence: Optional[float]
    rationale: str

    def as_dict(self) -> Dict:
        return asdict(self)


@dataclass
class FusionConfig:
    ber_attested: float = 0.08      # BER below this -> watermark trustworthy
    ber_degraded: float = 0.25      # BER above this -> no usable watermark
    w_weight: float = 0.6           # weight on watermark evidence when attested
    t_weight: float = 0.25          # weight on temporal evidence when available
    r_weight: float = 0.15          # weight on reactive evidence when attested
    decide_at: float = 0.5
    inconclusive_band: float = 0.10  # +/- band around `decide_at`


def classify_provenance(ber: Optional[float], cfg: FusionConfig) -> Provenance:
    if ber is None:
        return Provenance.UNATTESTED
    if ber <= cfg.ber_attested:
        return Provenance.ATTESTED
    if ber >= cfg.ber_degraded:
        return Provenance.UNATTESTED
    return Provenance.DEGRADED


def fuse(watermark_tamper_rate: Optional[float],
         chain_break_rate: Optional[float],
         reactive_score: Optional[float],
         ber: Optional[float],
         cfg: Optional[FusionConfig] = None) -> Verdict:
    """Combine the available evidence into a single verdict."""
    cfg = cfg or FusionConfig()
    prov = classify_provenance(ber, cfg)

    terms, weights, notes = [], [], []

    if prov is Provenance.ATTESTED:
        if watermark_tamper_rate is not None:
            # A small flagged fraction already indicates a localised edit, so
            # the mapping saturates quickly rather than scaling linearly.
            terms.append(min(1.0, watermark_tamper_rate / 0.05))
            weights.append(cfg.w_weight)
            notes.append("watermark")
        if chain_break_rate is not None:
            terms.append(min(1.0, chain_break_rate / 0.02))
            weights.append(cfg.t_weight)
            notes.append("hash chain")
        if reactive_score is not None:
            terms.append(reactive_score)
            weights.append(cfg.r_weight)
            notes.append("reactive")
        rationale = ("watermark recovered; decision led by proactive evidence ("
                     + ", ".join(notes) + ")")
    elif prov is Provenance.DEGRADED:
        if watermark_tamper_rate is not None:
            terms.append(min(1.0, watermark_tamper_rate / 0.05))
            weights.append(0.3)
        if chain_break_rate is not None:
            terms.append(min(1.0, chain_break_rate / 0.02))
            weights.append(0.2)
        if reactive_score is not None:
            terms.append(reactive_score)
            weights.append(0.5)
        rationale = ("watermark degraded (heavy processing or removal attack); "
                     "reactive evidence weighted up")
    else:
        if reactive_score is not None:
            terms.append(reactive_score)
            weights.append(1.0)
        rationale = ("no attestation present; reactive evidence only -- absence "
                     "of a watermark is not evidence of manipulation")

    if not terms:
        return Verdict(prov.value, float("nan"), "inconclusive",
                       watermark_tamper_rate, chain_break_rate, reactive_score,
                       "no evidence available")

    score = float(np.average(terms, weights=weights))
    if abs(score - cfg.decide_at) < cfg.inconclusive_band and prov is not Provenance.ATTESTED:
        label = "inconclusive"
    else:
        label = "tampered" if score >= cfg.decide_at else "authentic"

    return Verdict(prov.value, score, label, watermark_tamper_rate,
                   chain_break_rate, reactive_score, rationale)


import numpy as np  # noqa: E402  (placed after dataclasses for readability)
