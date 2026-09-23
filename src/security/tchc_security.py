"""Security accounting for the Temporal Consistency Hash Chain (TCHC).

Reviewers correctly observed that the collision bound of full SHA-256 cannot be
transferred to a verifier that ultimately compares a *truncated* tag recovered
from a noisy watermark channel. This module separates the five distinct security
components and computes the bound that actually applies to the implemented
verifier.

Layers, in the order an attack must defeat them
-----------------------------------------------
L1  Hash-chain security (full SHA-256).
    Chain link h_t = SHA256(h_{t-1} || pHash(Y_t) || t || nonce_t). Producing a
    second preimage of a *full* link costs ~2^256; a birthday collision on full
    links costs ~2^128. This layer is NOT the binding constraint.

L2  Perceptual-hash robustness (pHash).
    pHash is deliberately *not* collision resistant: perceptually similar frames
    are mapped to equal digests by design, which is what makes the chain stable
    under benign transcoding. The security consequence is that any manipulation
    that leaves pHash unchanged is invisible to the chain. The operative
    quantity is therefore the pHash sensitivity margin, measured empirically
    (see experiments/exp02), not a cryptographic bound.

L3  Truncation to an n-bit tag (n = 64 in the reference implementation).
    Only n bits of h_t are carried in the watermark. Against the verifier, a
    forged frame passes if its recomputed tag matches the embedded one, so
    guessing costs 2^n and a birthday collision over freely chosen content
    costs 2^(n/2). This is the layer that dominates.

L4  Watermark extraction errors.
    The tag is recovered from a lossy channel. If the verifier accepts up to d
    bit mismatches to absorb that noise, the false-accept probability inflates
    from 2^-n to (sum_{i<=d} C(n,i)) / 2^n. Tolerating extraction noise is
    therefore paid for directly in security bits -- the central trade-off the
    revised design removes by using an error-correcting code and then requiring
    an exact match (d = 0).

L5  Deliberate adversarial collisions.
    An adversary who may choose both the replacement content and the frame it
    replaces mounts a birthday attack at the truncated-tag level, i.e. ~2^(n/2)
    work, and additionally needs the substituted frame to be perceptually
    plausible. Section `adversarial_collision_bound` reports this separately
    because it is markedly weaker than the naive 2^-n figure.

All functions return exact quantities computed with Python integers where
possible; no approximation is used for the binomial sums.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from math import comb, log2
from typing import Dict, List


# --------------------------------------------------------------------------
# L3 + L4: the bound that applies to the implemented verifier
# --------------------------------------------------------------------------

def ball_volume(n: int, d: int) -> int:
    """Number of binary strings within Hamming distance d of a fixed n-bit word."""
    if d < 0:
        return 0
    return sum(comb(n, i) for i in range(min(d, n) + 1))


def false_accept_probability(n_tag_bits: int = 64, tolerated_errors: int = 0) -> float:
    """P(a uniformly random tag is accepted) for a verifier tolerating d errors."""
    return ball_volume(n_tag_bits, tolerated_errors) / (2 ** n_tag_bits)


def effective_security_bits(n_tag_bits: int = 64, tolerated_errors: int = 0) -> float:
    """Security of the *verification decision*, in bits.

    Equals n_tag_bits only when the verifier demands an exact match. Every
    tolerated bit error subtracts roughly log2(C(n, d)) bits.
    """
    p = false_accept_probability(n_tag_bits, tolerated_errors)
    return -log2(p) if p > 0 else float("inf")


def adversarial_collision_bound(n_tag_bits: int = 64) -> Dict[str, float]:
    """Work factors for an adversary attacking the truncated tag.

    `targeted` is a second preimage against one specific frame's tag.
    `birthday` applies when the adversary may choose both colliding frames.
    """
    return {
        "targeted_preimage_ops_log2": float(n_tag_bits),
        "birthday_collision_ops_log2": n_tag_bits / 2.0,
        "full_sha256_preimage_ops_log2": 256.0,
        "full_sha256_birthday_ops_log2": 128.0,
    }


def chain_break_probability_over_sequence(n_tag_bits: int, tolerated_errors: int,
                                          n_frames: int) -> float:
    """P(at least one forged frame in a sequence passes verification by chance)."""
    p = false_accept_probability(n_tag_bits, tolerated_errors)
    return 1.0 - (1.0 - p) ** n_frames


# --------------------------------------------------------------------------
# Repetition coding: converting channel noise into an exact-match verifier
# --------------------------------------------------------------------------

def majority_vote_bit_error(repetition: int, channel_ber: float) -> float:
    """P(one tag bit decodes incorrectly) under R-fold repetition + majority vote."""
    if repetition % 2 == 0:
        repetition -= 1           # even R wastes a slot; use the odd majority
    need = repetition // 2 + 1
    return sum(comb(repetition, i) * channel_ber ** i * (1 - channel_ber) ** (repetition - i)
               for i in range(need, repetition + 1))


def tag_decode_failure(n_tag_bits: int, repetition: int, channel_ber: float) -> float:
    """P(the n-bit tag fails to decode exactly) = false chain-break probability."""
    pb = majority_vote_bit_error(repetition, channel_ber)
    return 1.0 - (1.0 - pb) ** n_tag_bits


def required_repetition(n_tag_bits: int, channel_ber: float,
                        target_break_rate: float = 1e-4,
                        max_repetition: int = 199) -> int:
    """Smallest odd repetition factor meeting a target false chain-break rate."""
    for r in range(3, max_repetition + 1, 2):
        if tag_decode_failure(n_tag_bits, r, channel_ber) <= target_break_rate:
            return r
    return max_repetition


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

@dataclass
class SecurityReport:
    n_tag_bits: int
    tolerated_errors: int
    repetition: int
    channel_ber: float

    def as_dict(self) -> Dict[str, object]:
        exact = effective_security_bits(self.n_tag_bits, 0)
        tolerant = effective_security_bits(self.n_tag_bits, self.tolerated_errors)
        return {
            "L1_full_sha256": adversarial_collision_bound(self.n_tag_bits),
            "L3_tag_bits": self.n_tag_bits,
            "L3_exact_match_security_bits": exact,
            "L4_tolerated_errors": self.tolerated_errors,
            "L4_security_bits_with_tolerance": tolerant,
            "L4_bits_lost_to_tolerance": exact - tolerant,
            "L4_false_accept_probability": false_accept_probability(
                self.n_tag_bits, self.tolerated_errors),
            "ECC_repetition": self.repetition,
            "ECC_channel_ber": self.channel_ber,
            "ECC_per_bit_error_after_vote": majority_vote_bit_error(
                self.repetition, self.channel_ber),
            "ECC_false_chain_break_rate": tag_decode_failure(
                self.n_tag_bits, self.repetition, self.channel_ber),
            "L5_adversarial": adversarial_collision_bound(self.n_tag_bits),
        }


def tolerance_table(n_tag_bits: int = 64, max_d: int = 8) -> List[Dict[str, float]]:
    """Security cost of each additional tolerated extraction error."""
    rows = []
    for d in range(0, max_d + 1):
        rows.append({
            "tolerated_errors": d,
            "false_accept_probability": false_accept_probability(n_tag_bits, d),
            "effective_security_bits": effective_security_bits(n_tag_bits, d),
            "bits_lost": effective_security_bits(n_tag_bits, 0)
                         - effective_security_bits(n_tag_bits, d),
        })
    return rows


def repetition_table(n_tag_bits: int = 64,
                     bers: tuple = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15),
                     reps: tuple = (5, 9, 15, 21, 31)) -> List[Dict[str, float]]:
    """False chain-break rate as a function of channel BER and repetition factor."""
    rows = []
    for ber in bers:
        row: Dict[str, float] = {"channel_ber": ber}
        for r in reps:
            row[f"R{r}"] = tag_decode_failure(n_tag_bits, r, ber)
        rows.append(row)
    return rows


if __name__ == "__main__":
    import json

    print("=" * 74)
    print("TCHC SECURITY ACCOUNTING (n = 64-bit embedded tag)")
    print("=" * 74)

    print("\nL3/L4  Cost of tolerating watermark extraction errors")
    print(f"{'d':>3} {'P(false accept)':>20} {'security bits':>15} {'bits lost':>11}")
    for r in tolerance_table(64, 8):
        print(f"{r['tolerated_errors']:>3} {r['false_accept_probability']:>20.3e} "
              f"{r['effective_security_bits']:>15.1f} {r['bits_lost']:>11.1f}")

    print("\nECC  False chain-break rate, repetition + majority vote (exact match)")
    hdr = f"{'BER':>6}" + "".join(f"{('R=' + str(r)):>13}" for r in (5, 9, 15, 21, 31))
    print(hdr)
    for row in repetition_table():
        line = f"{row['channel_ber']:>6.2f}"
        for r in (5, 9, 15, 21, 31):
            line += f"{row[f'R{r}']:>13.2e}"
        print(line)

    print("\nL5  Adversarial work factors (log2 operations)")
    print(json.dumps(adversarial_collision_bound(64), indent=2))

    print("\nReference configuration report")
    print(json.dumps(SecurityReport(64, 0, 15, 0.03).as_dict(), indent=2, default=str))
