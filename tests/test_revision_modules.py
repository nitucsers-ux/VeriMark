"""Tests for the modules added in the reviewer-response revision.

These assert the properties the manuscript relies on, so that a claim in the
paper fails the test suite if the code stops supporting it.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.security.tchc_security import (effective_security_bits,            # noqa: E402
                                        false_accept_probability,
                                        adversarial_collision_bound,
                                        tag_decode_failure,
                                        majority_vote_bit_error,
                                        tolerance_table)
from src.utils.fast_svd import (blockify, unblockify,                        # noqa: E402
                                leading_singular_values, modulate_leading)
from src.fcm.model_numpy import FragilityControlModuleNP, roc_auc            # noqa: E402
from src.stats.bootstrap import (bootstrap_ci, paired_bootstrap_ci,          # noqa: E402
                                 paired_permutation_p)
from src.hybrid.fusion import fuse, FusionConfig, Provenance                 # noqa: E402
from src.extraction.spatial_detector import false_alarm_rate_bound           # noqa: E402


# ---------------------------------------------------------------- security ---

def test_exact_match_gives_full_tag_security():
    assert effective_security_bits(64, 0) == pytest.approx(64.0)


def test_tolerating_errors_costs_security():
    """The manuscript states d=4 discards 19.4 bits; assert exactly that."""
    lost = effective_security_bits(64, 0) - effective_security_bits(64, 4)
    assert lost == pytest.approx(19.4, abs=0.1)


def test_security_is_monotone_in_tolerance():
    bits = [r["effective_security_bits"] for r in tolerance_table(64, 8)]
    assert all(a > b for a, b in zip(bits, bits[1:]))


def test_truncated_bound_is_not_full_sha256():
    """The central correction: the verifier's bound is 2^32, not 2^128."""
    b = adversarial_collision_bound(64)
    assert b["birthday_collision_ops_log2"] == 32.0
    assert b["full_sha256_birthday_ops_log2"] == 128.0


def test_false_accept_probability_bounds():
    assert false_accept_probability(64, 0) == pytest.approx(2.0 ** -64)
    assert 0 < false_accept_probability(64, 4) < 1e-10


def test_repetition_reduces_break_rate():
    a = tag_decode_failure(64, 5, 0.05)
    b = tag_decode_failure(64, 15, 0.05)
    c = tag_decode_failure(64, 31, 0.05)
    assert a > b > c


def test_majority_vote_beats_single_copy():
    assert majority_vote_bit_error(15, 0.1) < 0.1


# ---------------------------------------------------------------- fast SVD ---

def test_blockify_roundtrip():
    rng = np.random.default_rng(0)
    sb = rng.normal(size=(64, 96))
    blocks, nr, nc = blockify(sb, 8)
    assert blocks.shape == (nr * nc, 8, 8)
    assert np.allclose(unblockify(blocks, sb.shape, 8), sb)


def test_batched_matches_reference_loop():
    from scipy.linalg import svd as ssvd
    rng = np.random.default_rng(1)
    sb = rng.normal(0, 10, (48, 64))
    ref = []
    for i in range(48 // 8):
        for j in range(64 // 8):
            _, s, _ = ssvd(sb[i*8:(i+1)*8, j*8:(j+1)*8], full_matrices=False)
            ref.append(s[0])
    assert np.allclose(leading_singular_values(sb, 8), np.array(ref), atol=1e-10)


def test_modulation_sign_is_recoverable():
    rng = np.random.default_rng(2)
    sb = rng.normal(0, 10, (48, 64))
    n = (48 // 8) * (64 // 8)
    sym = rng.integers(0, 2, n) * 2 - 1
    mod, refs = modulate_leading(sb, sym, 0.5, 8)
    got = leading_singular_values(mod, 8)
    assert np.all(np.sign(got - refs) == sym)


# --------------------------------------------------------------------- FCM ---

def test_reference_parameter_count_is_240385():
    """The submitted manuscript said 487,489; the true count is 240,385."""
    assert FragilityControlModuleNP("reference").parameter_count() == 240385


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(3)
    m = FragilityControlModuleNP("compact", seed=3)
    X = rng.normal(0, 1, (5, 1, 8, 8))
    y = (rng.random(5) > 0.5).astype(float)

    def loss():
        z = m.logits(X)
        p = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
        return float(-np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)))

    z = m.logits(X)
    p = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
    m._backward((p - y) / len(y))
    _, _, P, G = m._all_params()[0]
    ana = G.copy()
    eps = 1e-5
    for ix in [(0, 0, 0, 0), (1, 0, 1, 1)]:
        old = P[ix]
        P[ix] = old + eps
        lp = loss()
        P[ix] = old - eps
        lm = loss()
        P[ix] = old
        num = (lp - lm) / (2 * eps)
        assert abs(num - ana[ix]) / (abs(num) + abs(ana[ix]) + 1e-12) < 1e-5


def test_fcm_learns_a_separable_problem():
    rng = np.random.default_rng(4)
    n = 300
    X = np.concatenate([rng.normal(0, 1, (n, 1, 8, 8)),
                        rng.normal(0, 1, (n, 1, 8, 8)) + 1.2])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    m = FragilityControlModuleNP("compact", seed=0)
    m.fit(X, y, epochs=8, batch_size=64, lr=5e-3, verbose=False)
    assert roc_auc(y, m.predict_proba(X)) > 0.85


def test_roc_auc_edges():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_fcm_save_load_roundtrip(tmp_path):
    m = FragilityControlModuleNP("compact", seed=5)
    X = np.random.default_rng(6).normal(size=(4, 1, 8, 8))
    before = m.predict_proba(X)
    p = str(tmp_path / "m.npz")
    m.save(p)
    after = FragilityControlModuleNP.load(p).predict_proba(X)
    assert np.allclose(before, after)


# --------------------------------------------------------------- bootstrap ---

def test_bootstrap_coverage_rate_is_near_nominal():
    """A 95% interval misses 5% of the time by construction, so coverage is
    tested as a rate over replications rather than on a single sample."""
    rng = np.random.default_rng(7)
    hits = 0
    trials = 60
    for i in range(trials):
        x = rng.normal(0.5, 0.1, 40)
        ci = bootstrap_ci(x, n_boot=600, seed=i)
        hits += int(ci["lo"] <= 0.5 <= ci["hi"])
    coverage = hits / trials
    assert 0.85 <= coverage <= 1.0, f"coverage {coverage:.2f} far from nominal 0.95"


def test_paired_bootstrap_detects_real_difference():
    rng = np.random.default_rng(8)
    a = rng.normal(0.97, 0.02, 20)
    b = rng.normal(0.85, 0.03, 20)
    r = paired_bootstrap_ci(a, b, n_boot=2000, seed=2)
    assert r["significant_at_alpha"] and r["point"] > 0


def test_paired_bootstrap_respects_the_null():
    rng = np.random.default_rng(9)
    a = rng.normal(0.9, 0.03, 20)
    b = rng.normal(0.9, 0.03, 20)
    assert not paired_bootstrap_ci(a, b, n_boot=2000, seed=3)["significant_at_alpha"]
    assert paired_permutation_p(a, b, n_perm=2000, seed=4) > 0.05


def test_bootstrap_handles_degenerate_input():
    assert bootstrap_ci([])["n"] == 0
    assert bootstrap_ci([0.5])["point"] == 0.5


# ------------------------------------------------------------------ fusion ---

def test_unattested_content_is_not_condemned_by_absence():
    """Absence of a watermark must never by itself read as manipulation."""
    v = fuse(None, None, 0.05, None)
    assert v.provenance == Provenance.UNATTESTED.value
    assert v.label != "tampered"


def test_attested_clean_content_passes():
    v = fuse(0.001, 0.0, 0.1, 0.01)
    assert v.provenance == Provenance.ATTESTED.value and v.label == "authentic"


def test_attested_tampered_content_is_flagged():
    v = fuse(0.30, 0.5, 0.8, 0.02)
    assert v.label == "tampered" and v.score > 0.5


def test_degraded_state_upweights_reactive_evidence():
    cfg = FusionConfig()
    v = fuse(0.01, 0.0, 0.95, (cfg.ber_attested + cfg.ber_degraded) / 2)
    assert v.provenance == Provenance.DEGRADED.value


# ---------------------------------------------------------------- detector ---

def test_pooled_false_alarm_floor_matches_manuscript():
    """Section 4.5 quotes 1.5e-4 for L=18, p=0.03, T=0.25."""
    assert false_alarm_rate_bound(18, 0.03, 0.25) == pytest.approx(1.5e-4, rel=0.15)


def test_false_alarm_grows_with_channel_error():
    a = false_alarm_rate_bound(18, 0.03, 0.25)
    b = false_alarm_rate_bound(18, 0.10, 0.25)
    assert b > a
