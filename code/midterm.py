# EEE 6516 midterm assignment - Family C (CHSH with personal analyser angles)
# Student: Sadman Rahman (0426062522)
# Built from the course skeleton assignment_skeleton.py (c) 2026 S. M. Choudhury.

"""Midterm simulation study, Family C. Run with:  python midterm.py

Keep eee6516_helpers.py in the same folder. This one command regenerates
every number (printed) and every figure (saved in ./figures).

Bit order: every bit string is reported in TEXTBOOK order (qubit 0 = Alice
leftmost). Sampled counts are converted with hp.to_textbook (inside
hp.run_counts); Statevectors are converted with .reverse_qargs().
"""

import os
import subprocess
import sys

# Local convenience: if this is started with a Python that lacks Qiskit (e.g.
# an editor's default interpreter) and the project's .venv exists next to the
# code folder, re-run with that interpreter. Elsewhere it does nothing.
try:
    import qiskit  # noqa: F401
except ModuleNotFoundError:
    _venv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                         ".venv", "Scripts", "python.exe")
    if os.path.exists(_venv) and \
            os.path.normcase(os.path.abspath(sys.executable)) != \
            os.path.normcase(os.path.abspath(_venv)):
        print(f"Qiskit not found in {sys.executable}; re-running with {_venv}")
        sys.exit(subprocess.call([_venv, os.path.abspath(__file__)]
                                 + sys.argv[1:]))
    raise

import numpy as np                      # noqa: E402
import matplotlib                       # noqa: E402
matplotlib.use("Agg")                  # write figures to files
import matplotlib.pyplot as plt         # noqa: E402
from qiskit import QuantumCircuit       # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

import eee6516_helpers as hp           # noqa: E402

# ---- 1. Personal parameters (copied exactly from the issued table) ----
STUDENT_ID = "0426062522"
FAMILY = "C"
PARAMS = {"pair": "Psi-", "b": np.pi / 12}
SHOTS = 2000
SEED = 59241
P_ERR = 0.04

A0, A1 = 0.0, np.pi / 2               # Alice's angles (fixed by the sheet)
B = PARAMS["b"]
B0, B1 = +B, -B                       # Bob's angles
SETTINGS = [("a0,b0", A0, B0), ("a0,b1", A0, B1),
            ("a1,b0", A1, B0), ("a1,b1", A1, B1)]
SIGNS = [+1, +1, +1, -1]              # S = E00 + E01 + E10 - E11

NOISE_RATES = [0.0, P_ERR / 2, P_ERR, 2 * P_ERR]
EXACT_RATES = np.round(np.arange(0.0, 0.16 + 1e-9, 0.02), 2)
SCAN_K = range(7)                      # b = k*pi/8, k = 0..6
N_LIST = [100, 1000, 10000]

if hasattr(sys.stdout, "reconfigure"):   # circuit drawings use box characters
    sys.stdout.reconfigure(encoding="utf-8")

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def savefig(fig, name):
    """Save a figure as PDF (for the report) and PNG (for quick viewing)."""
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=200)


# ---- seed bookkeeping: issued seed for the first run, +1 per further run ----
class SeedCounter:
    def __init__(self, first):
        self.next = first

    def take(self):
        s = self.next
        self.next += 1
        return s


SEEDS = SeedCounter(SEED)


# ---- Task 1: hand prediction ----
def predicted_E(a, b):
    """E(a, b) for |Psi->: <ZZ> = <XX> = -1, <ZX> = <XZ> = 0."""
    return -np.cos(a - b)


def predicted_S(b):
    """S(b) from the hand formula (None if predicted_E not filled in)."""
    es = [predicted_E(a, bb) for a, bb in
          [(A0, b), (A0, -b), (A1, b), (A1, -b)]]
    if any(e is None for e in es):
        return None
    return sum(s * e for s, e in zip(SIGNS, es))


# ---- Task 2: circuits ----
def prepare_pair():
    """|Psi-> = (|01> - |10>)/sqrt2 on qubits 0 (Alice), 1 (Bob).

    X(0): |10>;  H(0): (|00> - |10>)/sqrt2;  X(1): (|01> - |11>)/sqrt2;
    CX(0->1): (|01> - |10>)/sqrt2.   (kets in textbook order)
    """
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.h(0)
    qc.x(1)
    qc.cx(0, 1)
    return qc


def build_circuit(a, b, measure=True):
    """Pair, then A(a) on Alice and A(b) on Bob: Ry(-t), then Z measurement.

    Ry(-t) is applied even when t = 0, so every setting has the same gates
    (and therefore the same number of chances of a noise event).
    """
    qc = prepare_pair()
    qc.barrier()
    qc.ry(-a, 0)
    qc.ry(-b, 1)
    if measure:
        qc.measure_all()
    return qc


def E_from_probs(probs):
    """<Z x Z> from a textbook-order probability dict on two bits."""
    return sum(v * (1 if k.count("1") % 2 == 0 else -1)
               for k, v in probs.items())


def exact_E(a, b, p=0.0):
    """Exact E(a, b); p = 0 via Statevector, p > 0 via exact_probabilities."""
    qc = build_circuit(a, b, measure=False)
    if p == 0:
        sv = Statevector(qc).reverse_qargs()      # textbook order
        return E_from_probs(sv.probabilities_dict())
    return E_from_probs(hp.exact_probabilities(qc, p))


def exact_S(b, p=0.0):
    return sum(s * exact_E(a, bb, p) for s, (a, bb) in
               zip(SIGNS, [(A0, b), (A0, -b), (A1, b), (A1, -b)]))


def reference_E(a, b):
    """Prediction used for SEs and z-scores: hand formula if filled in."""
    e = predicted_E(a, b)
    return exact_E(a, b) if e is None else e


def reference_S(b):
    s = predicted_S(b)
    return exact_S(b) if s is None else s


# ---- helpers for sampled runs ----
def sample_S(b, shots, p=0.0, label=""):
    """Run the four settings at Bob angle b; return (S, Es, se_S, seeds)."""
    Es, ses, seeds = [], [], []
    for (name, a, bb) in [("a0,b0", A0, b), ("a0,b1", A0, -b),
                          ("a1,b0", A1, b), ("a1,b1", A1, -b)]:
        seed = SEEDS.take()
        counts = hp.run_counts(build_circuit(a, bb), shots, seed, p)
        e, n = hp.expectation_from_counts(counts, [0, 1])
        se = hp.se_expectation(reference_E(a, bb), n)
        Es.append(e)
        ses.append(se)
        seeds.append(seed)
        if label:
            print(f"  {label} {name}: seed {seed}, counts {counts}, "
                  f"E = {e:+.4f} +/- {se:.4f}")
    S = sum(s * e for s, e in zip(SIGNS, Es))
    return S, Es, hp.se_sum(*ses), seeds


# ---- Task 1 numbers ----
def predictions():
    print("\n=== Task 1: hand predictions at b = pi/12 ===")
    if predicted_E(0.0, 0.0) is None:
        print("  WARNING: predicted_E() not filled in yet; references below "
              "fall back to exact Statevector values.")
        return
    for name, a, bb in SETTINGS:
        print(f"  E({name}) = {predicted_E(a, bb):+.6f}")
    S = predicted_S(B)
    print(f"  S = {S:+.6f}")
    # Derived quantities quoted in report Section 2 (arithmetic only).
    tsirelson = 2 * np.sqrt(2)
    se_S = hp.se_sum(*[hp.se_expectation(predicted_E(a, bb), SHOTS)
                       for _, a, bb in SETTINGS])
    print(f"  |S| - 2 = {abs(S) - 2:.4f}; |S| / (2 sqrt2) = "
          f"{abs(S) / tsirelson:.4f}")
    print(f"  predicted SE of S at N = {SHOTS}: {se_S:.4f} "
          f"(sqrt(2/N) = {np.sqrt(2 / SHOTS):.4f}); expected "
          f"(|S| - 2)/SE = {(abs(S) - 2) / se_S:.2f}")


# ---- Task 2 ----
def exact_check():
    print("\n=== Task 2: circuits and exact check (Statevector) ===")
    pair = Statevector(prepare_pair()).reverse_qargs()
    print("  pair state, textbook order |q0 q1>:",
          {str(k): f"{complex(v).real:+.6f}{complex(v).imag:+.6f}j"
           for k, v in pair.to_dict().items()})
    qc = build_circuit(A0, B0)
    print(qc.draw(output="text"))
    with open(os.path.join(FIG_DIR, "circuit_a0b0.txt"), "w",
              encoding="utf-8") as f:
        f.write(str(qc.draw(output="text")))
    try:
        fig = qc.draw(output="mpl")
        fig.savefig(os.path.join(FIG_DIR, "circuit_a0b0.pdf"),
                    bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:          # mpl drawer needs pylatexenc
        print(f"  (mpl circuit drawing skipped: {exc.__class__.__name__})")
    for name, a, bb in SETTINGS:
        qc = build_circuit(a, bb, measure=False)
        raw = Statevector(qc).reverse_qargs().probabilities_dict()
        e = E_from_probs(raw)                 # from unrounded probabilities
        probs = {str(k): round(float(v), 6) for k, v in raw.items()}
        hand = predicted_E(a, bb)
        extra = "" if hand is None else f", hand {hand:+.6f}, diff {e - hand:+.1e}"
        print(f"  ({name}) a={a:.4f} b={bb:+.4f}: P = {probs}, "
              f"E_exact = {e:+.6f}{extra}")
    S = exact_S(B)
    hand = predicted_S(B)
    extra = "" if hand is None else f", hand {hand:+.6f}"
    print(f"  S_exact(b = pi/12) = {S:+.6f}{extra}")


# ---- Task 3 ----
def sampled_run():
    print(f"\n=== Task 3: sampled run, N = {SHOTS} per setting, p = 0 ===")
    S, Es, se_S, seeds = sample_S(B, SHOTS, 0.0, label="main")
    S_ref = reference_S(B)
    for (name, a, bb), e in zip(SETTINGS, Es):
        ref = reference_E(a, bb)
        se = hp.se_expectation(ref, SHOTS)
        print(f"  E({name}) = {e:+.4f} +/- {se:.4f}  (pred {ref:+.4f}, "
              f"z = {hp.z_score(e, ref, se):+.2f})")
    print(f"  S = {S:+.4f} +/- {se_S:.4f}  (pred {S_ref:+.4f}, "
          f"z = {hp.z_score(S, S_ref, se_S):+.2f}), seeds {seeds}")
    print(f"  (|S| - 2)/SE = {(abs(S) - 2) / se_S:+.2f} standard errors")

    print(f"\n--- b scan, b = k*pi/8, N = {SHOTS} per setting ---")
    ks, Ss, ses = [], [], []
    for k in SCAN_K:
        bk = k * np.pi / 8
        Sk, _, sek, sd = sample_S(bk, SHOTS, 0.0)
        ref = reference_S(bk)
        print(f"  k={k} b={bk:.4f}: S = {Sk:+.4f} +/- {sek:.4f} (pred "
              f"{ref:+.4f}, z = {hp.z_score(Sk, ref, sek):+.2f}), seeds {sd}")
        ks.append(bk)
        Ss.append(Sk)
        ses.append(sek)

    bb = np.linspace(0, 6 * np.pi / 8, 300)
    curve = [reference_S(x) for x in bb]
    lab = ("hand formula" if predicted_S(B) is not None
           else "exact, Statevector")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(bb, curve, "-", label=f"prediction ({lab})")
    ax.errorbar(ks, Ss, yerr=ses, fmt="o", capsize=3,
                label=f"sampled, N = {SHOTS}")
    ax.axhline(2, color="grey", ls="--", lw=0.8)
    ax.axhline(-2, color="grey", ls="--", lw=0.8)
    ax.axvline(B, color="tab:red", ls=":", lw=0.8, label="my b = pi/12")
    ax.set_xlabel("Bob's angle b (rad)")
    ax.set_ylabel("S")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "S_vs_b")
    plt.close(fig)


def error_against_shots():
    print("\n=== Task 3: error of S against N (b = pi/12, p = 0) ===")
    S_ref = reference_S(B)
    errs, ses = [], []
    for n in N_LIST:
        S, _, se, sd = sample_S(B, n, 0.0)
        errs.append(abs(S - S_ref))
        ses.append(se)
        print(f"  N={n:>5}: S = {S:+.4f} +/- {se:.4f}, |S - S_pred| = "
              f"{abs(S - S_ref):.4f} = {abs(S - S_ref) / se:.2f} SE, "
              f"seeds {sd}")
    nn = np.logspace(2, 4, 50)
    se_curve = ses[0] * np.sqrt(N_LIST[0] / nn)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.loglog(N_LIST, errs, "o", label="|S_sampled - S_pred|")
    ax.loglog(nn, se_curve, "-", label="standard error  ~ 1/sqrt(N)")
    ax.set_xlabel("shots N per setting")
    ax.set_ylabel("error of S")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "error_vs_N")
    plt.close(fig)


# ---- Task 4 ----
def noise_study():
    print(f"\n=== Task 4: S(b = pi/12) against error rate, N = {SHOTS} ===")
    samp, samp_se = [], []
    for r in NOISE_RATES:
        S, _, _, sd = sample_S(B, SHOTS, r)
        S_ex = exact_S(B, r)
        # SE from the exact noisy correlations (the prediction at rate r)
        se = hp.se_sum(*[hp.se_expectation(exact_E(a, bb, r), SHOTS)
                         for _, a, bb in SETTINGS])
        samp.append(S)
        samp_se.append(se)
        print(f"  r={r:.3f}: S_sampled = {S:+.4f} +/- {se:.4f}, "
              f"S_exact = {S_ex:+.4f}, z = {hp.z_score(S, S_ex, se):+.2f}, "
              f"seeds {sd}")

    print("  exact S at r = 0, 0.02, ..., 0.16:")
    ex = []
    for r in EXACT_RATES:
        s = exact_S(B, float(r))
        ex.append(s)
        print(f"    r={r:.2f}: S = {s:+.5f}")
    ex = np.array(ex)
    absS = np.abs(ex)
    # Change per step of 0.02 (quoted in report Section 5; arithmetic only).
    print("  per step of 0.02: drop in |S| = "
          + ", ".join(f"{absS[i] - absS[i + 1]:.3f}" for i in range(4))
          + "; kept fraction = "
          + ", ".join(f"{absS[i + 1] / absS[i]:.3f}" for i in range(4)))
    r_cross = None
    for i in range(len(EXACT_RATES) - 1):
        if (absS[i] - 2) * (absS[i + 1] - 2) <= 0 and absS[i] != absS[i + 1]:
            r0, r1 = EXACT_RATES[i], EXACT_RATES[i + 1]
            r_cross = r0 + (absS[i] - 2) * (r1 - r0) / (absS[i] - absS[i + 1])
            break
    if r_cross is None:
        print("  |S| does not cross 2 in [0, 0.16]")
    else:
        print(f"  |S| = 2 at r ~ {r_cross:.4f} (linear interpolation)")

    # Same crossing for other Bob angles (exact only: no sampling, no seeds).
    print("  |S| = 2 crossing for other Bob angles (exact scan 0..0.16):")
    for label, bb in [("pi/12", np.pi / 12), ("pi/4", np.pi / 4)]:
        s = np.abs([exact_S(bb, float(r)) for r in EXACT_RATES])
        rc = None
        for i in range(len(EXACT_RATES) - 1):
            if (s[i] - 2) * (s[i + 1] - 2) <= 0 and s[i] != s[i + 1]:
                rc = EXACT_RATES[i] + (s[i] - 2) * (
                    EXACT_RATES[i + 1] - EXACT_RATES[i]) / (s[i] - s[i + 1])
                break
        where = "no crossing" if rc is None else f"r ~ {rc:.4f}"
        print(f"    b = {label}: |S|(r=0) = {s[0]:.4f}, {where}")

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(EXACT_RATES, absS, "-", marker=".", label="|S| exact (density matrix)")
    ax.errorbar(NOISE_RATES, np.abs(samp), yerr=samp_se, fmt="o", capsize=3,
                label=f"|S| sampled, N = {SHOTS}")
    ax.axhline(2, color="grey", ls="--", lw=0.8, label="classical bound 2")
    if r_cross is not None:
        ax.axvline(r_cross, color="tab:red", ls=":", lw=0.8,
                   label=f"|S| = 2 at r ~ {r_cross:.3f}")
    ax.set_xlabel("error rate r")
    ax.set_ylabel("|S| at b = pi/12")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "S_vs_noise")
    plt.close(fig)


def main():
    hp.print_environment(seed=SEED)
    print("student", STUDENT_ID, "family", FAMILY,
          {"pair": PARAMS["pair"], "b": "pi/12", "N": SHOTS, "p": P_ERR})
    print("bit strings: textbook order (qubit 0 = Alice leftmost)")
    predictions()
    exact_check()
    sampled_run()
    error_against_shots()
    noise_study()
    print(f"\nseeds used: {SEED} .. {SEEDS.next - 1}")
    print(f"figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
