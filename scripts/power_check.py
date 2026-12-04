"""Power of a one-sided McNemar test at the GSM8K sample size, for the sentence of Section 5 that says 300 problems
cannot separate the Qwen variants.

    python scripts/power_check.py > runs/2026-11-28_mcnemar_power.txt

Asymptotic power of the one-sided McNemar test (normal approximation): with n paired problems, a share psi of
discordant pairs and a difference delta between the two discordant shares,
    power = Phi((sqrt(n) * delta - z_{1-alpha} * sqrt(psi)) / sqrt(psi - delta^2)).
The check of 27.11.2026 (paper/claims.md) applied the asymptotic formula of Kübler et al. (their Eq. 11) to the
same inputs and got 0.29; this file records the computation so the paper's number has a source.
"""

from math import erf, sqrt


def phi(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def power(n: int, psi: float, delta: float, z: float = 1.6448536269514722) -> float:
    return phi((sqrt(n) * delta - z * sqrt(psi)) / sqrt(psi - delta**2))


def main():
    n, psi, delta, alpha = 300, 0.10, 0.02, 0.05
    print(f"problems: {n}")
    print(f"discordant share: {psi}")
    print(f"difference in accuracy: {delta}")
    print(f"alpha, one-sided: {alpha}")
    print(f"power: {power(n, psi, delta):.4f}")


if __name__ == "__main__":
    main()
