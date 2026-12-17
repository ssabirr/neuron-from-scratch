"""Correctness tests for the ODE solvers.   Run:  py tests.py

The solvers are tested on a passive neuron membrane,
    dV/dt = -(V - E_L) / tau,   tau = 10 ms, E_L = -65 mV, V(0) = -50 mV,
which has the exact solution V(t) = -65 + 15 * exp(-t / 10). The tests check
single steps against hand-computed values, compare the error at t = 20 ms
with reference values, and measure each method's order of convergence.
Tests for parts of the project not built yet are reported as skipped.
"""
import math, sys, traceback
import numpy as np

PASS, FAIL, SKIP = "PASS", "FAIL", "skip"
results = []


def check(name, fn):
    # Run one test and record PASS, FAIL (wrong answer or crash) or skip (not written yet).
    try:
        msg = fn()
        results.append((PASS, name, msg or ""))
    except NotImplementedError as e:
        results.append((SKIP, name, f"not written yet: {e}"))
    except AssertionError as e:
        results.append((FAIL, name, str(e)))
    except Exception:
        results.append((FAIL, name, "crashed:\n" + traceback.format_exc(limit=3)))


# ---------- Part 1: ODE solvers ----------
from solvers import euler_step, rk4_step, integrate

TAU, EL, V0, T_END = 10.0, -65.0, -50.0, 20.0   # ms, mV, mV, ms
V_EXACT = EL + 15.0 * math.exp(-2.0)          # exact V(20 ms) = -62.96997... mV


def passive(t, y):
    # Passive membrane: V relaxes toward E_L with time constant TAU.
    return -(y - EL) / TAU


def decay_error(stepper, h):
    # Integrate to T_END with step h; check the output shapes; return |error| at T_END.
    n = round(T_END / h)
    ts, ys = integrate(stepper, passive, 0.0, np.array([V0]), h, n)
    assert ts.shape == (n + 1,), f"ts should have shape {(n + 1,)}, got {np.shape(ts)}"
    assert ys.shape == (n + 1, 1), f"ys should have shape {(n + 1, 1)}, got {np.shape(ys)}"
    assert abs(ts[-1] - T_END) < 1e-9, f"last time should be {T_END}, got {ts[-1]}"
    return abs(ys[-1, 0] - V_EXACT)


def test_one_euler_step():
    # By hand: slope at V = -50 is -(-50 + 65)/10 = -1.5 mV/ms. One step of h = 1 gives -51.5.
    y = euler_step(passive, 0.0, np.array([-50.0]), 1.0)
    assert abs(y[0] - (-51.5)) < 1e-12, f"expected -51.5, got {y[0]}"
    return "one step from -50 with h = 1 gives -51.5"


def test_one_rk4_step():
    # On a linear ODE, one RK4 step multiplies the distance from rest by the
    # degree-4 Taylor polynomial of exp(-z), with z = h/tau = 0.1. This gives the exact expected value.
    z = 0.1
    want = -65 + 15 * (1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24)
    y = rk4_step(passive, 0.0, np.array([-50.0]), 1.0)
    assert abs(y[0] - want) < 1e-12, f"expected {want:.10f}, got {y[0]:.10f}"
    return f"one step from -50 with h = 1 gives {want:.10f}"


# Reference errors |V(20) - V_exact| for each step size h: (Euler, RK4).
REF_ERRORS = {1: (0.206, 3.68e-6), 0.5: (0.102, 2.20e-7), 0.25: (0.0510, 1.35e-8),
           0.125: (0.0254, 8.35e-10), 0.0625: (0.0127, 5.19e-11)}


def test_reference_errors():
    # Both methods must match the reference errors (within 2% for Euler, 3% for RK4).
    lines = ["   h        Euler err   expected  RK4 err     expected"]
    for h, (be, br) in REF_ERRORS.items():
        e, r = decay_error(euler_step, h), decay_error(rk4_step, h)
        lines.append(f"  {h:<7}  {e:.3e}  {be:.3e}  {r:.3e}  {br:.3e}")
        assert abs(e - be) / be < 0.02, f"Euler error at h = {h} is {e:.4g}, expected {be}"
        assert abs(r - br) / br < 0.03, f"RK4 error at h = {h} is {r:.4g}, expected {br}"
    return "errors match the reference values\n" + "\n".join(lines)


def test_orders():
    # Order p means error ~ C * h^p. Over a 4x drop in h, p = log2(error ratio) / 2.
    # Euler should give p = 1, RK4 p = 4.
    hs = [0.5, 0.25, 0.125]
    pe = math.log2(decay_error(euler_step, hs[0]) / decay_error(euler_step, hs[-1])) / 2
    pr = math.log2(decay_error(rk4_step, hs[0]) / decay_error(rk4_step, hs[-1])) / 2
    assert abs(pe - 1) < 0.1, f"Euler order {pe:.2f}, expected 1"
    assert abs(pr - 4) < 0.2, f"RK4 order {pr:.2f}, expected 4"
    return f"measured order: Euler {pe:.2f}, RK4 {pr:.2f}"


check("1a  one Euler step by hand", test_one_euler_step)
check("1b  one RK4 step", test_one_rk4_step)
check("1c  error vs reference values", test_reference_errors)
check("1d  orders 1 and 4", test_orders)

# ---------- later parts (neuron models), not built yet ----------
for name in ["2   LIF neuron", "3   HH rates (alpha_m(-40) = 1)", "4   HH resting state",
             "5   HH action potential"]:
    results.append((SKIP, name, "not built yet"))

# Print a summary; exit with code 1 if anything failed.
for status, name, msg in results:
    print(f"[{status}] {name}")
    if msg and msg != "not built yet":
        for line in msg.splitlines():
            print("        " + line)
n_fail = sum(r[0] == FAIL for r in results)
n_pass = sum(r[0] == PASS for r in results)
print(f"\n{n_pass} passed, {n_fail} failed")
sys.exit(1 if n_fail else 0)
