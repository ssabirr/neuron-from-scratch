"""Demos of the solvers in action.   Run:  py play.py <command>

    help     list commands
    decay    passive membrane solved with Euler and RK4: error at 20 ms, plot vs exact
    blowup   Euler with step sizes past its stability limit (h/tau > 2)
    lif      leaky integrate-and-fire voltage traces and firing rates
    spike    one Hodgkin-Huxley action potential        (not built yet)
"""
import math, sys
import numpy as np


def locked(n):
    # Placeholder for demos whose models are not built yet.
    print(f"Not built yet: this demo needs part {n} of the project.")


def cmd_decay():
    # Passive membrane dV/dt = -(V - E_L)/tau from V(0) = -50 mV, solved with a deliberately
    # large step (h = 2 ms) so the gap between Euler and RK4 is visible against the exact curve.
    import matplotlib.pyplot as plt
    from solvers import euler_step, rk4_step, integrate
    tau, EL = 10.0, -65.0
    f = lambda t, y: -(y - EL) / tau
    exact = lambda t: EL + 15 * np.exp(-t / tau)
    h = 2.0
    for name, st, col in [("Euler", euler_step, "#f47230"), ("RK4", rk4_step, "#257de0")]:
        ts, ys = integrate(st, f, 0.0, np.array([-50.0]), h, 10)
        plt.plot(ts, ys[:, 0], "o-", color=col, label=f"{name}, h = {h} ms")
        print(f"{name:5}  V(20) = {ys[-1, 0]:.6f}   error = {abs(ys[-1, 0] - exact(20)):.2e}")
    tt = np.linspace(0, 20, 200)
    plt.plot(tt, exact(tt), color="#191919", lw=1, label="exact")
    plt.xlabel("t (ms)"); plt.ylabel("V (mV)"); plt.legend(); plt.title("Passive membrane")
    plt.savefig("decay.png", dpi=150)
    print("plot saved to decay.png")


def cmd_blowup():
    # Each Euler step multiplies the distance from rest by (1 - h/tau). For h/tau < 1 it decays
    # smoothly, for 1 < h/tau < 2 it overshoots and oscillates but still decays, and for
    # h/tau > 2 the oscillation grows without bound.
    from solvers import euler_step, integrate
    tau, EL = 10.0, -65.0
    f = lambda t, y: -(y - EL) / tau
    for h in [5.0, 15.0, 25.0]:
        ts, ys = integrate(euler_step, f, 0.0, np.array([-50.0]), h, 8)
        print(f"h = {h:4} ms  (h/tau = {h / tau:.1f}):  " + "  ".join(f"{v:7.1f}" for v in ys[:, 0]))
    print("Euler is stable on this problem only when h/tau < 2.")


def cmd_lif():
    # LIF voltage at three currents (below, just above and well above rheobase = 1.5 nA),
    # plus simulated spike counts in 1 s next to the closed-form rate.
    import matplotlib.pyplot as plt
    from solvers import euler_step
    import lif
    for I, col in [(1.4, "#888888"), (2.0, "#f47230"), (3.0, "#257de0")]:
        ts, Vs, spikes = lif.simulate_lif(euler_step, I, 100.0, 0.01)
        plt.plot(ts, Vs, color=col, lw=1, label=f"I = {I} nA")
        plt.vlines(spikes, lif.V_TH, 20, color=col, lw=1)
    plt.xlabel("t (ms)"); plt.ylabel("V (mV)"); plt.legend(); plt.title("LIF neuron")
    plt.savefig("lif.png", dpi=150)
    print("plot saved to lif.png (spikes drawn as vertical lines)")
    for I in [1.0, 1.6, 2.0, 3.0]:
        _, _, spikes = lif.simulate_lif(euler_step, I, 1000.0, 0.01)
        print(f"I = {I} nA: {len(spikes):3d} spikes in 1 s   formula {lif.lif_rate(I):6.1f} Hz")


# Command name -> demo function.
COMMANDS = {"decay": cmd_decay, "blowup": cmd_blowup,
            "lif": cmd_lif, "spike": lambda: locked(5)}

if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "help"
    if c not in COMMANDS:
        print(__doc__)
    else:
        try:
            COMMANDS[c]()
        except NotImplementedError as e:
            print(f"Not yet: {e}")
