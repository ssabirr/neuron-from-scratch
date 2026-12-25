"""Leaky integrate-and-fire (LIF) neuron, simulated with my own ODE solvers.

The LIF model treats a neuron's membrane as a leaky capacitor. Below threshold,
the voltage follows
    tau dV/dt = -(V - E_L) + R I
where the first term pulls V back toward rest and the second is the input current.
When V reaches V_TH, the model records a spike, resets V to V_RESET, and holds it
there for a refractory period T_REF.

lif_rate gives the exact firing rate from a formula, and simulate_lif steps the
model through time. tests.py checks both against reference values.

Units: ms, mV, nA, megaohms (R * I comes out in mV).
"""
import math
import numpy as np

TAU = 10.0        # membrane time constant, ms
EL = -65.0        # resting (leak) potential, mV
R = 10.0          # membrane resistance, megaohms
V_TH = -50.0      # spike threshold, mV
V_RESET = -65.0   # reset potential, mV
T_REF = 2.0       # refractory period, ms


def lif_rate(I):
    """Return the exact firing rate in Hz for a constant current I (nA).

    With constant input, V rises exponentially toward V_inf = E_L + R I. Solving
    that curve for the time it takes to reach threshold, then adding the refractory
    period, gives the time between spikes. The rate is its inverse.

    If V_inf does not exceed V_TH, the neuron never fires and the rate is 0.
    With these parameters, that happens at 1.5 nA and below.
    """
    V_inf = EL + R * I
    if V_inf <= V_TH:
        return (0.0)
    else:
        T_isi = TAU * math.log((V_inf - V_RESET)/(V_inf - V_TH))
        period = T_REF + T_isi
        return 1000 / (period)

    


def simulate_lif(stepper, I, T, h):
    """Simulate the neuron for T ms with constant current I (nA) and step size h (ms).

    The ODE solver handles the smooth charging between spikes. The threshold, reset
    and refractory rules are handled separately in the loop, because the equation
    alone does not describe them.

    stepper is euler_step or rk4_step from solvers.py. Passing it in lets the same
    simulation run with either method. V starts at V_RESET at t = 0.

    Returns (ts, vs, spikes):
        ts:     times in ms, shape (n_steps + 1,)
        vs:     voltage in mV at each time, shape (n_steps + 1,)
        spikes: list of spike times in ms, each recorded at the end of the step
                in which V reached threshold
    """
    def f(t,V):
        # Slope dV/dt from the membrane equation, in mV/ms.
        slope = (-(V- EL) + R * I)/TAU
        return slope

    # One extra slot in each array holds the starting point at t = 0.
    n_steps = round(T / h)
    ts = np.zeros(n_steps + 1)
    vs = np.zeros(n_steps + 1)
    vs[0] = V_RESET
    V = V_RESET

    for k in range(n_steps + 1):
        ts[k] = k * h

    spikes = []
    refractory_left = 0
    # Count the refractory period in whole steps, so rounding error cannot add an extra one.
    n_ref = round(T_REF / h)
    for k in range(n_steps):
        if refractory_left > 0:
            # Refractory: V stays at reset and the input is ignored.
            refractory_left = refractory_left - 1
        else:
            V_new = stepper(f, ts[k], V, h)
            if V_new >= V_TH:
                # Spike: record the time, reset V and start the refractory period.
                spikes.append(ts[k + 1])
                V = V_RESET
                refractory_left = n_ref
            else:
                V = V_new
        vs[k + 1] = V

    return (ts, vs, spikes)
