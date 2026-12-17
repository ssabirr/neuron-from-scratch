"""Numerical ODE solvers written from scratch: forward Euler and classical RK4.

These are the engine for the neuron models in this project (a passive
membrane, a leaky integrate-and-fire neuron, and the Hodgkin-Huxley model).
No SciPy: each method is implemented directly from its update formula.

Conventions:
    f(t, y) -> dy/dt          t is time in ms, y is the state as a NumPy array
    stepper(f, t, y, h) -> the state at time t + h
"""
import numpy as np


def euler_step(f, t, y, h):
    """Advance the state by one forward Euler step of size h.

    Uses the slope at the start of the step for the whole step:
        y(t + h) ~= y + h * f(t, y)
    First order: halving h roughly halves the error.
    """
    y = y + h * f(t, y)
    return y


def rk4_step(f, t, y, h):
    """Advance the state by one classical Runge-Kutta (RK4) step of size h.

    Samples the slope four times across the step and combines them with
    weights 1, 2, 2, 1. Fourth order: halving h cuts the error about 16x,
    at the cost of four evaluations of f per step. The input y is not modified.
    """
    k1 = f(t,y)                          # slope at the start of the step
    k2 = f(t + h/2, y + h/2 * k1)        # slope at the midpoint, reached using k1
    k3 = f(t + h/2, y + h/2 * k2)        # slope at the midpoint, reached using k2
    k4 = f(t + h, y + h * k3)            # slope at the end, reached using k3
    y_new = y + h/6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y_new


def integrate(stepper, f, t0, y0, h, n_steps):
    """Solve dy/dt = f(t, y) from (t0, y0) using n_steps fixed steps of size h.

    The stepper (euler_step or rk4_step) is passed in, so the same loop
    runs either method, and any model, without changes.

    Returns:
        ts: times, shape (n_steps + 1,)
        ys: states, shape (n_steps + 1, len(y0)); row k is the state at ts[k]
    """
    # Each time is computed as t0 + k*h instead of adding h repeatedly,
    # so rounding error does not build up over long simulations.
    ts = np.zeros(n_steps + 1)
    for k in range(n_steps + 1):
        ts[k] = t0 + k * h

    ys = np.zeros((n_steps + 1, len(y0)))
    ys[0] = y0
    for k in range(n_steps):
        ys[k + 1] = stepper(f, ts[k], ys[k], h)
    return (ts, ys)
