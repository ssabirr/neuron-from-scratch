# Neuron From Scratch

I'm building a Hodgkin-Huxley neuron simulator in Python and NumPy, starting from the numerical methods up. I don't use SciPy's ODE solvers: I wrote my own integrators and I'm verifying them against exact solutions before I use them on neuron models.

The end goal is to find the input current at which a model neuron switches from staying at rest to firing repeatedly, and to explain that switch mathematically as a bifurcation.

## How I'm approaching it

Before writing any code, I researched the topic (membrane biophysics, the Hodgkin-Huxley equations, numerical methods for ODEs, and stability analysis) and used Claude to combine what I found into a structured textbook for myself. It covers the theory, pseudocode, common pitfalls, exercises, and reference values to check results against, but no finished code. I'm working through it chapter by chapter and writing the implementation myself.

## Where I'm at

**Done: Part 1, numerical ODE solvers** (`solvers.py`)

- `euler_step`: forward Euler, one step.
- `rk4_step`: classical fourth-order Runge-Kutta, one step.
- `integrate`: a fixed-step driver that takes either stepper as an argument, so every model in the project can run with either method by changing one word.

The state is a NumPy array, so the same code handles a one-variable model (membrane voltage) and the four-variable Hodgkin-Huxley model (V, m, h, n).

**Next:** a leaky integrate-and-fire neuron, then the full Hodgkin-Huxley model, then the threshold and bifurcation analysis.

## How I know the solvers work

I test them on a passive neuron membrane, dV/dt = -(V + 65)/10 with V(0) = -50 mV, because it has an exact solution, V(t) = -65 + 15e^(-t/10). I run each method to t = 20 ms and compare with the exact value.

| step h (ms) | Euler error (mV) | RK4 error (mV) |
|---|---|---|
| 1 | 2.06e-01 | 3.68e-06 |
| 0.5 | 1.02e-01 | 2.21e-07 |
| 0.25 | 5.10e-02 | 1.35e-08 |
| 0.125 | 2.54e-02 | 8.35e-10 |
| 0.0625 | 1.27e-02 | 5.19e-11 |

When h halves, Euler's error halves and RK4's drops by about 16. Fitting the slope gives a measured order of **1.00 for Euler and 4.02 for RK4**, which matches theory (first and fourth order). At h = 1 ms, RK4 is about 56,000 times more accurate than Euler for four function evaluations per step instead of one.

I also checked Euler's stability limit. On this equation each Euler step multiplies the distance from rest by (1 - h/tau), so with h/tau above 2 the solution oscillates and blows up instead of decaying. `python play.py blowup` shows all three regimes.

## Run it

Requires Python 3 with NumPy and Matplotlib.

```
pip install numpy matplotlib
python tests.py          # solver tests
python play.py decay     # Euler vs RK4 vs exact, saves decay.png
python play.py blowup    # Euler past its stability limit
```

## Files

| File | What it is |
|---|---|
| `solvers.py` | My Euler, RK4 and fixed-step integrator |
| `tests.py` | Tests: single steps against hand-computed values, errors against reference values, measured convergence order |
| `play.py` | Small demos that plot and print solver behavior |
