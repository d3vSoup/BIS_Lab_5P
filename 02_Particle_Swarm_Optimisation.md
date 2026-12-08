# 2. Particle Swarm Optimisation (PSO)

## Meaning

**Particle Swarm Optimisation (PSO)** is a swarm-intelligence metaheuristic optimization technique proposed by James Kennedy and Russell Eberhart in 1995. It is inspired by the collective social behavior of **bird flocking** and **fish schooling**, where individuals share information to locate food sources or avoid predators.

Key concepts:
- **Swarm:** A population of candidate solutions moving continuously through a $D$-dimensional search space.
- **Particle:** An individual agent with a current **position** $\mathbf{x}_i$ and **velocity** $\mathbf{v}_i$.
- **Personal Best ($\mathbf{pBest}_i$):** The best position that particle $i$ has personally visited so far.
- **Global Best ($\mathbf{gBest}$):** The best position discovered by any particle in the entire swarm so far.
- **Inertia Weight ($w$):** Controls how much of the particle's previous velocity is retained (balances exploration vs. exploitation).
- **Cognitive Coefficient ($c_1$):** Pulls the particle toward its own $\mathbf{pBest}_i$.
- **Social Coefficient ($c_2$):** Pulls the particle toward the swarm's $\mathbf{gBest}$.

---

## What It Does

PSO optimizes continuous, nonlinear, and multimodal functions without needing gradient information:

1. Each particle flies through the search space by adjusting its trajectory dynamically based on both its **own experience** ($\mathbf{pBest}$) and the **collective knowledge of the swarm** ($\mathbf{gBest}$).
2. Random weights $r_1, r_2 \in [0, 1]$ inject stochasticity so particles explore varied trajectories around promising regions.
3. Velocity clamping keeps particles from exploding outside the search bounds, ensuring stable convergence.

In this implementation, PSO minimizes the **2D Rastrigin function** on $[-5.12, 5.12]^2$:

$$f(x, y) = 20 + \left(x^2 - 10\cos(2\pi x)\right) + \left(y^2 - 10\cos(2\pi y)\right)$$

which has many local minima and a unique global minimum of $f(0, 0) = 0$.

---

## Algorithm

1. **Initialize Parameters:** Set swarm size $N$, dimensions $D$, max iterations $T$, bounds $[x_{\min}, x_{\max}]$, inertia $w$, and acceleration constants $c_1, c_2$.
2. **Initialize Swarm:**
   - For each particle $i = 1 \dots N$, initialize position $\mathbf{x}_i$ uniformly in $[x_{\min}, x_{\max}]^D$ and velocity $\mathbf{v}_i$ in $[-1, 1]^D$.
   - Set $\mathbf{pBest}_i = \mathbf{x}_i$ and evaluate $f(\mathbf{pBest}_i)$.
   - Set $\mathbf{gBest}$ to the particle with minimum fitness.
3. **Iterate for $t = 1$ to $T$:**
   - For each particle $i$ and each dimension $d$:
     - Draw random scalars $r_1, r_2 \sim U(0, 1)$.
     - Update velocity:
       $$v_{i,d} \leftarrow w v_{i,d} + c_1 r_1 (pBest_{i,d} - x_{i,d}) + c_2 r_2 (gBest_d - x_{i,d})$$
     - Clamp velocity $v_{i,d}$ to $[-2, 2]$.
     - Update and clamp position:
       $$x_{i,d} \leftarrow \text{clamp}(x_{i,d} + v_{i,d}, x_{\min}, x_{\max})$$
   - Evaluate new fitness $f(\mathbf{x}_i)$.
   - If $f(\mathbf{x}_i) < f(\mathbf{pBest}_i)$, update $\mathbf{pBest}_i = \mathbf{x}_i$.
   - If $f(\mathbf{x}_i) < f(\mathbf{gBest})$, update $\mathbf{gBest} = \mathbf{x}_i$.
4. **Output:** Return $\mathbf{gBest}$ and $f(\mathbf{gBest})$.

---

## Pseudocode

```text
ALGORITHM ParticleSwarmOptimisation(N, D, T, minBound, maxBound, w, c1, c2)
    FOR i <- 1 TO N DO
        pos[i] <- RandomVector(D, minBound, maxBound)
        vel[i] <- RandomVector(D, -1, 1)
        pBest[i] <- pos[i]
        pBestVal[i] <- Objective(pos[i])
    END FOR

    gBest, gBestVal <- Minimum among all (pBest[i], pBestVal[i])

    FOR iter <- 1 TO T DO
        FOR i <- 1 TO N DO
            FOR d <- 1 TO D DO
                r1 <- Random(0, 1)
                r2 <- Random(0, 1)
                vel[i][d] <- w * vel[i][d]
                           + c1 * r1 * (pBest[i][d] - pos[i][d])
                           + c2 * r2 * (gBest[d] - pos[i][d])
                vel[i][d] <- Clamp(vel[i][d], -2.0, 2.0)
                pos[i][d] <- Clamp(pos[i][d] + vel[i][d], minBound, maxBound)
            END FOR

            val <- Objective(pos[i])
            IF val < pBestVal[i] THEN
                pBestVal[i] <- val
                pBest[i] <- pos[i]
                IF val < gBestVal THEN
                    gBestVal <- val
                    gBest <- pos[i]
                END IF
            END IF
        END FOR
    END FOR

    RETURN gBest, gBestVal
END ALGORITHM
```

---

## C++ Code (Without Comments)

Source file: [`02_Particle_Swarm_Optimisation.cpp`](02_Particle_Swarm_Optimisation.cpp)

```cpp
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

double clampVal(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

double rastrigin(const std::vector<double>& pos) {
    const double pi = std::acos(-1.0);
    double sum = 10.0 * pos.size();
    for (double x : pos) {
        sum += x * x - 10.0 * std::cos(2.0 * pi * x);
    }
    return sum;
}

struct Particle {
    std::vector<double> pos;
    std::vector<double> vel;
    std::vector<double> pBest;
    double pBestVal;
};

int main() {
    const int numParticles = 30;
    const int dims = 2;
    const int maxIter = 50;
    const double minBound = -5.12;
    const double maxBound = 5.12;
    const double w = 0.7;
    const double c1 = 1.5;
    const double c2 = 1.5;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> posDist(minBound, maxBound);
    std::uniform_real_distribution<double> velDist(-1.0, 1.0);
    std::uniform_real_distribution<double> rand01(0.0, 1.0);

    std::vector<Particle> swarm(numParticles);
    std::vector<double> gBest(dims, 0.0);
    double gBestVal = 1e18;

    for (int i = 0; i < numParticles; ++i) {
        swarm[i].pos.resize(dims);
        swarm[i].vel.resize(dims);
        for (int d = 0; d < dims; ++d) {
            swarm[i].pos[d] = posDist(rng);
            swarm[i].vel[d] = velDist(rng);
        }
        swarm[i].pBest = swarm[i].pos;
        swarm[i].pBestVal = rastrigin(swarm[i].pos);
        if (swarm[i].pBestVal < gBestVal) {
            gBestVal = swarm[i].pBestVal;
            gBest = swarm[i].pBest;
        }
    }

    std::cout << "=== Particle Swarm Optimisation: Minimize 2D Rastrigin Function ===\n";
    std::cout << "Swarm Size: " << numParticles << ", Iterations: " << maxIter
              << ", w = " << w << ", c1 = " << c1 << ", c2 = " << c2 << "\n\n";

    for (int iter = 1; iter <= maxIter; ++iter) {
        for (auto& p : swarm) {
            for (int d = 0; d < dims; ++d) {
                double r1 = rand01(rng);
                double r2 = rand01(rng);
                p.vel[d] = w * p.vel[d]
                         + c1 * r1 * (p.pBest[d] - p.pos[d])
                         + c2 * r2 * (gBest[d] - p.pos[d]);
                p.vel[d] = clampVal(p.vel[d], -2.0, 2.0);
                p.pos[d] = clampVal(p.pos[d] + p.vel[d], minBound, maxBound);
            }

            double val = rastrigin(p.pos);
            if (val < p.pBestVal) {
                p.pBestVal = val;
                p.pBest = p.pos;
                if (val < gBestVal) {
                    gBestVal = val;
                    gBest = p.pos;
                }
            }
        }

        if (iter == 1 || iter % 5 == 0 || iter == maxIter) {
            std::cout << "Iter " << std::setw(2) << iter
                      << " | gBest = (" << std::fixed << std::setprecision(6)
                      << std::setw(9) << gBest[0] << ", " << std::setw(9) << gBest[1] << ")"
                      << " | f(x, y) = " << gBestVal << "\n";
        }
    }

    std::cout << "\n--- Final Optimal Solution ---\n";
    std::cout << "Global Best Position : (" << std::fixed << std::setprecision(6)
              << gBest[0] << ", " << gBest[1] << ")\n";
    std::cout << "Minimum Value f(x,y) : " << gBestVal << "\n";
    return 0;
}
```

---

## Verified Output

```text
=== Particle Swarm Optimisation: Minimize 2D Rastrigin Function ===
Swarm Size: 30, Iterations: 50, w = 0.7, c1 = 1.5, c2 = 1.5

Iter  1 | gBest = ( 0.907048, -0.153651) | f(x, y) = 6.813149
Iter  5 | gBest = (-0.063823,  0.920271) | f(x, y) = 2.873062
Iter 10 | gBest = ( 0.000626,  0.961186) | f(x, y) = 1.219866
Iter 15 | gBest = (-0.015719, -0.062253) | f(x, y) = 0.808130
Iter 20 | gBest = (-0.041362, -0.033834) | f(x, y) = 0.563771
Iter 25 | gBest = (-0.007522,  0.011067) | f(x, y) = 0.035514
Iter 30 | gBest = ( 0.000509,  0.008009) | f(x, y) = 0.012775
Iter 35 | gBest = (-0.000287, -0.000225) | f(x, y) = 0.000026
Iter 40 | gBest = (-0.000287, -0.000225) | f(x, y) = 0.000026
Iter 45 | gBest = (-0.000287, -0.000225) | f(x, y) = 0.000026
Iter 50 | gBest = (-0.000287, -0.000225) | f(x, y) = 0.000026

--- Final Optimal Solution ---
Global Best Position : (-0.000287, -0.000225)
Minimum Value f(x,y) : 0.000026
```
