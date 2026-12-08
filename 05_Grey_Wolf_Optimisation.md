# 5. Grey Wolf Optimisation (GWO)

## Meaning

**Grey Wolf Optimisation (GWO)** is a swarm-intelligence optimization algorithm proposed by Seyedali Mirjalili, Seyed Mohammad Mirjalili, and Andrew Lewis in 2014. It mimics the **strict social dominance hierarchy** and **cooperative group-hunting mechanism** of grey wolves (*Canis lupus*) in the wild.

The four-tier pack hierarchy:
- **Alpha ($\alpha$):** The pack leader and best solution found so far.
- **Beta ($\beta$):** The second-best solution that advises the alpha and helps coordinate the pack.
- **Delta ($\delta$):** The third-best solution (scouts, sentinels, elders) that submits to $\alpha$ and $\beta$ while leading $\omega$.
- **Omega ($\omega$):** All remaining candidate wolves, which follow the top three leaders.

---

## What It Does

GWO performs continuous global optimization by simulating three phases of wolf hunting: **tracking/approaching**, **encircling**, and **attacking** prey (the unknown global optimum):

1. Every wolf updates its position around the centroid of the estimates guided by $\alpha$, $\beta$, and $\delta$.
2. A control parameter $a$ decreases linearly from $2$ to $0$ over the iterations:
   - When $|A| > 1$ (early iterations), wolves diverge to **explore** the search space broadly.
   - When $|A| < 1$ (later iterations), wolves converge tightly toward the prey to **exploit** the optimal region.
3. Random vector $C \in [0, 2]$ introduces stochastic obstacle/prey weighting to avoid stagnation in local optima.

In this implementation, GWO minimizes the **3D Sphere function** on $[-10, 10]^3$:

$$f(x_1, x_2, x_3) = x_1^2 + x_2^2 + x_3^2$$

whose global minimum is $f(0, 0, 0) = 0$.

---

## Algorithm

1. **Initialize:** Set pack size $N$, dimensions $D$, max iterations $T$, bounds $[x_{\min}, x_{\max}]$. Randomly place $N$ wolves in $[x_{\min}, x_{\max}]^D$.
2. **Initialize Leaders:** Set $\alpha, \beta, \delta$ scores to $+\infty$.
3. **For iteration $t = 1$ to $T$:**
   - **Evaluate & Rank:** Compute fitness $f(\mathbf{X}_i)$ for every wolf and update $\mathbf{X}_\alpha, \mathbf{X}_\beta, \mathbf{X}_\delta$ as the top 3 best solutions.
   - **Update Control Parameter:**
     $$a = 2 - 2\left(\frac{t}{T}\right)$$
   - **Encircle & Hunt Update:** For each wolf $i$ and each dimension $d$:
     - Compute coefficients for $\alpha, \beta, \delta$ ($k \in \{1, 2, 3\}$):
       $$A_k = 2 a r_1 - a, \quad C_k = 2 r_2 \quad (r_1, r_2 \sim U(0, 1))$$
     - Compute distance & candidate positions:
       $$D_\alpha = |C_1 X_{\alpha, d} - X_{i, d}|, \quad X_1 = X_{\alpha, d} - A_1 D_\alpha$$
       $$D_\beta = |C_2 X_{\beta, d} - X_{i, d}|, \quad X_2 = X_{\beta, d} - A_2 D_\beta$$
       $$D_\delta = |C_3 X_{\delta, d} - X_{i, d}|, \quad X_3 = X_{\delta, d} - A_3 D_\delta$$
     - Update wolf position (clamped to bounds):
       $$X_{i, d} = \text{clamp}\left(\frac{X_1 + X_2 + X_3}{3},\, x_{\min},\, x_{\max}\right)$$
4. **Output:** Return $\mathbf{X}_\alpha$ (and $\beta, \delta$) along with its fitness score.

---

## Pseudocode

```text
ALGORITHM GreyWolfOptimisation(N, D, T, minBound, maxBound)
    Initialize wolf positions X[0..N-1] randomly in [minBound, maxBound]^D
    alphaScore, betaScore, deltaScore <- INFINITY

    FOR iter <- 1 TO T DO
        FOR i <- 0 TO N - 1 DO
            fit <- Objective(X[i])
            Update top 3 leaders (alphaPos, betaPos, deltaPos) and their scores
        END FOR

        a <- 2.0 - 2.0 * (iter / T)

        FOR i <- 0 TO N - 1 DO
            FOR d <- 0 TO D - 1 DO
                A1 <- 2 * a * Random(0, 1) - a;  C1 <- 2 * Random(0, 1)
                X1 <- alphaPos[d] - A1 * |C1 * alphaPos[d] - X[i][d]|

                A2 <- 2 * a * Random(0, 1) - a;  C2 <- 2 * Random(0, 1)
                X2 <- betaPos[d]  - A2 * |C2 * betaPos[d]  - X[i][d]|

                A3 <- 2 * a * Random(0, 1) - a;  C3 <- 2 * Random(0, 1)
                X3 <- deltaPos[d] - A3 * |C3 * deltaPos[d] - X[i][d]|

                X[i][d] <- Clamp((X1 + X2 + X3) / 3.0, minBound, maxBound)
            END FOR
        END FOR
    END FOR

    RETURN alphaPos, alphaScore
END ALGORITHM
```

---

## C++ Code (Without Comments)

Source file: [`05_Grey_Wolf_Optimisation.cpp`](05_Grey_Wolf_Optimisation.cpp)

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

double sphere(const std::vector<double>& x) {
    double sum = 0.0;
    for (double v : x) sum += v * v;
    return sum;
}

int main() {
    const int numWolves = 25;
    const int dims = 3;
    const int maxIter = 50;
    const double minBound = -10.0;
    const double maxBound = 10.0;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> posDist(minBound, maxBound);
    std::uniform_real_distribution<double> rand01(0.0, 1.0);

    std::vector<std::vector<double>> wolves(numWolves, std::vector<double>(dims));
    for (int i = 0; i < numWolves; ++i) {
        for (int d = 0; d < dims; ++d) {
            wolves[i][d] = posDist(rng);
        }
    }

    std::vector<double> alphaPos(dims, 0.0), betaPos(dims, 0.0), deltaPos(dims, 0.0);
    double alphaScore = 1e18, betaScore = 1e18, deltaScore = 1e18;

    std::cout << "=== Grey Wolf Optimisation: Minimize 3D Sphere Function ===\n";
    std::cout << "Pack Size: " << numWolves << ", Dimensions: " << dims
              << ", Iterations: " << maxIter << "\n\n";

    for (int iter = 1; iter <= maxIter; ++iter) {
        for (int i = 0; i < numWolves; ++i) {
            double fit = sphere(wolves[i]);
            if (fit < alphaScore) {
                deltaScore = betaScore;
                deltaPos = betaPos;
                betaScore = alphaScore;
                betaPos = alphaPos;
                alphaScore = fit;
                alphaPos = wolves[i];
            } else if (fit < betaScore) {
                deltaScore = betaScore;
                deltaPos = betaPos;
                betaScore = fit;
                betaPos = wolves[i];
            } else if (fit < deltaScore) {
                deltaScore = fit;
                deltaPos = wolves[i];
            }
        }

        double a = 2.0 - 2.0 * (static_cast<double>(iter) / maxIter);

        for (int i = 0; i < numWolves; ++i) {
            for (int d = 0; d < dims; ++d) {
                double A1 = 2.0 * a * rand01(rng) - a;
                double C1 = 2.0 * rand01(rng);
                double D_alpha = std::abs(C1 * alphaPos[d] - wolves[i][d]);
                double X1 = alphaPos[d] - A1 * D_alpha;

                double A2 = 2.0 * a * rand01(rng) - a;
                double C2 = 2.0 * rand01(rng);
                double D_beta = std::abs(C2 * betaPos[d] - wolves[i][d]);
                double X2 = betaPos[d] - A2 * D_beta;

                double A3 = 2.0 * a * rand01(rng) - a;
                double C3 = 2.0 * rand01(rng);
                double D_delta = std::abs(C3 * deltaPos[d] - wolves[i][d]);
                double X3 = deltaPos[d] - A3 * D_delta;

                wolves[i][d] = clampVal((X1 + X2 + X3) / 3.0, minBound, maxBound);
            }
        }

        if (iter == 1 || iter % 5 == 0 || iter == maxIter) {
            std::cout << "Iter " << std::setw(2) << iter
                      << " | Alpha = (" << std::fixed << std::setprecision(6)
                      << std::setw(9) << alphaPos[0] << ", "
                      << std::setw(9) << alphaPos[1] << ", "
                      << std::setw(9) << alphaPos[2] << ")"
                      << " | Score = " << alphaScore << "\n";
        }
    }

    std::cout << "\n--- Final Pack Hierarchy ---\n";
    std::cout << "Alpha Position : (" << std::fixed << std::setprecision(6)
              << alphaPos[0] << ", " << alphaPos[1] << ", " << alphaPos[2] << ") | Score: " << alphaScore << "\n";
    std::cout << "Beta  Position : (" << betaPos[0] << ", " << betaPos[1] << ", " << betaPos[2]
              << ") | Score: " << betaScore << "\n";
    std::cout << "Delta Position : (" << deltaPos[0] << ", " << deltaPos[1] << ", " << deltaPos[2]
              << ") | Score: " << deltaScore << "\n";
    return 0;
}
```

---

## Verified Output

```text
=== Grey Wolf Optimisation: Minimize 3D Sphere Function ===
Pack Size: 25, Dimensions: 3, Iterations: 50

Iter  1 | Alpha = (-1.531970, -2.102370, -4.130236) | Score = 23.825745
Iter  5 | Alpha = ( 0.167118,  0.449147, -0.313867) | Score = 0.328174
Iter 10 | Alpha = (-0.009437,  0.009281,  0.005373) | Score = 0.000204
Iter 15 | Alpha = ( 0.000459,  0.000020,  0.000542) | Score = 0.000001
Iter 20 | Alpha = (-0.000023, -0.000027,  0.000012) | Score = 0.000000
Iter 25 | Alpha = (-0.000001,  0.000003,  0.000000) | Score = 0.000000
Iter 30 | Alpha = (-0.000000, -0.000000,  0.000000) | Score = 0.000000
Iter 35 | Alpha = (-0.000000, -0.000000,  0.000000) | Score = 0.000000
Iter 40 | Alpha = (-0.000000, -0.000000,  0.000000) | Score = 0.000000
Iter 45 | Alpha = (-0.000000, -0.000000,  0.000000) | Score = 0.000000
Iter 50 | Alpha = (-0.000000, -0.000000,  0.000000) | Score = 0.000000

--- Final Pack Hierarchy ---
Alpha Position : (-0.000000, -0.000000, 0.000000) | Score: 0.000000
Beta  Position : (-0.000000, -0.000000, 0.000000) | Score: 0.000000
Delta Position : (-0.000000, -0.000000, 0.000000) | Score: 0.000000
```
