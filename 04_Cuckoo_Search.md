# 4. Cuckoo Search (CS)

## Meaning

**Cuckoo Search (CS)** is a nature-inspired metaheuristic algorithm developed by Xin-She Yang and Suash Deb in 2009. It is modeled on the **obligate brood parasitism** of certain cuckoo species that lay their eggs in the nests of host birds, combined with **Lévy flight** foraging behavior observed in birds and insects.

Key concepts:
- **Host Nest:** Represents a candidate solution in the search space (one egg in a nest = one solution).
- **Cuckoo Egg:** A newly generated solution produced via a Lévy flight random walk.
- **Lévy Flight:** A heavy-tailed random walk where most steps are short local moves, occasionally punctuated by long jumps that efficiently explore distant regions of the search space.
- **Discovery Probability ($p_a \in [0, 1]$):** The probability that a host bird discovers an alien egg and abandons/replaces the nest with a new solution.

---

## What It Does

Cuckoo Search efficiently balances global exploration and local exploitation with very few tuning parameters:

1. **Global Exploration via Lévy Flights:** Because Lévy flight step sizes follow a power-law heavy-tailed distribution, cuckoos explore much more effectively than standard isotropic Gaussian random walks.
2. **Greedy Nest Replacement:** A newly generated cuckoo solution replaces a randomly chosen nest $j$ if it has better fitness.
3. **Nest Abandonment ($p_a$):** A fraction $p_a$ of nests are randomly discovered and replaced using biased random walks, maintaining diversity and preventing stagnation.

In this implementation, Cuckoo Search uses **Mantegna's algorithm** to generate Lévy flights ($\beta = 1.5$) and minimizes the **2D Rosenbrock banana function** on $[-5, 5]^2$:

$$f(x, y) = (1 - x)^2 + 100(y - x^2)^2$$

whose global minimum is $f(1, 1) = 0$ inside a narrow curved valley.

---

## Algorithm

1. **Initialize Parameters:** Set number of nests $n$, dimensions $D$, max iterations $T$, discovery rate $p_a = 0.25$, Lévy exponent $\beta = 1.5$, step scale $\alpha$, and domain bounds.
2. **Compute Mantegna $\sigma_u$:**
   $$\sigma_u = \left(\frac{\Gamma(1 + \beta)\sin(\pi \beta / 2)}{\Gamma((1 + \beta)/2) \cdot \beta \cdot 2^{(\beta - 1)/2}}\right)^{1/\beta}$$
3. **Initialize Nests:** Generate $n$ random nests $\mathbf{x}_i$ in $[x_{\min}, x_{\max}]^D$, evaluate $f(\mathbf{x}_i)$, and find $\mathbf{x}_{\text{best}}$.
4. **Repeat for $t = 1$ to $T$:**
   - **Generate Cuckoo via Lévy Flight:** Pick a random nest $i$. For each dimension $d$:
     - Draw $u \sim \mathcal{N}(0, \sigma_u^2)$ and $v \sim \mathcal{N}(0, 1)$.
     - Compute step $s = \frac{u}{|v|^{1/\beta}}$.
     - Update $x_{\text{new}, d} = \text{clamp}\big(x_{i,d} + \alpha \cdot s \cdot (x_{i,d} - x_{\text{best},d}),\, x_{\min},\, x_{\max}\big)$.
   - **Evaluate & Replace:** Pick a random nest $j$. If $f(\mathbf{x}_{\text{new}}) < f(\mathbf{x}_j)$, replace nest $j$ with $\mathbf{x}_{\text{new}}$.
   - **Abandon Worse Nests:** For each nest $k = 1 \dots n$, with probability $p_a$:
     - Pick two random nests $r_1, r_2$ and step size $\epsilon \sim U(0, 1)$.
     - Construct $\mathbf{x}_{\text{cand}} = \mathbf{x}_k + \epsilon (\mathbf{x}_{r_1} - \mathbf{x}_{r_2})$ (clamped to bounds).
     - Replace nest $k$ if $f(\mathbf{x}_{\text{cand}}) < f(\mathbf{x}_k)$.
   - **Rank & Update:** Update $\mathbf{x}_{\text{best}}$ if a better nest is found.
5. **Output:** Return $\mathbf{x}_{\text{best}}$ and $f(\mathbf{x}_{\text{best}})$.

---

## Pseudocode

```text
ALGORITHM CuckooSearch(n, D, T, pa, beta, alpha, minBound, maxBound)
    Compute sigmaU using Mantegna's formula for beta
    Initialize n host nests randomly within [minBound, maxBound]
    Evaluate fitness of all nests
    bestNest <- nest with minimum fitness

    FOR iter <- 1 TO T DO
        i <- RandomInt(0, n - 1)
        FOR d <- 0 TO D - 1 DO
            u <- Normal(0, sigmaU)
            v <- Normal(0, 1)
            step <- u / (|v|^(1 / beta))
            newSol[d] <- Clamp(nests[i][d] + alpha * step * (nests[i][d] - bestNest[d]), minBound, maxBound)
        END FOR

        j <- RandomInt(0, n - 1)
        IF Objective(newSol) < fitness[j] THEN
            nests[j] <- newSol
            fitness[j] <- Objective(newSol)
        END IF

        FOR k <- 0 TO n - 1 DO
            IF Random(0, 1) < pa THEN
                r1, r2 <- RandomInt(0, n - 1)
                stepSize <- Random(0, 1)
                cand <- Clamp(nests[k] + stepSize * (nests[r1] - nests[r2]), minBound, maxBound)
                IF Objective(cand) < fitness[k] THEN
                    nests[k] <- cand
                    fitness[k] <- Objective(cand)
                END IF
            END IF
        END FOR

        Update bestNest if a lower fitness nest exists
    END FOR

    RETURN bestNest, bestFit
END ALGORITHM
```

---

## C++ Code (Without Comments)

Source file: [`04_Cuckoo_Search.cpp`](04_Cuckoo_Search.cpp)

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

double objective(const std::vector<double>& x) {
    double a = 1.0 - x[0];
    double b = x[1] - x[0] * x[0];
    return a * a + 100.0 * b * b;
}

int main() {
    const int numNests = 25;
    const int dims = 2;
    const int maxIter = 200;
    const double pa = 0.25;
    const double beta = 1.5;
    const double alpha = 0.05;
    const double minBound = -5.0;
    const double maxBound = 5.0;

    const double pi = std::acos(-1.0);
    double num = std::tgamma(1.0 + beta) * std::sin(pi * beta / 2.0);
    double den = std::tgamma((1.0 + beta) / 2.0) * beta * std::pow(2.0, (beta - 1.0) / 2.0);
    double sigmaU = std::pow(num / den, 1.0 / beta);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> boundDist(minBound, maxBound);
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    std::uniform_int_distribution<int> nestIdx(0, numNests - 1);
    std::normal_distribution<double> normU(0.0, sigmaU);
    std::normal_distribution<double> normV(0.0, 1.0);

    std::vector<std::vector<double>> nests(numNests, std::vector<double>(dims));
    std::vector<double> fitness(numNests);

    for (int i = 0; i < numNests; ++i) {
        for (int d = 0; d < dims; ++d) {
            nests[i][d] = boundDist(rng);
        }
        fitness[i] = objective(nests[i]);
    }

    int bestIdx = static_cast<int>(std::min_element(fitness.begin(), fitness.end()) - fitness.begin());
    std::vector<double> bestNest = nests[bestIdx];
    double bestFit = fitness[bestIdx];

    std::cout << "=== Cuckoo Search: Minimize 2D Rosenbrock Function ===\n";
    std::cout << "Nests: " << numNests << ", Iterations: " << maxIter
              << ", Discovery Rate (pa): " << pa << "\n\n";

    for (int iter = 1; iter <= maxIter; ++iter) {
        int i = nestIdx(rng);
        std::vector<double> newSol = nests[i];
        for (int d = 0; d < dims; ++d) {
            double u = normU(rng);
            double v = normV(rng);
            double step = u / std::pow(std::abs(v) + 1e-12, 1.0 / beta);
            newSol[d] += alpha * step * (nests[i][d] - bestNest[d]);
            newSol[d] = clampVal(newSol[d], minBound, maxBound);
        }

        double newFit = objective(newSol);
        int j = nestIdx(rng);
        if (newFit < fitness[j]) {
            nests[j] = newSol;
            fitness[j] = newFit;
        }

        for (int k = 0; k < numNests; ++k) {
            if (prob(rng) < pa) {
                int r1 = nestIdx(rng);
                int r2 = nestIdx(rng);
                double stepSize = prob(rng);
                std::vector<double> cand(dims);
                for (int d = 0; d < dims; ++d) {
                    cand[d] = nests[k][d] + stepSize * (nests[r1][d] - nests[r2][d]);
                    cand[d] = clampVal(cand[d], minBound, maxBound);
                }
                double candFit = objective(cand);
                if (candFit < fitness[k]) {
                    nests[k] = cand;
                    fitness[k] = candFit;
                }
            }
        }

        bestIdx = static_cast<int>(std::min_element(fitness.begin(), fitness.end()) - fitness.begin());
        if (fitness[bestIdx] < bestFit) {
            bestFit = fitness[bestIdx];
            bestNest = nests[bestIdx];
        }

        if (iter == 1 || iter % 25 == 0 || iter == maxIter) {
            std::cout << "Iter " << std::setw(3) << iter
                      << " | Best Nest = (" << std::fixed << std::setprecision(6)
                      << std::setw(9) << bestNest[0] << ", " << std::setw(9) << bestNest[1] << ")"
                      << " | f(x, y) = " << bestFit << "\n";
        }
    }

    std::cout << "\n--- Final Optimal Solution ---\n";
    std::cout << "Best Nest (x, y)     : (" << std::fixed << std::setprecision(6)
              << bestNest[0] << ", " << bestNest[1] << ")\n";
    std::cout << "Minimum Value f(x,y) : " << bestFit << "\n";
    return 0;
}
```

---

## Verified Output

```text
=== Cuckoo Search: Minimize 2D Rosenbrock Function ===
Nests: 25, Iterations: 200, Discovery Rate (pa): 0.25

Iter   1 | Best Nest = ( 0.632882, -1.145835) | f(x, y) = 239.262263
Iter  25 | Best Nest = ( 0.873884,  0.868680) | f(x, y) = 1.118561
Iter  50 | Best Nest = ( 1.048245,  1.147510) | f(x, y) = 0.239434
Iter  75 | Best Nest = ( 0.897353,  0.810626) | f(x, y) = 0.013434
Iter 100 | Best Nest = ( 1.024092,  1.046817) | f(x, y) = 0.000960
Iter 125 | Best Nest = ( 1.024092,  1.046817) | f(x, y) = 0.000960
Iter 150 | Best Nest = ( 1.007641,  1.015573) | f(x, y) = 0.000064
Iter 175 | Best Nest = ( 1.005337,  1.010651) | f(x, y) = 0.000029
Iter 200 | Best Nest = ( 0.999878,  0.999827) | f(x, y) = 0.000001

--- Final Optimal Solution ---
Best Nest (x, y)     : (0.999878, 0.999827)
Minimum Value f(x,y) : 0.000001
```
