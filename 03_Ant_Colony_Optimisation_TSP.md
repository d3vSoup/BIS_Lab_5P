# 3. Ant Colony Optimisation (ACO) using Travelling Salesman Problem (TSP)

## Meaning

**Ant Colony Optimisation (ACO)** is a probabilistic, swarm-intelligence algorithm introduced by Marco Dorigo in 1992. It is inspired by the foraging behavior of **real ant colonies**, which discover shortest paths between their nest and food sources through **stigmergy** — indirect communication via chemical trails called **pheromones**.

Key concepts:
- **Pheromone ($\tau_{ij}$):** A learned desirability value on edge $(i, j)$ representing collective colony experience.
- **Heuristic Visibility ($\eta_{ij} = 1 / d_{ij}$):** Local greedy attractiveness of moving from city $i$ to city $j$ based on inverse distance.
- **Evaporation Rate ($\rho$):** Controls how fast old pheromones decay, preventing premature convergence to suboptimal tours.
- **Pheromone Importance ($\alpha$) & Heuristic Importance ($\beta$):** Parameters balancing exploitation of pheromone history ($\alpha$) versus short-edge heuristic preference ($\beta$).
- **Travelling Salesman Problem (TSP):** An NP-hard combinatorial optimization problem asking for the shortest Hamiltonian cycle that visits every city exactly once and returns to the starting city.

---

## What It Does

ACO solves discrete graph and routing problems like TSP by running multiple artificial ants concurrently across iterations:

1. **Tour Construction:** Each ant starts at a city and builds a complete TSP tour step by step. At city $i$, it chooses an unvisited city $j$ probabilistically using both pheromone intensity $\tau_{ij}$ and inverse distance $\eta_{ij}$.
2. **Global Feedback:** Shorter tours receive proportionally larger pheromone deposits ($\Delta\tau = Q / L_k$).
3. **Evaporation:** Pheromones on all edges evaporate by $(1 - \rho)$ each iteration so poor edges fade while edges shared by short tours reinforce each other.

In this implementation, ACO solves a **5-city symmetric TSP (`A, B, C, D, E`)** and discovers the exact optimal tour of total length **32**.

---

## Algorithm

1. **Initialize:** Define distance matrix $d_{ij}$ for $n$ cities, set uniform initial pheromone $\tau_{ij} = 1.0$, and choose parameters $m$ (ants), $T$ (iterations), $\alpha$, $\beta$, $\rho$, and $Q$.
2. **For each iteration $t = 1$ to $T$:**
   - **Construct Tours:** For each ant $k = 1 \dots m$:
     - Place ant $k$ on starting city $c_0 = k \bmod n$ and mark $c_0$ visited.
     - Repeat $n - 1$ times from current city $i$:
       - For every unvisited city $j$, compute desirability $w_{ij} = (\tau_{ij})^\alpha \cdot (1 / d_{ij})^\beta$.
       - Select next city $j$ via roulette-wheel probability:
         $$P_{ij} = \frac{w_{ij}}{\sum_{u \notin \text{visited}} w_{iu}}$$
       - Move to $j$, mark $j$ visited, and add $d_{ij}$ to tour length $L_k$.
     - Return to $c_0$ and add $d_{\text{last}, c_0}$ to $L_k$.
     - Update global best tour if $L_k < L_{\text{best}}$.
   - **Evaporate Pheromones:** For every edge $(i, j)$, set $\tau_{ij} \leftarrow (1 - \rho) \tau_{ij}$.
   - **Deposit Pheromones:** For each ant $k$, add $\Delta\tau_k = Q / L_k$ to every undirected edge $(u, v)$ in ant $k$'s tour.
3. **Output:** Return the shortest TSP tour and its total distance.

---

## Pseudocode

```text
ALGORITHM ACO_TSP(n, dist, numAnts, maxIter, alpha, beta, rho, Q)
    Initialize pheromone[i][j] <- 1.0 for all i, j in 0..n-1
    bestLength <- INFINITY
    bestTour <- empty

    FOR iter <- 1 TO maxIter DO
        FOR k <- 1 TO numAnts DO
            visited <- array of false
            start <- k MOD n
            tour[k] <- [start]
            visited[start] <- true
            curr <- start
            length[k] <- 0

            FOR step <- 1 TO n - 1 DO
                FOR next <- 0 TO n - 1 DO
                    IF NOT visited[next] THEN
                        prob[next] <- (pheromone[curr][next]^alpha) * ((1 / dist[curr][next])^beta)
                    ELSE
                        prob[next] <- 0
                    END IF
                END FOR

                chosen <- RouletteWheelSelect(prob)
                Append chosen to tour[k]
                visited[chosen] <- true
                length[k] <- length[k] + dist[curr][chosen]
                curr <- chosen
            END FOR

            length[k] <- length[k] + dist[curr][start]
            Append start to tour[k]

            IF length[k] < bestLength THEN
                bestLength <- length[k]
                bestTour <- tour[k]
            END IF
        END FOR

        FOR all edges (i, j) DO
            pheromone[i][j] <- pheromone[i][j] * (1 - rho)
        END FOR

        FOR k <- 1 TO numAnts DO
            deposit <- Q / length[k]
            FOR each edge (u, v) in tour[k] DO
                pheromone[u][v] <- pheromone[u][v] + deposit
                pheromone[v][u] <- pheromone[v][u] + deposit
            END FOR
        END FOR
    END FOR

    RETURN bestTour, bestLength
END ALGORITHM
```

---

## C++ Code (Without Comments)

Source file: [`03_Ant_Colony_Optimisation_TSP.cpp`](03_Ant_Colony_Optimisation_TSP.cpp)

```cpp
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    const int n = 5;
    const int numAnts = 10;
    const int maxIter = 30;
    const double alpha = 1.0;
    const double beta = 2.0;
    const double rho = 0.5;
    const double Q = 100.0;

    std::vector<std::string> cityNames = {"A", "B", "C", "D", "E"};
    std::vector<std::vector<double>> dist = {
        { 0, 12, 10, 19,  8},
        {12,  0,  3,  7,  6},
        {10,  3,  0,  6, 20},
        {19,  7,  6,  0,  4},
        { 8,  6, 20,  4,  0}
    };

    std::vector<std::vector<double>> pheromone(n, std::vector<double>(n, 1.0));
    std::mt19937 rng(42);

    std::vector<int> bestTour;
    double bestLength = 1e18;

    std::cout << "=== Ant Colony Optimisation: Travelling Salesman Problem (5 Cities) ===\n";
    std::cout << "Distance Matrix:\n    ";
    for (const auto& name : cityNames) std::cout << std::setw(4) << name;
    std::cout << "\n";
    for (int i = 0; i < n; ++i) {
        std::cout << " " << cityNames[i] << "  ";
        for (int j = 0; j < n; ++j) {
            std::cout << std::setw(4) << static_cast<int>(dist[i][j]);
        }
        std::cout << "\n";
    }
    std::cout << "\n";

    for (int iter = 1; iter <= maxIter; ++iter) {
        std::vector<std::vector<int>> antTours(numAnts);
        std::vector<double> antLengths(numAnts, 0.0);

        for (int k = 0; k < numAnts; ++k) {
            std::vector<bool> visited(n, false);
            int start = k % n;
            antTours[k].push_back(start);
            visited[start] = true;
            int curr = start;

            for (int step = 1; step < n; ++step) {
                std::vector<double> probs(n, 0.0);
                double sumProb = 0.0;

                for (int next = 0; next < n; ++next) {
                    if (!visited[next]) {
                        double tau = std::pow(pheromone[curr][next], alpha);
                        double eta = std::pow(1.0 / dist[curr][next], beta);
                        probs[next] = tau * eta;
                        sumProb += probs[next];
                    }
                }

                std::uniform_real_distribution<double> wheel(0.0, sumProb);
                double r = wheel(rng);
                double cumulative = 0.0;
                int chosen = -1;
                for (int next = 0; next < n; ++next) {
                    if (!visited[next]) {
                        cumulative += probs[next];
                        if (cumulative >= r) {
                            chosen = next;
                            break;
                        }
                    }
                }
                if (chosen == -1) {
                    for (int next = 0; next < n; ++next) {
                        if (!visited[next]) {
                            chosen = next;
                            break;
                        }
                    }
                }

                antTours[k].push_back(chosen);
                visited[chosen] = true;
                antLengths[k] += dist[curr][chosen];
                curr = chosen;
            }

            antLengths[k] += dist[curr][start];
            antTours[k].push_back(start);

            if (antLengths[k] < bestLength) {
                bestLength = antLengths[k];
                bestTour = antTours[k];
            }
        }

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                pheromone[i][j] *= (1.0 - rho);
            }
        }

        for (int k = 0; k < numAnts; ++k) {
            double deposit = Q / antLengths[k];
            for (int step = 0; step < n; ++step) {
                int u = antTours[k][step];
                int v = antTours[k][step + 1];
                pheromone[u][v] += deposit;
                pheromone[v][u] += deposit;
            }
        }

        if (iter == 1 || iter % 5 == 0 || iter == maxIter) {
            std::cout << "Iter " << std::setw(2) << iter << " | Best Tour: ";
            for (size_t i = 0; i < bestTour.size(); ++i) {
                std::cout << cityNames[bestTour[i]] << (i + 1 < bestTour.size() ? " -> " : "");
            }
            std::cout << " | Distance = " << std::fixed << std::setprecision(2) << bestLength << "\n";
        }
    }

    std::cout << "\n--- Final Optimal TSP Tour ---\n";
    std::cout << "Best Route    : ";
    for (size_t i = 0; i < bestTour.size(); ++i) {
        std::cout << cityNames[bestTour[i]] << (i + 1 < bestTour.size() ? " -> " : "");
    }
    std::cout << "\nTotal Distance: " << std::fixed << std::setprecision(2) << bestLength << "\n";
    return 0;
}
```

---

## Verified Output

```text
=== Ant Colony Optimisation: Travelling Salesman Problem (5 Cities) ===
Distance Matrix:
       A   B   C   D   E
 A     0  12  10  19   8
 B    12   0   3   7   6
 C    10   3   0   6  20
 D    19   7   6   0   4
 E     8   6  20   4   0

Iter  1 | Best Tour: B -> C -> A -> E -> D -> B | Distance = 32.00
Iter  5 | Best Tour: B -> C -> A -> E -> D -> B | Distance = 32.00
Iter 10 | Best Tour: B -> C -> A -> E -> D -> B | Distance = 32.00
Iter 15 | Best Tour: B -> C -> A -> E -> D -> B | Distance = 32.00
Iter 20 | Best Tour: B -> C -> A -> E -> D -> B | Distance = 32.00
Iter 25 | Best Tour: B -> C -> A -> E -> D -> B | Distance = 32.00
Iter 30 | Best Tour: B -> C -> A -> E -> D -> B | Distance = 32.00

--- Final Optimal TSP Tour ---
Best Route    : B -> C -> A -> E -> D -> B
Total Distance: 32.00
```
