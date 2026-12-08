# 1. Genetic Algorithm (GA)

## Meaning

A **Genetic Algorithm (GA)** is a population-based metaheuristic optimization algorithm inspired by **Charles Darwin's theory of natural selection and biological evolution**. Introduced by John Holland in the 1970s, it models candidate solutions to an optimization problem as individuals (chromosomes) inside an evolving population.

Key biological concepts mapped to computation:
- **Chromosome (Individual):** An encoded candidate solution (commonly a binary string, integer permutation, or real-valued vector).
- **Gene:** A single bit or variable position within a chromosome.
- **Population:** A collection of candidate solutions maintained simultaneously in each generation.
- **Fitness Function:** The objective function that measures how good a candidate solution is.
- **Selection:** The process of favoring fitter individuals to pass their genetic material to the next generation.
- **Crossover (Recombination):** Combining segments from two parent chromosomes to produce offspring.
- **Mutation:** Random, low-probability alteration of genes to maintain genetic diversity and prevent premature convergence.
- **Elitism:** Preserving the best individual(s) unchanged into the next generation so the best-found solution never degrades.

---

## What It Does

A Genetic Algorithm searches large, complex, multimodal, or non-differentiable solution spaces where traditional gradient-based methods fail or get trapped in local optima:

1. **Explores globally** by maintaining a diverse population of candidate solutions scattered across the search space.
2. **Exploits good regions** through selection and crossover, combining high-performing building blocks (schemas) from different parents.
3. **Maintains diversity** through mutation, allowing the search to jump out of local optima.
4. **Converges iteratively** over generations toward an optimal or near-optimal solution without requiring derivatives of the objective function.

In this implementation, the GA maximizes the multimodal function:

$$f(x) = x \sin(10 \pi x) + 2, \quad x \in [0, 1]$$

Each candidate $x$ is encoded as a **16-bit binary chromosome**, decoded linearly to $[0, 1]$, and evolved using **tournament selection**, **single-point crossover**, **bit-flip mutation**, and **elitism**.

---

## Algorithm

1. **Initialize Parameters:** Set population size $N$, chromosome length $L$, maximum generations $G$, crossover rate $p_c$, and mutation rate $p_m$.
2. **Generate Initial Population:** Create $N$ random binary chromosomes of length $L$.
3. **Decode and Evaluate Fitness:**
   - Convert each binary chromosome $b$ to an integer $v \in [0, 2^L - 1]$.
   - Map $v$ to $x = \frac{v}{2^L - 1} \in [0, 1]$.
   - Compute fitness $f(x) = x \sin(10\pi x) + 2$.
4. **Repeat for $g = 1$ to $G$:**
   - **Elitism:** Sort the population by descending fitness and copy the top 2 individuals directly into the next population.
   - **Selection:** Pick parents using tournament selection (select $k = 3$ random individuals and choose the fittest).
   - **Crossover:** With probability $p_c$, choose a random cut point $c \in [1, L - 1]$ and exchange suffixes between two parents to form two offspring; otherwise copy parents directly.
   - **Mutation:** For each bit in every offspring, flip the bit (`0` $\leftrightarrow$ `1`) with probability $p_m$.
   - **Evaluation:** Decode every new offspring and compute its fitness $f(x)$.
   - **Replacement & Tracking:** Replace the old population with the new population and update the global best individual.
5. **Output:** Return the chromosome, decoded $x$, and maximum $f(x)$ found across all generations.

---

## Pseudocode

```text
ALGORITHM GeneticAlgorithm(N, L, G, pc, pm)
    Initialize population P of N random binary strings of length L
    FOR each individual i in P DO
        i.x <- Decode(i.bits)
        i.fitness <- Objective(i.x)
    END FOR

    globalBest <- BestIndividual(P)

    FOR gen <- 1 TO G DO
        Sort P in descending order of fitness
        nextP <- empty list
        Append P[0], P[1] to nextP                  // Elitism

        WHILE Size(nextP) < N DO
            p1 <- TournamentSelect(P, k = 3)
            p2 <- TournamentSelect(P, k = 3)

            IF Random(0, 1) < pc THEN
                cut <- RandomInt(1, L - 1)
                c1 <- p1[0..cut-1] + p2[cut..L-1]
                c2 <- p2[0..cut-1] + p1[cut..L-1]
            ELSE
                c1 <- p1
                c2 <- p2
            END IF

            FOR each bit in c1 and c2 DO
                IF Random(0, 1) < pm THEN
                    Flip bit
                END IF
            END FOR

            Evaluate fitness of c1 and c2
            Add c1 (and c2 if Size(nextP) < N) to nextP
        END WHILE

        P <- nextP
        genBest <- BestIndividual(P)
        IF genBest.fitness > globalBest.fitness THEN
            globalBest <- genBest
        END IF
    END FOR

    RETURN globalBest
END ALGORITHM
```

---

## C++ Code (Without Comments)

Source file: [`01_Genetic_Algorithm.cpp`](01_Genetic_Algorithm.cpp)

```cpp
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct Individual {
    std::string bits;
    double x;
    double fitness;
};

double decode(const std::string& bits) {
    unsigned long val = 0;
    for (char b : bits) {
        val = (val << 1) | (b == '1' ? 1UL : 0UL);
    }
    double maxVal = static_cast<double>((1UL << bits.size()) - 1UL);
    return static_cast<double>(val) / maxVal;
}

double objective(double x) {
    const double pi = std::acos(-1.0);
    return x * std::sin(10.0 * pi * x) + 2.0;
}

int main() {
    const int popSize = 30;
    const int chromLen = 16;
    const int generations = 40;
    const double crossoverRate = 0.8;
    const double mutationRate = 0.02;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    std::uniform_int_distribution<int> bitDist(0, 1);
    std::uniform_int_distribution<int> popDist(0, popSize - 1);
    std::uniform_int_distribution<int> cutDist(1, chromLen - 1);

    std::vector<Individual> pop(popSize);
    for (int i = 0; i < popSize; ++i) {
        pop[i].bits.resize(chromLen);
        for (int j = 0; j < chromLen; ++j) {
            pop[i].bits[j] = bitDist(rng) ? '1' : '0';
        }
        pop[i].x = decode(pop[i].bits);
        pop[i].fitness = objective(pop[i].x);
    }

    auto selectParent = [&]() -> const Individual& {
        int a = popDist(rng);
        int b = popDist(rng);
        int c = popDist(rng);
        int best = a;
        if (pop[b].fitness > pop[best].fitness) best = b;
        if (pop[c].fitness > pop[best].fitness) best = c;
        return pop[best];
    };

    std::cout << "=== Genetic Algorithm: Maximize f(x) = x*sin(10*pi*x) + 2 on [0, 1] ===\n";
    std::cout << "Population: " << popSize << ", Chromosome Length: " << chromLen
              << ", Generations: " << generations << "\n\n";

    Individual globalBest = *std::max_element(pop.begin(), pop.end(),
        [](const Individual& a, const Individual& b) { return a.fitness < b.fitness; });

    for (int gen = 1; gen <= generations; ++gen) {
        std::sort(pop.begin(), pop.end(),
            [](const Individual& a, const Individual& b) { return a.fitness > b.fitness; });

        std::vector<Individual> nextPop;
        nextPop.reserve(popSize);
        nextPop.push_back(pop[0]);
        nextPop.push_back(pop[1]);

        while (static_cast<int>(nextPop.size()) < popSize) {
            std::string p1 = selectParent().bits;
            std::string p2 = selectParent().bits;
            std::string c1 = p1;
            std::string c2 = p2;

            if (prob(rng) < crossoverRate) {
                int cut = cutDist(rng);
                c1 = p1.substr(0, cut) + p2.substr(cut);
                c2 = p2.substr(0, cut) + p1.substr(cut);
            }

            for (char& bit : c1) {
                if (prob(rng) < mutationRate) bit = (bit == '1' ? '0' : '1');
            }
            for (char& bit : c2) {
                if (prob(rng) < mutationRate) bit = (bit == '1' ? '0' : '1');
            }

            Individual ind1{c1, decode(c1), 0.0};
            ind1.fitness = objective(ind1.x);
            nextPop.push_back(ind1);

            if (static_cast<int>(nextPop.size()) < popSize) {
                Individual ind2{c2, decode(c2), 0.0};
                ind2.fitness = objective(ind2.x);
                nextPop.push_back(ind2);
            }
        }

        pop = std::move(nextPop);
        auto genBest = *std::max_element(pop.begin(), pop.end(),
            [](const Individual& a, const Individual& b) { return a.fitness < b.fitness; });
        if (genBest.fitness > globalBest.fitness) {
            globalBest = genBest;
        }

        if (gen == 1 || gen % 5 == 0 || gen == generations) {
            std::cout << "Gen " << std::setw(2) << gen
                      << " | Best Bits: " << genBest.bits
                      << " | x = " << std::fixed << std::setprecision(6) << genBest.x
                      << " | f(x) = " << genBest.fitness << "\n";
        }
    }

    std::cout << "\n--- Final Optimal Solution ---\n";
    std::cout << "Chromosome : " << globalBest.bits << "\n";
    std::cout << "Best x     : " << std::fixed << std::setprecision(6) << globalBest.x << "\n";
    std::cout << "Max f(x)   : " << globalBest.fitness << "\n";
    return 0;
}
```

---

## Verified Output

```text
=== Genetic Algorithm: Maximize f(x) = x*sin(10*pi*x) + 2 on [0, 1] ===
Population: 30, Chromosome Length: 16, Generations: 40

Gen  1 | Best Bits: 1101110001011001 | x = 0.860746 | f(x) = 2.812159
Gen  5 | Best Bits: 1101110001010101 | x = 0.860685 | f(x) = 2.812646
Gen 10 | Best Bits: 1101100101010001 | x = 0.848905 | f(x) = 2.848403
Gen 15 | Best Bits: 1101100111110000 | x = 0.851331 | f(x) = 2.850587
Gen 20 | Best Bits: 1101100111011111 | x = 0.851072 | f(x) = 2.850589
Gen 25 | Best Bits: 1101100111011111 | x = 0.851072 | f(x) = 2.850589
Gen 30 | Best Bits: 1101100111011111 | x = 0.851072 | f(x) = 2.850589
Gen 35 | Best Bits: 1101100111011111 | x = 0.851072 | f(x) = 2.850589
Gen 40 | Best Bits: 1101100111011111 | x = 0.851072 | f(x) = 2.850589

--- Final Optimal Solution ---
Chromosome : 1101100111011111
Best x     : 0.851072
Max f(x)   : 2.850589
```
