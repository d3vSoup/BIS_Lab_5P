# 7. Gene Expression Algorithm (Gene Expression Programming — GEP)

## Meaning

The **Gene Expression Algorithm**, formally known as **Gene Expression Programming (GEP)** and introduced by Cândida Ferreira in 2001, is an evolutionary genotype/phenotype algorithm that evolves **computer programs and mathematical expressions**. Unlike standard Genetic Programming (which operates directly on variable-sized parse trees), GEP separates the **genotype** (fixed-length linear strings called **Karva expressions**) from the **phenotype** (variable-sized **Expression Trees**).

Key concepts:
- **Karva Notation (K-expression):** A breadth-first (level-order) string representation of an expression tree.
- **Head:** The first $h$ positions of a gene, which may contain both **functions/operators** (e.g., `+`, `-`, `*`) and **terminals** (e.g., `x`, `1`).
- **Tail:** The remaining $t$ positions of a gene, which may contain **only terminals**, with length:
  $$t = h \cdot (n_{\max} - 1) + 1$$
  where $n_{\max}$ is the maximum arity of any operator. This structural rule guarantees that **every linear chromosome always decodes into a syntactically valid Expression Tree**, even after arbitrary crossover or mutation!
- **Expression Tree (ET):** The decoded tree phenotype evaluated on inputs to measure fitness (often terminating before the end of the gene once all open branches are filled with terminals).

---

## What It Does

GEP performs **symbolic regression** — automatically discovering an algebraic formula that fits observed $(x, y)$ data points without assuming a fixed model structure beforehand:

1. **Safe Linear Evolution:** Genetic operators (one-point crossover and point mutation) act on simple fixed-length strings while preserving head/tail constraints, so invalid trees are never created.
2. **Level-Order Expression Decoding:** A queue decodes the Karva string from left to right into a binary Expression Tree.
3. **Fitness Evaluation:** Each tree is evaluated over all dataset points $(x_i, y_i)$, computing fitness via inverse sum of squared errors:
   $$\text{Fitness} = \frac{1000}{1 + \sum_i (\hat{y}_i - y_i)^2}$$
   where a perfect match scores $1000.0$.

In this implementation, GEP evolves a Karva gene of head length $h = 5$ and tail length $t = 6$ (total length $11$) over operators `{+, -, *}` and terminals `{'x', '1'}` to rediscover the exact polynomial $y = x^2 + x + 1$ from sample points $x \in \{-3, \dots, 3\}$.

---

## Algorithm

1. **Initialize Parameters:** Set head length $h = 5$, $n_{\max} = 2 \implies t = 5(2 - 1) + 1 = 6$, gene length $L = 11$, population size $N$, generations $G$, crossover rate $p_c$, mutation rate $p_m$.
2. **Generate Dataset:** Create target $(x, y)$ pairs for $y = x^2 + x + 1$, $x \in [-3, 3]$.
3. **Initialize Population:** Generate $N$ valid Karva genes:
   - Positions $[0, h - 1]$ drawn from `{+, -, *, x, 1}`.
   - Positions $[h, L - 1]$ drawn strictly from `{x, 1}`.
4. **Decode & Evaluate:** For each gene, construct its Expression Tree using a BFS queue, evaluate predictions $\hat{y}$ across all dataset points, and compute $\text{Fitness} = \frac{1000}{1 + \text{SSE}}$.
5. **Evolve for $g = 1$ to $G$ (or until $\text{Fitness} > 999.999$):**
   - Preserve the best gene (elitism).
   - Select parents via 3-way tournament selection.
   - Apply one-point crossover with probability $p_c$.
   - Mutate each position with probability $p_m$, respecting head vs. tail symbol alphabets.
   - Decode and evaluate the new population.
6. **Output:** Display the winning Karva gene, its infix algebraic expression, fitness score, and target vs. predicted verification table.

---

## Pseudocode

```text
ALGORITHM GeneExpressionAlgorithm(headLen, popSize, G, mutRate, crossRate, dataset)
    tailLen <- headLen * (maxArity - 1) + 1
    geneLen <- headLen + tailLen

    FOR i <- 0 TO popSize - 1 DO
        FOR j <- 0 TO geneLen - 1 DO
            IF j < headLen THEN
                pop[i][j] <- RandomSymbol(headSymbols)
            ELSE
                pop[i][j] <- RandomSymbol(tailSymbols)
            END IF
        END FOR
        fitness[i] <- EvaluateFitness(pop[i], dataset)
    END FOR

    bestGene <- Gene with highest fitness

    FOR gen <- 1 TO G DO
        Update bestGene, bestFit
        IF bestFit > 999.999 THEN BREAK

        nextPop <- [bestGene]
        WHILE Size(nextPop) < popSize DO
            p1 <- TournamentSelect(pop, fitness)
            p2 <- TournamentSelect(pop, fitness)
            child <- p1

            IF Random(0, 1) < crossRate THEN
                cut <- RandomInt(1, geneLen - 1)
                child <- p1[0..cut-1] + p2[cut..geneLen-1]
            END IF

            FOR j <- 0 TO geneLen - 1 DO
                IF Random(0, 1) < mutRate THEN
                    child[j] <- (j < headLen) ? RandomSymbol(headSymbols) : RandomSymbol(tailSymbols)
                END IF
            END FOR
            Append child to nextPop
        END WHILE

        pop <- nextPop
        Recompute fitness for all individuals in pop
    END FOR

    tree <- BuildExpressionTree(bestGene)
    RETURN bestGene, ToInfix(tree), bestFit
END ALGORITHM
```

---

## C++ Code (Without Comments)

Source file: [`07_Gene_Expression_Algorithm.cpp`](07_Gene_Expression_Algorithm.cpp)

```cpp
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct Node {
    char sym;
    int left;
    int right;
};

bool isOperator(char c) {
    return c == '+' || c == '-' || c == '*';
}

std::vector<Node> buildET(const std::string& gene) {
    std::vector<Node> tree;
    tree.push_back({gene[0], -1, -1});
    std::queue<int> q;
    if (isOperator(gene[0])) q.push(0);

    size_t idx = 1;
    while (!q.empty() && idx < gene.size()) {
        int parent = q.front();
        q.pop();

        int leftIdx = static_cast<int>(tree.size());
        tree.push_back({gene[idx++], -1, -1});
        tree[parent].left = leftIdx;
        if (isOperator(tree[leftIdx].sym)) q.push(leftIdx);

        if (idx < gene.size()) {
            int rightIdx = static_cast<int>(tree.size());
            tree.push_back({gene[idx++], -1, -1});
            tree[parent].right = rightIdx;
            if (isOperator(tree[rightIdx].sym)) q.push(rightIdx);
        }
    }
    return tree;
}

double evalET(const std::vector<Node>& tree, int nodeIdx, double x) {
    char s = tree[nodeIdx].sym;
    if (s == 'x') return x;
    if (s == '1') return 1.0;
    double l = evalET(tree, tree[nodeIdx].left, x);
    double r = evalET(tree, tree[nodeIdx].right, x);
    if (s == '+') return l + r;
    if (s == '-') return l - r;
    return l * r;
}

std::string toInfix(const std::vector<Node>& tree, int nodeIdx) {
    char s = tree[nodeIdx].sym;
    if (!isOperator(s)) return std::string(1, s);
    return "(" + toInfix(tree, tree[nodeIdx].left) + " " + s + " " + toInfix(tree, tree[nodeIdx].right) + ")";
}

double evaluateFitness(const std::string& gene, const std::vector<std::pair<double, double>>& data) {
    auto tree = buildET(gene);
    double sse = 0.0;
    for (const auto& pt : data) {
        double pred = evalET(tree, 0, pt.first);
        double err = pred - pt.second;
        sse += err * err;
    }
    return 1000.0 / (1.0 + sse);
}

int main() {
    const int headLen = 5;
    const int tailLen = headLen * (2 - 1) + 1;
    const int geneLen = headLen + tailLen;
    const int popSize = 50;
    const int generations = 80;
    const double mutRate = 0.12;
    const double crossRate = 0.75;

    const std::string headSymbols = "+-*x1";
    const std::string tailSymbols = "x1";

    std::vector<std::pair<double, double>> dataset;
    for (int x = -3; x <= 3; ++x) {
        dataset.push_back({static_cast<double>(x), static_cast<double>(x * x + x + 1)});
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    std::uniform_int_distribution<int> headDist(0, static_cast<int>(headSymbols.size()) - 1);
    std::uniform_int_distribution<int> tailDist(0, static_cast<int>(tailSymbols.size()) - 1);
    std::uniform_int_distribution<int> popDist(0, popSize - 1);
    std::uniform_int_distribution<int> cutDist(1, geneLen - 1);

    std::vector<std::string> pop(popSize, std::string(geneLen, 'x'));
    std::vector<double> fitness(popSize);

    for (int i = 0; i < popSize; ++i) {
        for (int j = 0; j < geneLen; ++j) {
            pop[i][j] = (j < headLen) ? headSymbols[headDist(rng)] : tailSymbols[tailDist(rng)];
        }
        fitness[i] = evaluateFitness(pop[i], dataset);
    }

    std::cout << "=== Gene Expression Algorithm (GEP): Symbolic Regression for y = x^2 + x + 1 ===\n";
    std::cout << "Head Length: " << headLen << ", Tail Length: " << tailLen
              << ", Gene Length: " << geneLen << ", Population: " << popSize << "\n\n";

    std::string bestGene = pop[0];
    double bestFit = fitness[0];

    for (int gen = 1; gen <= generations; ++gen) {
        for (int i = 0; i < popSize; ++i) {
            if (fitness[i] > bestFit) {
                bestFit = fitness[i];
                bestGene = pop[i];
            }
        }

        if (gen == 1 || gen % 10 == 0 || bestFit > 999.999 || gen == generations) {
            auto tree = buildET(bestGene);
            std::cout << "Gen " << std::setw(2) << gen
                      << " | Best Karva: " << bestGene
                      << " | Fit = " << std::fixed << std::setprecision(2) << std::setw(7) << bestFit
                      << " | Expr: " << toInfix(tree, 0) << "\n";
        }

        if (bestFit > 999.999) break;

        std::vector<std::string> nextPop;
        nextPop.reserve(popSize);
        nextPop.push_back(bestGene);

        auto selectParent = [&]() -> const std::string& {
            int a = popDist(rng);
            int b = popDist(rng);
            int c = popDist(rng);
            int best = a;
            if (fitness[b] > fitness[best]) best = b;
            if (fitness[c] > fitness[best]) best = c;
            return pop[best];
        };

        while (static_cast<int>(nextPop.size()) < popSize) {
            std::string p1 = selectParent();
            std::string p2 = selectParent();
            std::string c1 = p1;

            if (prob(rng) < crossRate) {
                int cut = cutDist(rng);
                c1 = p1.substr(0, cut) + p2.substr(cut);
            }

            for (int j = 0; j < geneLen; ++j) {
                if (prob(rng) < mutRate) {
                    c1[j] = (j < headLen) ? headSymbols[headDist(rng)] : tailSymbols[tailDist(rng)];
                }
            }
            nextPop.push_back(c1);
        }

        pop = std::move(nextPop);
        for (int i = 0; i < popSize; ++i) {
            fitness[i] = evaluateFitness(pop[i], dataset);
        }
    }

    auto bestTree = buildET(bestGene);
    std::cout << "\n--- Final Discovered Expression ---\n";
    std::cout << "Karva Gene   : " << bestGene << "\n";
    std::cout << "Expression   : " << toInfix(bestTree, 0) << "\n";
    std::cout << "Fitness      : " << std::fixed << std::setprecision(4) << bestFit << " / 1000.0000\n\n";
    std::cout << "Verification on Dataset:\n";
    for (const auto& pt : dataset) {
        double pred = evalET(bestTree, 0, pt.first);
        std::cout << "  x = " << std::setw(2) << static_cast<int>(pt.first)
                  << " | Target y = " << std::setw(2) << static_cast<int>(pt.second)
                  << " | Predicted = " << std::setw(2) << static_cast<int>(pred) << "\n";
    }
    return 0;
}
```

---

## Verified Output

```text
=== Gene Expression Algorithm (GEP): Symbolic Regression for y = x^2 + x + 1 ===
Head Length: 5, Tail Length: 6, Gene Length: 11, Population: 50

Gen  1 | Best Karva: *+x1x1xxxxx | Fit =  125.00 | Expr: ((1 + x) * x)
Gen  2 | Best Karva: +***+xx111x | Fit = 1000.00 | Expr: (((1 * 1) * (1 + x)) + (x * x))

--- Final Discovered Expression ---
Karva Gene   : +***+xx111x
Expression   : (((1 * 1) * (1 + x)) + (x * x))
Fitness      : 1000.0000 / 1000.0000

Verification on Dataset:
  x = -3 | Target y =  7 | Predicted =  7
  x = -2 | Target y =  3 | Predicted =  3
  x = -1 | Target y =  1 | Predicted =  1
  x =  0 | Target y =  1 | Predicted =  1
  x =  1 | Target y =  3 | Predicted =  3
  x =  2 | Target y =  7 | Predicted =  7
  x =  3 | Target y = 13 | Predicted = 13
```
