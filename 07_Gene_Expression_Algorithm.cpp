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
