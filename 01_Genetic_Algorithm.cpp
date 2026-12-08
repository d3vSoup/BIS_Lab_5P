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
