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
