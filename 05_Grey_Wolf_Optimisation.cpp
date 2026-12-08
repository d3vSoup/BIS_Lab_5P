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
