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
