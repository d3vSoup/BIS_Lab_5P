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
