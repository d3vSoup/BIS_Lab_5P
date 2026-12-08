#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

double clampVal(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

struct Cell {
    double x;
    double y;
    double fitness;
};

double rastrigin(double x, double y) {
    const double pi = std::acos(-1.0);
    return 20.0 + (x * x - 10.0 * std::cos(2.0 * pi * x))
                + (y * y - 10.0 * std::cos(2.0 * pi * y));
}

int main() {
    const int rows = 6;
    const int cols = 6;
    const int generations = 40;
    const double minBound = -5.12;
    const double maxBound = 5.12;
    const double mutationSigma = 0.25;
    const int numThreads = 4;

    std::mt19937 initRng(42);
    std::uniform_real_distribution<double> initDist(minBound, maxBound);

    std::vector<std::vector<Cell>> grid(rows, std::vector<Cell>(cols));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            grid[r][c].x = initDist(initRng);
            grid[r][c].y = initDist(initRng);
            grid[r][c].fitness = rastrigin(grid[r][c].x, grid[r][c].y);
        }
    }

    std::cout << "=== Parallel Cellular Algorithm (" << rows << "x" << cols
              << " Toroidal Grid, " << numThreads << " Threads) ===\n";
    std::cout << "Objective: Minimize 2D Rastrigin Function on [-5.12, 5.12]^2\n\n";

    Cell globalBest = grid[0][0];

    for (int gen = 1; gen <= generations; ++gen) {
        std::vector<std::vector<Cell>> nextGrid = grid;
        std::vector<std::thread> workers;

        for (int t = 0; t < numThreads; ++t) {
            int startRow = (rows * t) / numThreads;
            int endRow = (rows * (t + 1)) / numThreads;

            workers.emplace_back([&, startRow, endRow, gen, t]() {
                std::mt19937 rng(1000 + gen * 31 + t * 97);
                std::uniform_real_distribution<double> rand01(0.0, 1.0);
                std::normal_distribution<double> mutDist(0.0, mutationSigma);

                const int dr[4] = {-1, 1, 0, 0};
                const int dc[4] = {0, 0, -1, 1};

                for (int r = startRow; r < endRow; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        Cell bestNeighbor = grid[(r + dr[0] + rows) % rows][(c + dc[0] + cols) % cols];
                        for (int k = 1; k < 4; ++k) {
                            int nr = (r + dr[k] + rows) % rows;
                            int nc = (c + dc[k] + cols) % cols;
                            if (grid[nr][nc].fitness < bestNeighbor.fitness) {
                                bestNeighbor = grid[nr][nc];
                            }
                        }

                        double alpha = rand01(rng);
                        double childX = alpha * grid[r][c].x + (1.0 - alpha) * bestNeighbor.x + mutDist(rng);
                        double childY = alpha * grid[r][c].y + (1.0 - alpha) * bestNeighbor.y + mutDist(rng);
                        childX = clampVal(childX, minBound, maxBound);
                        childY = clampVal(childY, minBound, maxBound);
                        double childFit = rastrigin(childX, childY);

                        if (childFit < grid[r][c].fitness) {
                            nextGrid[r][c] = {childX, childY, childFit};
                        }
                    }
                }
            });
        }

        for (auto& w : workers) w.join();
        grid = std::move(nextGrid);

        Cell genBest = grid[0][0];
        double avgFit = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                avgFit += grid[r][c].fitness;
                if (grid[r][c].fitness < genBest.fitness) {
                    genBest = grid[r][c];
                }
            }
        }
        avgFit /= (rows * cols);
        if (genBest.fitness < globalBest.fitness) {
            globalBest = genBest;
        }

        if (gen == 1 || gen % 5 == 0 || gen == generations) {
            std::cout << "Gen " << std::setw(2) << gen
                      << " | Best Cell = (" << std::fixed << std::setprecision(6)
                      << std::setw(9) << genBest.x << ", " << std::setw(9) << genBest.y << ")"
                      << " | Best Fit = " << std::setw(9) << genBest.fitness
                      << " | Avg Fit = " << avgFit << "\n";
        }
    }

    std::cout << "\n--- Final Optimal Cell ---\n";
    std::cout << "Best Position (x, y) : (" << std::fixed << std::setprecision(6)
              << globalBest.x << ", " << globalBest.y << ")\n";
    std::cout << "Minimum Value f(x,y) : " << globalBest.fitness << "\n";
    return 0;
}
