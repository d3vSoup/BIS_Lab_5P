# 6. Parallel Cellular Algorithm

## Meaning

A **Parallel Cellular Algorithm** (also known as a **Cellular Evolutionary Algorithm** or **cEA**) is a decentralized, spatially structured optimization algorithm inspired by **Cellular Automata** and natural localized evolution. Unlike a standard panmictic Genetic Algorithm where any individual can mate with any other across the entire population, individuals in a cellular algorithm are arranged on a **2D toroidal grid** (cells wrap around top-to-bottom and left-to-right), and each cell interacts **only with its immediate local neighborhood**.

Key concepts:
- **Cell:** A single grid slot holding a candidate solution and its fitness value.
- **Toroidal Grid:** A $R \times C$ lattice with wrap-around boundaries so every cell has the exact same neighborhood structure without edge bias.
- **Neighborhood (Von Neumann):** The 4 orthogonal neighbors (North, South, East, West) around a cell $(r, c)$.
- **Synchronous Parallel Update:** Every cell computes its offspring independently from the current read-only `grid` and writes updates to a separate `nextGrid`, making the algorithm naturally race-free and ideal for multi-threaded parallel execution.

---

## What It Does

Because genetic information diffuses slowly across overlapping neighborhoods rather than jumping globally in one step:

1. **Preserves Genetic Diversity:** Distinct local sub-populations can explore multiple basins of attraction simultaneously without one lucky individual immediately taking over the whole population.
2. **Smooth Exploitation-to-Exploration Balance:** Overlapping neighborhoods propagate good traits gradually like waves across the grid.
3. **True Data-Parallel Execution:** Rows of the grid are partitioned across worker threads (`std::thread`) that execute local selection, recombination, mutation, and fitness evaluation concurrently in every generation.

In this implementation, a **$6 \times 6$ toroidal cellular grid** is evolved synchronously across **4 parallel worker threads** to minimize the **2D Rastrigin function** on $[-5.12, 5.12]^2$.

---

## Algorithm

1. **Initialize Grid:** Create an $R \times C$ grid of cells with random coordinates $(x, y) \in [x_{\min}, x_{\max}]^2$ and evaluate `rastrigin(x, y)` for each cell.
2. **Repeat for generation $g = 1$ to $G$:**
   - Copy `grid` into `nextGrid`.
   - **Parallel Row Partitioning:** Divide rows $[0, R)$ across $T_{\text{threads}}$ worker threads.
   - **In each thread, for every assigned cell $(r, c)$:**
     - Inspect the 4 Von Neumann neighbors $(r \pm 1 \bmod R,\, c)$ and $(r,\, c \pm 1 \bmod C)$ in `grid`, and select the fittest neighbor `bestNeighbor`.
     - Perform arithmetic crossover with random $\alpha \sim U(0, 1)$ plus Gaussian mutation $\mathcal{N}(0, \sigma^2)$:
       $$x_{\text{child}} = \text{clamp}\big(\alpha x_{r,c} + (1 - \alpha) x_{\text{neighbor}} + \mathcal{N}(0, \sigma^2)\big)$$
       $$y_{\text{child}} = \text{clamp}\big(\alpha y_{r,c} + (1 - \alpha) y_{\text{neighbor}} + \mathcal{N}(0, \sigma^2)\big)$$
     - Evaluate `childFit = rastrigin(childX, childY)`.
     - **Elitist Local Replacement:** If `childFit < grid[r][c].fitness`, store the child in `nextGrid[r][c]`.
   - **Synchronize:** Join all threads and replace `grid` with `nextGrid`.
   - Track the generation best fitness, average grid fitness, and overall global best cell.
3. **Output:** Return the best cell position and minimum function value found.

---

## Pseudocode

```text
ALGORITHM ParallelCellularAlgorithm(rows, cols, G, numThreads, minBound, maxBound, sigma)
    Initialize grid[rows][cols] with random (x, y) in [minBound, maxBound]^2
    Evaluate fitness of every cell in grid

    FOR gen <- 1 TO G DO
        nextGrid <- copy of grid

        PARALLEL FOR t <- 0 TO numThreads - 1 DO
            startRow <- (rows * t) / numThreads
            endRow   <- (rows * (t + 1)) / numThreads

            FOR r <- startRow TO endRow - 1 DO
                FOR c <- 0 TO cols - 1 DO
                    bestNeighbor <- Best of VonNeumannNeighbors(grid, r, c)
                    alpha <- Random(0, 1)
                    childX <- Clamp(alpha * grid[r][c].x + (1 - alpha) * bestNeighbor.x + Normal(0, sigma), minBound, maxBound)
                    childY <- Clamp(alpha * grid[r][c].y + (1 - alpha) * bestNeighbor.y + Normal(0, sigma), minBound, maxBound)
                    childFit <- Objective(childX, childY)

                    IF childFit < grid[r][c].fitness THEN
                        nextGrid[r][c] <- (childX, childY, childFit)
                    END IF
                END FOR
            END FOR
        END PARALLEL FOR

        grid <- nextGrid
        Update globalBest and compute average fitness across grid
    END FOR

    RETURN globalBest
END ALGORITHM
```

---

## C++ Code (Without Comments)

Source file: [`06_Parallel_Cellular_Algorithm.cpp`](06_Parallel_Cellular_Algorithm.cpp)

```cpp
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
```

---

## Verified Output

```text
=== Parallel Cellular Algorithm (6x6 Toroidal Grid, 4 Threads) ===
Objective: Minimize 2D Rastrigin Function on [-5.12, 5.12]^2

Gen  1 | Best Cell = ( 0.818502,  0.106404) | Best Fit =  8.661658 | Avg Fit = 28.820795
Gen  5 | Best Cell = ( 0.992180, -0.002688) | Best Fit =  0.997923 | Avg Fit = 14.059636
Gen 10 | Best Cell = ( 0.992180, -0.002688) | Best Fit =  0.997923 | Avg Fit = 9.072455
Gen 15 | Best Cell = ( 0.992180, -0.002688) | Best Fit =  0.997923 | Avg Fit = 6.611460
Gen 20 | Best Cell = ( 0.992180, -0.002688) | Best Fit =  0.997923 | Avg Fit = 4.545567
Gen 25 | Best Cell = ( 0.992180, -0.002688) | Best Fit =  0.997923 | Avg Fit = 3.550778
Gen 30 | Best Cell = ( 0.043304,  0.038806) | Best Fit =  0.667053 | Avg Fit = 2.681852
Gen 35 | Best Cell = ( 0.043304,  0.038806) | Best Fit =  0.667053 | Avg Fit = 2.526318
Gen 40 | Best Cell = ( 0.016157, -0.021037) | Best Fit =  0.139421 | Avg Fit = 2.328842

--- Final Optimal Cell ---
Best Position (x, y) : (0.016157, -0.021037)
Minimum Value f(x,y) : 0.139421
```
