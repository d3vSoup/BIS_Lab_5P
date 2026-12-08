# Bio-Inspired Systems (BIS) Lab — C++ Implementations

This repository contains clean, comment-free C++17 implementations along with detailed documentation (meaning, purpose, step-by-step algorithm, pseudocode, and verified output) for 7 bio-inspired optimization algorithms.

## Contents

| # | Algorithm | Documentation (Meaning, Algo, Pseudocode & Code) | C++ Source |
|---|-----------|--------------------------------------------------|------------|
| 1 | **Genetic Algorithm** | [01_Genetic_Algorithm.md](01_Genetic_Algorithm.md) | [01_Genetic_Algorithm.cpp](01_Genetic_Algorithm.cpp) |
| 2 | **Particle Swarm Optimisation** | [02_Particle_Swarm_Optimisation.md](02_Particle_Swarm_Optimisation.md) | [02_Particle_Swarm_Optimisation.cpp](02_Particle_Swarm_Optimisation.cpp) |
| 3 | **Ant Colony Optimisation (TSP)** | [03_Ant_Colony_Optimisation_TSP.md](03_Ant_Colony_Optimisation_TSP.md) | [03_Ant_Colony_Optimisation_TSP.cpp](03_Ant_Colony_Optimisation_TSP.cpp) |
| 4 | **Cuckoo Search** | [04_Cuckoo_Search.md](04_Cuckoo_Search.md) | [04_Cuckoo_Search.cpp](04_Cuckoo_Search.cpp) |
| 5 | **Grey Wolf Optimisation** | [05_Grey_Wolf_Optimisation.md](05_Grey_Wolf_Optimisation.md) | [05_Grey_Wolf_Optimisation.cpp](05_Grey_Wolf_Optimisation.cpp) |
| 6 | **Parallel Cellular Algorithm** | [06_Parallel_Cellular_Algorithm.md](06_Parallel_Cellular_Algorithm.md) | [06_Parallel_Cellular_Algorithm.cpp](06_Parallel_Cellular_Algorithm.cpp) |
| 7 | **Gene Expression Algorithm** | [07_Gene_Expression_Algorithm.md](07_Gene_Expression_Algorithm.md) | [07_Gene_Expression_Algorithm.cpp](07_Gene_Expression_Algorithm.cpp) |

## Compile & Run

```bash
g++ -std=c++17 -O2 01_Genetic_Algorithm.cpp -o ga && ./ga
g++ -std=c++17 -O2 02_Particle_Swarm_Optimisation.cpp -o pso && ./pso
g++ -std=c++17 -O2 03_Ant_Colony_Optimisation_TSP.cpp -o aco && ./aco
g++ -std=c++17 -O2 04_Cuckoo_Search.cpp -o cs && ./cs
g++ -std=c++17 -O2 05_Grey_Wolf_Optimisation.cpp -o gwo && ./gwo
g++ -std=c++17 -O2 -pthread 06_Parallel_Cellular_Algorithm.cpp -o pca && ./pca
g++ -std=c++17 -O2 07_Gene_Expression_Algorithm.cpp -o gea && ./gea
```
