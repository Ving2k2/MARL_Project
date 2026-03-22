# Multi-Agent Reinforcement Learning: CTF Environment (Ablation Study)

This project investigates and compares the performance of Multi-Agent Reinforcement Learning (MARL) architectures on a custom Capture The Flag (CTF) environment using [PufferLib](https://puffer.ai/). We systematically explored the individual and aggregated impacts of Dense Rewards, Centralized Critics (MAPPO), and Role-Based Policy Architectures (RoleObs, RolePolicy).

## 🚀 Overview of Our Work
During this project, we designed **8 distinct experiment branches** to evaluate the efficiency of reinforcement learning models navigating a sparse-reward, high-complexity multi-agent map. The primary objective is maximizing successful flag captures (Blue Team). 

By conducting a structured ablation study, we addressed:
1. **Reward Shaping:** How shifting from Sparse to Dense rewards affects the training speed, entropy decay, and ultimate convergence.
2. **Algorithm Architecture:** IPPO (Independent PPO) vs MAPPO (Multi-Agent PPO) and how effectively a centralized critic leverages sparse vs. dense signals.
3. **Role Segregation:** By implementing a `RolePolicy` alongside `RoleObs`, we investigated if segregating policy logic based on attacker/defender roles achieves better performance than a shared representation.

## 📊 Experiments Conducted

| # | Configuration | Reward | Alg | Policy Mode | `use_dense` | `use_role` | `use_mappo` |
|---|---|---|---|---|---|---|---|
| **1** | Baseline | Sparse | IPPO | Shared Policy | 0 | 0 | `false` |
| **2** | MAPPO only | Sparse | MAPPO | Shared Policy | 0 | 0 | `true` |
| **3** | Dense only | Dense | IPPO | Shared Policy | 1 | 0 | `false` |
| **4** | Dense+MAPPO | Dense | MAPPO | Shared Policy | 1 | 0 | `true` |
| **5** | Dense+RoleObs | Dense | IPPO | Shared Policy | 1 | 1 | `false` |
| **6** | **Dense+RolePolicy** | Dense | IPPO | RolePolicy | 1 | 1 | `false` |
| **7** | Dense+MAPPO+RoleObs| Dense | MAPPO | Shared Policy | 1 | 1 | `true` |
| **8** | **Full Model** | Dense | MAPPO | RolePolicy | 1 | 1 | `true` |

## 🏆 Key Findings
*All charts, code logs, and pairwise evaluations are extensively documented inside our structured observation notebook: [👉 **compare_experiments_v2.ipynb**](./apm_5da01_tp/compare_experiments_v2.ipynb).*

1. **Dense Reward Supremacy:** Injecting dense rewards produced the most explosive performance boost (+66% score), transforming the policy from struggling in sparse-exploration to efficiently capturing flags.
2. **RolePolicy Impact:** Providing explicit network segregation and contextual environmental role-observations (`RolePolicy` + `RoleObs`) became the most impactful architectural enhancement, producing visually higher asymptotic returns.
3. **MAPPO Nuances:** When utilized isolated under sparse constraints, MAPPO wildly improved score (+64%). However, its utility diminished when high-quality continuous Dense Rewards were already available.
4. **Inherent Asymmetry:** The environment currently harbors a profound Red vs Blue imbalance stemming from inherent starting positional advantages. Fixing this map structure constitutes the next analytical step.

## 📁 Repository Structure
* `/apm_5da01_tp/`: Main executable workspace
    * `/apm_5da01_tp/compare_experiments_v2.ipynb`: Comprehensive notebook compiling WandB logs, reward traces, losses, and deeply annotated conclusions.
    * `/apm_5da01_tp/pufferlib/`, `/apm_5da01_tp/tests/`: Internal logic for the CTF simulator and test fixtures.
