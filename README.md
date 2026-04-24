# Safe_RL-CPO-and-PPO-Larg-Approach

MECHENG 599 Final Project

## Overview

This project studies Safe Reinforcement Learning using constrained optimization methods.  
We compare two representative algorithms:

- **CPO** (Constrained Policy Optimization)
- **PPO-Lagrangian** (PPO-Lag)

The objective is to evaluate how different constraint-handling strategies affect:

- Reward performance
- Safety cost satisfaction
- Training stability
- Sensitivity to hyperparameters

---

## Algorithms

### CPO

CPO solves a constrained trust-region optimization problem at each update step.  
It attempts to satisfy constraints more strictly during training.

### PPO-Lagrangian

PPO-Lag converts the constrained problem into a penalty-based objective.


## Experiment Setup

Benchmark framework:

- OmniSafe https://github.com/PKU-Alignment/omnisafe

Environments:

- SafetySwimmerVelocity-v1
- SafetyHopperVelocity-v1

Training settings:

- 3 random seeds
- 4M environment steps
- Cost limit = 25
- MLP policy network (256,256)

---

## Results Summary

Main observations:

- **PPO-Lag** usually achieves higher reward performance.
- **CPO** tends to control cost more conservatively.
- PPO-Lag may show oscillation in multiplier updates.
- CPO can become unstable in harder environments due to approximation errors.

---

## Repository Structure

```bash
runs/        # training logs
plots/       # result figures
scripts/     # experiment scripts
README.md


Author

Tianyou Xu
Weijia Zhao
Yipeng Liu
Yanran Xu
University of Michigan
MECHENG 599
