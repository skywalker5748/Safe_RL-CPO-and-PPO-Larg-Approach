# Safe Reinforcement Learning: CPO and PPO-Lagrangian-Q

University of Michigan MECHENG 599 final project exploring reward–safety tradeoffs in constrained reinforcement learning. The repository contains two custom experiment implementations built around the OmniSafe ecosystem:

- `ManualCPOV1.py` — a manual Constrained Policy Optimization experiment implementation
- `PPOLagQV2.py` — a PPO-Lagrangian variant that updates the Lagrange multiplier with a Q-table-based rule

## Research questions

- How do trust-region constraints and penalty-based updates differ in reward and cost behavior?
- How sensitive are the approaches to hyperparameters and environment dynamics?
- When does stricter cost control trade off against task reward?

## Experiment targets

The configuration files target Safety-Gymnasium velocity tasks, including SafetySwimmerVelocity and SafetyHopperVelocity variants. The YAML files are the source of truth for run parameters; inspect them before launching a long experiment.

## Repository structure

```text
ManualCPOV1.py   Custom CPO experiment implementation
ManualCPO.yaml   CPO configuration
PPOLagQV2.py     PPO-Lagrangian-Q experiment implementation
PPOLagQ.yaml     PPO-Lagrangian-Q configuration
```

## Setup

Create an isolated Python environment and install versions of OmniSafe, PyTorch, and Safety-Gymnasium that are mutually compatible. The code depends on internal OmniSafe interfaces, so pinning a known-good environment is recommended before reproducing results.

Example launch pattern:

```bash
python ManualCPOV1.py --config ManualCPO.yaml
python PPOLagQV2.py --config PPOLagQ.yaml
```

Review each script's argument handling before running; long training jobs should first be validated with a reduced step count and one seed.

## Portfolio notes

This repository highlights constrained policy optimization, Lagrangian safety control, experiment configuration, and analysis of reward–cost tradeoffs. It does not claim that the implementations are drop-in replacements for current OmniSafe baselines.

## Team

Tianyou Xu, Weijia Zhao, Yipeng Liu, and Yanran Xu — University of Michigan.
