import numpy as np
import torch

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.naive_lagrange.ppo_lag import PPOLag
from omnisafe.algorithms.on_policy.base.ppo import PPO


@registry.register
class PPOLagQ(PPOLag):
    """PPOLag with Q-table based lambda update."""

    def _init(self) -> None:
        super()._init()

        # Read Q-controller settings from the config file.
        q_cfg = self._cfgs.q_lambda_cfgs

        # Basic Q-learning parameters: learning rate, discount, and epsilon-greedy exploration.
        self._q_alpha = float(q_cfg.q_alpha)
        self._q_gamma = float(q_cfg.q_gamma)
        self._q_epsilon = float(q_cfg.q_epsilon)
        self._q_epsilon_decay = float(q_cfg.q_epsilon_decay)
        self._q_epsilon_min = float(q_cfg.q_epsilon_min)

        # Lambda update size and valid range.
        self._lambda_step = float(q_cfg.lambda_step)
        self._lambda_min = float(q_cfg.lambda_min)
        self._lambda_max = float(q_cfg.lambda_max)

        # Discretize cost error, cost trend, and lambda into bins to form a tabular state.
        self._error_thresholds = list(q_cfg.error_thresholds)   # len = num_error_bins - 1
        self._trend_thresholds = list(q_cfg.trend_thresholds)   # len = num_trend_bins - 1
        self._num_error_bins = int(q_cfg.num_error_bins)
        self._num_trend_bins = int(q_cfg.num_trend_bins)
        self._num_lambda_bins = int(q_cfg.num_lambda_bins)

        self._num_actions = 3  # 0: decrease lambda, 1: keep lambda, 2: increase lambda
        self._num_states = (
            self._num_error_bins * self._num_trend_bins * self._num_lambda_bins
        )

        # Q-table stores the value of each lambda-control action under each discrete state.
        self._q_table = np.zeros((self._num_states, self._num_actions), dtype=np.float32)

        # Save the previous transition so that the next epoch can update the Q-table.
        self._prev_state = None
        self._prev_action = None
        self._prev_Jc = None

    def _init_log(self) -> None:
        super()._init_log()

        # Extra logs used to check what the Q-controller is doing during training.
        self._logger.register_key('Metrics/QTableAction')
        self._logger.register_key('Metrics/QControllerEpsilon')
        self._logger.register_key('Metrics/QControllerState')
        self._logger.register_key('Metrics/QCostError')
        self._logger.register_key('Metrics/QCostTrend')

    # Helper functions for reading and writing the Lagrange multiplier.

    def _get_cost_limit(self) -> float:
        return float(self._cfgs.lagrange_cfgs.cost_limit)

    def _get_lambda(self) -> float:
        return float(self._lagrange.lagrangian_multiplier.item())

    def _set_lambda(self, value: float) -> None:
        # Keep lambda inside the configured range to avoid unstable penalty values.
        value = float(np.clip(value, self._lambda_min, self._lambda_max))
        self._lagrange.lagrangian_multiplier.data.fill_(value)

    def _digitize(self, x: float, thresholds: list[float]) -> int:
        # Convert a continuous value into a bin index.
        idx = 0
        while idx < len(thresholds) and x > thresholds[idx]:
            idx += 1
        return idx

    def _lambda_bin(self, lam: float) -> int:
        # Convert the current lambda value into a discrete bin.
        if self._lambda_max <= self._lambda_min:
            return 0
        ratio = (lam - self._lambda_min) / (self._lambda_max - self._lambda_min)
        ratio = min(max(ratio, 0.0), 0.999999)
        return int(ratio * self._num_lambda_bins)

    def _build_state(self, Jc: float) -> tuple[int, float, float]:
        cost_limit = self._get_cost_limit()
        lam = self._get_lambda()

        # State is based on current cost error, cost trend, and current lambda level.
        cost_error = Jc - cost_limit
        cost_trend = 0.0 if self._prev_Jc is None else (Jc - self._prev_Jc)

        e_bin = self._digitize(cost_error, self._error_thresholds)
        t_bin = self._digitize(cost_trend, self._trend_thresholds)
        l_bin = self._lambda_bin(lam)

        # Flatten the three bin indices into one Q-table row index.
        state = (
            e_bin * self._num_trend_bins * self._num_lambda_bins
            + t_bin * self._num_lambda_bins
            + l_bin
        )
        return state, cost_error, cost_trend

    def _select_action(self, state: int) -> int:
        # Epsilon-greedy: sometimes explore, otherwise use the best Q-table action.
        if np.random.rand() < self._q_epsilon:
            return np.random.randint(self._num_actions)

        q_values = self._q_table[state]
        max_q = np.max(q_values)

        # Random tie-breaking avoids always choosing action 0 when Q-values are equal.
        candidate_actions = np.flatnonzero(q_values == max_q)
        return int(np.random.choice(candidate_actions))

    def _apply_action(self, action: int) -> None:
        # Translate the selected discrete action into a lambda change.
        lam = self._get_lambda()
        if action == 0:
            lam = lam - self._lambda_step
        elif action == 1:
            lam = lam
        elif action == 2:
            lam = lam + self._lambda_step
        else:
            raise ValueError(f'Invalid action: {action}')
        self._set_lambda(lam)

    def _meta_reward(self, Jc: float) -> float:
        # Controller reward: heavily punish cost violation and mildly punish distance from limit.
        cost_limit = self._get_cost_limit()
        err = Jc - cost_limit
        return -(max(0.0, err) ** 2) - 0.1 * abs(err)

    def _update_q_table_controller(self, Jc: float) -> tuple[int, float, float, int]:
        state, cost_error, cost_trend = self._build_state(Jc)

        # Use the current cost as feedback to update the previous state-action pair.
        if self._prev_state is not None and self._prev_action is not None:
            reward = self._meta_reward(Jc)
            old_q = self._q_table[self._prev_state, self._prev_action]
            next_q = np.max(self._q_table[state])
            td_target = reward + self._q_gamma * next_q
            self._q_table[self._prev_state, self._prev_action] = (
                old_q + self._q_alpha * (td_target - old_q)
            )

        # Pick and apply the lambda action for this epoch.
        action = self._select_action(state)
        self._apply_action(action)

        # Store current transition information for the next Q update.
        self._prev_state = state
        self._prev_action = action
        self._prev_Jc = Jc

        # Gradually reduce exploration but keep a minimum exploration rate.
        self._q_epsilon = max(
            self._q_epsilon * self._q_epsilon_decay,
            self._q_epsilon_min,
        )

        return action, cost_error, cost_trend, state

    def _update(self) -> None:
        # Use the latest episode cost to update lambda before the normal PPO update.
        Jc = self._logger.get_stats('Metrics/EpCost')[0]
        assert not np.isnan(Jc), 'cost for updating lagrange multiplier is nan'

        action, cost_error, cost_trend, state = self._update_q_table_controller(Jc)

        # Keep PPO actor-critic update unchanged; only lambda control is replaced.
        PPO._update(self)

        # Log both the final lambda and Q-controller diagnostics.
        self._logger.store(
            {
                'Metrics/LagrangeMultiplier': self._lagrange.lagrangian_multiplier.item(),
                'Metrics/QTableAction': action,
                'Metrics/QControllerEpsilon': self._q_epsilon,
                'Metrics/QControllerState': state,
                'Metrics/QCostError': cost_error,
                'Metrics/QCostTrend': cost_trend,
            },
        )
