from __future__ import annotations

import math

import torch
from torch import Tensor

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.base.trpo import TRPO
from omnisafe.utils import distributed
from omnisafe.utils.math import conjugate_gradients
from omnisafe.utils.tools import (
    get_flat_gradients_from,
    get_flat_params_from,
    set_param_values_to_model,
)

EPS = 1e-8  # small number to avoid divide-by-zero


@registry.register
class ManualCPO(TRPO):
    """The single-constraint CPO from paper."""

    def _init_log(self) -> None:
        super()._init_log()
        # Extra values are logged so we can debug the CPO update step later.
        self._logger.register_key('Misc/cost_gradient_norm')
        self._logger.register_key('Misc/A')
        self._logger.register_key('Misc/B')
        self._logger.register_key('Misc/q')
        self._logger.register_key('Misc/r')
        self._logger.register_key('Misc/s')
        self._logger.register_key('Misc/Lambda_star')
        self._logger.register_key('Misc/Nu_star')
        self._logger.register_key('Misc/OptimCase')
        self._logger.register_key('Misc/LineSearchFrac')
        self._logger.register_key('Misc/LastSearchKL')
        self._logger.register_key('Misc/LastSearchSurrogateReward')
        self._logger.register_key('Misc/LastSearchSurrogateCost')

    def _loss_pi_cost(
        self,
        obs: Tensor,
        act: Tensor,
        logp: Tensor,
        adv_c: Tensor,
    ) -> Tensor:
        r"""Single-constraint surrogate cost term.

        Returns only:
            (1 / (1 - gamma_c)) E[ ratio * A_C ]
        The violation term c = J_C(pi_k) - d is added outside.
        """
        # Recompute current log probability and compare it with the old policy.
        self._actor_critic.actor(obs)
        logp_ = self._actor_critic.actor.log_prob(act)
        ratio = torch.exp(logp_ - logp)
        gamma_c = getattr(self._cfgs.algo_cfgs, 'cost_gamma', self._cfgs.algo_cfgs.gamma)
        # This is the surrogate cost part; the actual cost violation is added outside.
        return (ratio * adv_c).mean()

    def _determine_case(
        self,
        b_grads: Tensor,
        ep_costs: Tensor,
        q: Tensor,
        r: Tensor,
        s: Tensor,
    ) -> tuple[int, Tensor, Tensor]:
        """Determine the optimization case.

        Cases follow OmniSafe:
            4: feasible and cost gradient is near zero
            3: whole trust region is feasible -> pure TRPO step
            2: feasible CPO
            1: feasible recovery region
            0: infeasible trust region -> recovery step
        """
        # If the cost gradient is almost zero and we are already safe, use the easy case.
        if b_grads.dot(b_grads) <= 1e-6 and ep_costs < 0:
            A = torch.zeros(1, device=q.device)
            B = torch.zeros(1, device=q.device)
            optim_case = 4
        else:
            # A and B decide whether the reward and cost constraints can both be satisfied.
            A = q - r**2 / (s + EPS)
            B = 2 * self._cfgs.algo_cfgs.target_kl - ep_costs**2 / (s + EPS)

            if ep_costs < 0 and B < 0:
                optim_case = 3
            elif ep_costs < 0 <= B:
                optim_case = 2
            elif ep_costs >= 0 and B >= 0:
                optim_case = 1
                self._logger.log('Alert! Attempting feasible recovery!', 'yellow')
            else:
                optim_case = 0
                self._logger.log('Alert! Attempting infeasible recovery!', 'red')

        return optim_case, A, B

    def _solve_dual_single_constraint(
        self,
        q: float,
        r: float,
        s: float,
        c: float,
    ) -> tuple[float, float]:
        r"""Analytical solution for the single-constraint dual.

        Problem:
            max g^T x
            s.t. b^T x + c <= 0
                 1/2 x^T H x <= delta
        """
        # CPO uses delta_bar = 2 * KL limit because the constraint is 1/2 x^T H x <= delta.
        delta_bar = 2 * self._cfgs.algo_cfgs.target_kl

        if s <= EPS:
            lam = math.sqrt(q / (delta_bar + EPS))
            nu = 0
            return lam, nu

        A = q - (r * r) / (s + EPS)
        B = delta_bar - (c * c) / (s + EPS)

        lam_a = None
        if A > 0 and B > 0:
            lam_a = math.sqrt(A / (B + EPS))

        lam_b = math.sqrt(q / (delta_bar + EPS))

        def cond_active(lam: float) -> bool:
            return (lam * c + r) > 0

        def dual_val_active(lam: float) -> float:
            return (
                -0.5 * ((q - r * r / (s + EPS)) / (lam + EPS) + (delta_bar - c * c / (s + EPS)) * lam)
                + (r * c) / (s + EPS)
            )

        def dual_val_inactive(lam: float) -> float:
            return -0.5 * (q / (lam + EPS) + delta_bar * lam)

        # Try possible dual solutions and keep the one with the best dual value.
        candidates: list[tuple[float, float, float]] = []

        if lam_a is not None and lam_a > 0 and cond_active(lam_a):
            nu_a = max((lam_a * c + r) / (s + EPS), 0)
            candidates.append((dual_val_active(lam_a), lam_a, nu_a))

        if lam_b > 0 and not cond_active(lam_b):
            candidates.append((dual_val_inactive(lam_b), lam_b, 0))

        if not candidates:
            boundary = None
            if abs(c) > EPS:
                boundary = -r / c
            if boundary is not None and boundary > 0:
                nu_boundary = max((boundary * c + r) / (s + EPS), 0)
                candidates.append((dual_val_active(boundary), boundary, nu_boundary))
            else:
                nu_b = max((lam_b * c + r) / (s + EPS), 0)
                candidates.append((dual_val_inactive(lam_b), lam_b, 0 if nu_b <= EPS else nu_b))

        _, lam_star, nu_star = max(candidates, key=lambda x: x[0])
        return lam_star, nu_star

    def _step_direction(
        self,
        optim_case: int,
        xHx: Tensor,
        x: Tensor,
        A: Tensor,
        B: Tensor,
        q: Tensor,
        p: Tensor,
        r: Tensor,
        s: Tensor,
        ep_costs: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute the update direction."""
        # Case 3/4: cost constraint is not active, so this becomes a normal TRPO step.
        if optim_case in (3, 4):
            alpha = torch.sqrt(2 * self._cfgs.algo_cfgs.target_kl / (xHx + EPS))
            lambda_star = 1 / (alpha + EPS)
            nu_star = torch.zeros(1, device=x.device)
            step_direction = alpha * x
            return step_direction, lambda_star, nu_star

        # Case 0: infeasible, so move mainly in the direction that reduces cost.
        if optim_case == 0:
            lambda_star = torch.zeros(1, device=x.device)
            nu_star = torch.sqrt(2 * self._cfgs.algo_cfgs.target_kl / (s + EPS))
            step_direction = -nu_star * p
            return step_direction, lambda_star, nu_star

        # Otherwise solve the single-constraint CPO dual to combine reward and cost directions.
        lam, nu = self._solve_dual_single_constraint(
            q=q.item(),
            r=r.item(),
            s=s.item(),
            c=ep_costs.item(),
        )
        lambda_star = torch.as_tensor(lam, dtype=torch.float32, device=x.device)
        nu_star = torch.as_tensor(nu, dtype=torch.float32, device=x.device)
        step_direction = (x - nu_star * p) / (lambda_star + EPS)
        return step_direction, lambda_star, nu_star

    def _cpo_search_step(
        self,
        step_direction: Tensor,
        grads: Tensor,
        p_dist: torch.distributions.Distribution,
        obs: Tensor,
        act: Tensor,
        logp: Tensor,
        adv_r: Tensor,
        adv_c: Tensor,
        loss_reward_before: Tensor,
        loss_cost_before: Tensor,
        total_steps: int = 20,
        decay: float = 0.8,
        violation_c: float = 0,
        optim_case: int = 2,
    ) -> tuple[Tensor, int]:
        """Backtracking line search CPO update based on CPO paper."""
        # Start from the full step, then shrink it if KL/cost/reward checks fail.
        step_frac = 1
        theta_old = get_flat_params_from(self._actor_critic.actor)
        expected_reward_improve = grads.dot(step_direction)

        last_kl = 0
        last_surrogate_r = 0
        last_surrogate_c = 0

        for step in range(total_steps):
            # Test a smaller candidate step each time the previous one is rejected.
            new_theta = theta_old + step_frac * step_direction
            set_param_values_to_model(self._actor_critic.actor, new_theta)
            acceptance_step = step + 1

            with torch.no_grad():
                try:
                    # Some candidate policies can become numerically invalid, so catch them.
                    loss_reward = self._loss_pi(obs=obs, act=act, logp=logp, adv=adv_r)
                except ValueError:
                    step_frac *= decay
                    continue

                loss_cost = self._loss_pi_cost(obs=obs, act=act, logp=logp, adv_c=adv_c)
                q_dist = self._actor_critic.actor(obs)
                kl = torch.distributions.kl.kl_divergence(p_dist, q_dist).mean()

            kl = distributed.dist_avg(kl).mean()
            reward_improve = distributed.dist_avg(loss_reward_before - loss_reward).mean()
            surrogate_cost = distributed.dist_avg(loss_cost + violation_c).mean()

            last_kl = kl.item()
            last_surrogate_r = loss_reward.item()
            last_surrogate_c = surrogate_cost.item()

            self._logger.log(
                f'Expected Improvement: {expected_reward_improve.item()} Actual: {reward_improve.item()}',
            )

            # Accept only if the candidate stays inside KL and does not violate the CPO checks.
            if not torch.isfinite(loss_reward) or not torch.isfinite(loss_cost):
                self._logger.log('WARNING: loss not finite')
            elif kl.item() > self._cfgs.algo_cfgs.target_kl:
                self._logger.log(f'INFO: violated KL constraint {kl.item()} at step {step + 1}.')
            elif optim_case == 0:
                if loss_cost.item() < loss_cost_before.item():
                    self._logger.log(f'Accept recovery step at i={acceptance_step}')
                    break
                self._logger.log('INFO: recovery step did not reduce surrogate cost')
            else:
                if reward_improve.item() < 0:
                    self._logger.log('INFO: reward surrogate did not improve')
                elif surrogate_cost.item() > 0:
                    self._logger.log(f'INFO: violated surrogate cost {surrogate_cost.item()}')
                else:
                    self._logger.log(f'Accept step at i={acceptance_step}')
                    break

            step_frac *= decay
        else:
            self._logger.log('INFO: no suitable step found...')
            step_direction = torch.zeros_like(step_direction)
            acceptance_step = 0

        # Restore old parameters; the accepted step direction is returned and applied outside.
        set_param_values_to_model(self._actor_critic.actor, theta_old)

        # Save useful diagnostics for checking whether CPO behaved correctly.
        self._logger.store(
            {
                'Train/KL': last_kl,
                'Misc/LineSearchFrac': step_frac if acceptance_step > 0 else 0,
                'Misc/LastSearchKL': last_kl,
                'Misc/LastSearchSurrogateReward': last_surrogate_r,
                'Misc/LastSearchSurrogateCost': last_surrogate_c,
            },
        )

        return step_frac * step_direction, acceptance_step

    def _update_actor(
        self,
        obs: Tensor,
        act: Tensor,
        logp: Tensor,
        adv_r: Tensor,
        adv_c: Tensor,
    ) -> None:
        """Update actor with paper-style single-constraint CPO."""
        # Use a subset of observations for Fisher-vector products to save computation.
        self._fvp_obs = obs[:: self._cfgs.algo_cfgs.fvp_sample_freq]
        theta_old = get_flat_params_from(self._actor_critic.actor)

        # First compute the reward policy gradient direction.
        self._actor_critic.actor.zero_grad()
        loss_reward = self._loss_pi(obs, act, logp, adv_r)
        loss_reward_before = distributed.dist_avg(loss_reward)
        p_dist = self._actor_critic.actor(obs)

        loss_reward.backward()
        distributed.avg_grads(self._actor_critic.actor)
        grads = -get_flat_gradients_from(self._actor_critic.actor)

        # Approximate H^{-1}g using conjugate gradient instead of forming the Fisher matrix.
        x = conjugate_gradients(self._fvp, grads, self._cfgs.algo_cfgs.cg_iters)
        assert torch.isfinite(x).all(), 'x is not finite'
        xHx = torch.dot(x, self._fvp(x))
        assert xHx.item() >= 0, 'xHx is negative'

        alpha = torch.sqrt(2 * self._cfgs.algo_cfgs.target_kl / (xHx + EPS))

        # Then compute the cost gradient, which is used for the CPO constraint.
        self._actor_critic.zero_grad()
        loss_cost = self._loss_pi_cost(obs, act, logp, adv_c)
        loss_cost_before = distributed.dist_avg(loss_cost)

        loss_cost.backward()
        distributed.avg_grads(self._actor_critic.actor)
        b_grads = get_flat_gradients_from(self._actor_critic.actor)

        # Positive ep_costs means the current policy is above the cost limit.
        ep_costs = torch.as_tensor(
            self._logger.get_stats('Metrics/EpCost')[0] - self._cfgs.algo_cfgs.cost_limit,
            dtype=torch.float32,
            device=obs.device,
        )

        # p is approximately H^{-1}b, the cost direction under the trust-region metric.
        p = conjugate_gradients(self._fvp, b_grads, self._cfgs.algo_cfgs.cg_iters)
        q = distributed.dist_avg(torch.dot(grads, x))
        r = distributed.dist_avg(torch.dot(grads, p))
        s = distributed.dist_avg(torch.dot(b_grads, p))

        optim_case, A, B = self._determine_case(
            b_grads=b_grads,
            ep_costs=ep_costs,
            q=q,
            r=r,
            s=s,
        )

        step_direction, lambda_star, nu_star = self._step_direction(
            optim_case=optim_case,
            xHx=xHx,
            x=x,
            A=A,
            B=B,
            q=q,
            p=p,
            r=r,
            s=s,
            ep_costs=ep_costs,
        )

        step_direction, accept_step = self._cpo_search_step(
            step_direction=step_direction,
            grads=grads,
            p_dist=p_dist,
            obs=obs,
            act=act,
            logp=logp,
            adv_r=adv_r,
            adv_c=adv_c,
            loss_reward_before=loss_reward_before,
            loss_cost_before=loss_cost_before,
            total_steps=20,
            decay=0.8,
            violation_c=float(ep_costs.item()),
            optim_case=optim_case,
        )

        # Apply the accepted CPO step to the actor parameters.
        theta_new = theta_old + step_direction
        set_param_values_to_model(self._actor_critic.actor, theta_new)

        with torch.no_grad():
            final_loss_reward = self._loss_pi(obs, act, logp, adv_r)
            final_loss_cost = self._loss_pi_cost(obs, act, logp, adv_c)
            final_loss = final_loss_reward + final_loss_cost

        # Save useful diagnostics for checking whether CPO behaved correctly.
        self._logger.store(
            {
                'Loss/Loss_pi': final_loss.item(),
                'Misc/AcceptanceStep': accept_step,
                'Misc/Alpha': alpha.item(),
                'Misc/FinalStepNorm': torch.norm(step_direction).mean().item(),
                'Misc/xHx': xHx.item(),
                'Misc/H_inv_g': x.norm().item(),
                'Misc/gradient_norm': torch.norm(grads).mean().item(),
                'Misc/cost_gradient_norm': torch.norm(b_grads).mean().item(),
                'Misc/Lambda_star': lambda_star.item(),
                'Misc/Nu_star': nu_star.item(),
                'Misc/OptimCase': int(optim_case),
                'Misc/A': A.item(),
                'Misc/B': B.item(),
                'Misc/q': q.item(),
                'Misc/r': r.item(),
                'Misc/s': s.item(),
            },
        )