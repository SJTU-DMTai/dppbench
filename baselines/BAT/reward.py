"""BAT reward model.

Native mode combines target-column recall with sampled validation fitness.
The validation extension uses fitness only, with one fixed reference scale for
error metrics. Setting use_downstream=False in native mode is schema-only.

  reward = alpha * column_similarity
         + beta  * downstream_metric  (task-metric reward)
         + gamma * llm_judge          (optional, in {0, 0.5, 1})

Downstream training uses fixed model parameters through the shared evaluator.
"""
from __future__ import annotations

import re
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from baselines.common.data_ctx import DataContext
from baselines.common.pipeline import Pipeline
from baselines.common.search_reward import fitness_to_reward

from . import prompts
from .action import (
    _column_similarity,
    _sandbox_columns,
    expected_target_columns,
)
from .node import MCTSNode

if TYPE_CHECKING:
    from baselines.DeepPrep.llm_client import LLMClient
    from .evaluator import BATEvaluator
    from .sandbox import Sandbox


_REWARD_TAG_RE = re.compile(r"<reward>(.*?)</reward>", re.DOTALL)


def _parse_llm_reward(text: str) -> Optional[float]:
    m = _REWARD_TAG_RE.search(text or "")
    raw = (m.group(1) if m else text or "").strip()
    block = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
    if block:
        raw = block.group(1).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            raw = str(parsed.get("reward", "0"))
    except Exception:
        pass
    try:
        v = float(raw)
    except Exception:
        return None
    if v >= 1.0:
        return 1.0
    if v >= 0.5:
        return 0.5
    return 0.0


@dataclass
class BATRewardConfig:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.0
    use_downstream: bool = True
    use_llm_judge: bool = False
    columns_match_threshold: float = 1.0  # compatibility; exact equality is used
    mode: str = "native"
    error_reward_scale: Optional[float] = None

    def __post_init__(self):
        if self.mode not in ("native", "validation"):
            raise ValueError("BAT reward mode must be native or validation")
        if self.mode == "validation" and not self.use_downstream:
            raise ValueError("Validation reward requires downstream evaluation")
        if self.error_reward_scale is not None and (
                not math.isfinite(self.error_reward_scale) or self.error_reward_scale <= 0):
            raise ValueError("error_reward_scale must be positive and finite")


class BATReward:
    """Compute the fused BAT reward for a terminal MCTS node.

    The reward function is invoked exactly once per END node by the
    MCTS solver during backpropagation. Side effects: it materialises
    ``end_node.column_similarity / downstream_fitness / reward_value /
    reward_breakdown`` for downstream serialisation.
    """

    def __init__(
        self,
        ctx: DataContext,
        sandbox: "Sandbox",
        downstream_evaluator: Optional["BATEvaluator"] = None,
        llm: Optional["LLMClient"] = None,
        config: Optional[BATRewardConfig] = None,
    ) -> None:
        self.ctx = ctx
        self.sandbox = sandbox
        self.downstream_evaluator = downstream_evaluator
        self.llm = llm
        self.config = config or BATRewardConfig()
        self.error_reward_scale = self.config.error_reward_scale

    def _performance_reward(self, fitness, metric):
        if self.config.mode == "validation" and metric in {"rmse", "mse", "mae", "logloss"}:
            error = -float(fitness)
            if error < 0:
                raise ValueError("Error-metric fitness must be negated")
            if self.error_reward_scale is None:
                # Fix one reference for this run; never rescale previously backed-up rewards.
                self.error_reward_scale = error if error > 0 else 1.0
            return self.error_reward_scale / (self.error_reward_scale + error)
        return fitness_to_reward(fitness, metric)

    # ------------------------------------------------------------------
    def score(self, end_node: MCTSNode) -> tuple[float, dict]:
        cfg = self.config
        breakdown: dict = {}

        steps = list(end_node.final_pipeline_steps
                     or end_node.latest_pipeline_steps())
        pipeline = getattr(end_node, 'effective_pipeline', None) or Pipeline(steps=steps)
        if getattr(end_node, 'repair_report', None):
            breakdown.update(repair=end_node.repair_report, raw_yaml=end_node.raw_pipeline_yaml,
                             effective_yaml=pipeline.to_yaml())

        # ---- 1. Execute the pipeline in the sandbox to compute column sim
        column_similarity = 0.0
        columns_match = False
        exec_error: Optional[str] = end_node.exec_error
        if not steps:
            exec_error = exec_error or "empty pipeline"
        elif not exec_error:
            self.sandbox.restore(self.sandbox._initial_snapshot)  # type: ignore[arg-type, attr-defined]
            exec_res = (self.sandbox.execute_chain(steps, pipeline=pipeline)
                        if getattr(self.ctx, 'shared_repair', False) else self.sandbox.execute_chain(steps))
            if not exec_res.success:
                exec_error = exec_res.error
            else:
                expected = expected_target_columns(self.ctx)
                actual = _sandbox_columns(self.sandbox)
                column_similarity = _column_similarity(actual, expected)
                columns_match = set(actual) == set(expected)

        end_node.exec_error = exec_error
        end_node.column_similarity = column_similarity
        end_node.columns_match = columns_match
        breakdown["column_similarity"] = column_similarity
        breakdown["columns_match"] = columns_match
        breakdown["exec_error"] = exec_error

        # ---- 2. Downstream training (optional) -------------------------
        downstream_score = 0.0
        downstream_fitness: Optional[float] = None
        downstream_metrics: dict = {}
        downstream_error: Optional[str] = None
        if cfg.use_downstream and self.downstream_evaluator is not None and not exec_error:
            (
                downstream_fitness,
                downstream_metrics,
                downstream_error,
            ) = self.downstream_evaluator.evaluate_for_agent(pipeline)
            if downstream_fitness is None or not math.isfinite(downstream_fitness):
                downstream_error = downstream_error or "downstream evaluation returned no finite validation fitness"
            elif downstream_error is None:
                downstream_score = self._performance_reward(
                    downstream_fitness, self.downstream_evaluator.metric_key
                )
        elif cfg.use_downstream and self.downstream_evaluator is None:
            downstream_error = "downstream evaluator is required when use_downstream=True"
        end_node.downstream_fitness = downstream_fitness
        end_node.downstream_error = downstream_error
        end_node.downstream_metrics = downstream_metrics or {}
        breakdown["downstream_fitness"] = downstream_fitness
        breakdown["downstream_reward"] = downstream_score
        breakdown["metric_name"] = getattr(self.downstream_evaluator, "metric_key", None)
        breakdown["downstream_metrics"] = downstream_metrics
        breakdown["downstream_error"] = downstream_error
        breakdown["reward_mode"] = cfg.mode
        breakdown["error_reward_scale"] = self.error_reward_scale

        # ---- 3. LLM judge (optional) -----------------------------------
        llm_score = 0.0
        if cfg.use_llm_judge and self.llm is not None:
            obs_text = ""
            try:
                obs_text = self.sandbox._observe().text  # type: ignore[attr-defined]
            except Exception:
                obs_text = ""
            judge_prompt = prompts.render_reward_judge(
                task_type=self.ctx.task_type,
                data_name=self.ctx.data_name,
                obs_after_exec=obs_text,
                pipeline_ops=[s.op for s in steps],
                columns_match=columns_match,
                column_similarity=column_similarity,
                downstream_fitness=downstream_fitness,
                exec_error=exec_error,
            )
            try:
                resp = self.llm.chat(
                    [
                        {"role": "system", "content": prompts.SYSTEM_BAT},
                        {"role": "user", "content": judge_prompt},
                    ]
                )
                parsed = _parse_llm_reward(resp)
                if parsed is not None:
                    llm_score = parsed
            except Exception:
                llm_score = 0.0
        breakdown["llm_judge"] = llm_score

        # ---- 4. Fuse ----------------------------------------------------
        weighted_alpha = cfg.alpha
        weighted_beta = cfg.beta if cfg.use_downstream else 0.0
        weighted_gamma = cfg.gamma if cfg.use_llm_judge else 0.0
        denom = weighted_alpha + weighted_beta + weighted_gamma
        if cfg.mode == "validation":
            # Schema is enforced by the legality gate, not a soft feature-retention bonus.
            reward = downstream_score
        elif denom <= 0:
            reward = 0.0
        else:
            reward = (
                weighted_alpha * column_similarity
                + weighted_beta * downstream_score
                + weighted_gamma * llm_score
            ) / denom

        # If pipeline did not execute, force a 0 reward so the search
        # avoids it.
        if exec_error or (cfg.use_downstream and downstream_error):
            reward = 0.0

        end_node.reward_value = reward
        end_node.reward_breakdown = breakdown
        initial = getattr(self.sandbox, "_initial_snapshot", None)
        if initial is not None:
            try:
                self.sandbox.restore(initial)
            except Exception:
                pass
        return reward, breakdown


__all__ = ["BATReward", "BATRewardConfig"]
