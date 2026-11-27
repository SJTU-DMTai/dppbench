# DeepPrep Baseline

This adapter runs a released DeepPrep checkpoint with execution-grounded tree
inference over DPPBench's shared operator space. Model training is intentionally
out of scope; `rl_trainer.py` remains a non-functional placeholder.

## Alignment

| Aspect | Implementation |
|---|---|
| Model action | Native concrete chain ending in `</execute>`, or one `<expand>` / `<answer>` |
| Environment action | Structured execution feedback; model claims never substitute for real execution |
| Tree state | Materialized table-set snapshot per node |
| Tree edge | One successfully executed operator instance |
| Parent selection | Full root-to-node path including parameters |
| Backtracking | Non-local parent selection in `<expand>` |
| Termination | Budget-limited candidate comparison in task-metric mode; validated answer in schema-only mode |
| Search feedback | Schema, execution/training errors, and sampled validation fitness |
| Downstream metric | Fixed-parameter training on up to 10,000 sampled rows; no HPO or standard-test scoring during search |
| Finalization | Hard validation of the materialized effective DAG; shared mandatory completion is logged |

The default task-metric-feedback mode is a DPPBench adaptation, not schema-only paper
inference. It reuses the shared search evaluator, caches candidate scores, and
selects the highest validation fitness within the existing search/evaluation budget.
LLM observation sampling (`small_n`) is independent of `downstream_eval_n`.
Set `downstream_feedback: false` to restore schema-only search. Frozen standard
test replay and final reporting remain separate from the search objective.

DPPBench necessarily differs from the original method in its shared operator
space and downstream benchmark objective. `TargetSchema` is derived from the
public `DataContext` and model-input contract; the target task's `prepare.yaml`
is never exposed to the agent.

## Checkpoint

Set the released checkpoint either in `config.yaml` or through:

```bash
export DEEPPREP_MODEL=/absolute/path/to/the/released/checkpoint
```

The local loader requires the checkpoint's own tokenizer and `chat_template`.
It preserves special action tokens during decoding. A base Qwen model or a
generic OpenAI API model is not treated as an equivalent replacement.

Important defaults:

| Key | Default |
|---|---|
| `llm_backend` | `local` |
| `temperature` | `0.01` |
| `top_p` | `1.0` |
| `max_explore_turn` | `10` |
| `downstream_feedback` | `true` (sampled validation adaptation) |

Ordinary runs disable the unsuccessful experimental enhancements:
`repetition_recovery=False`, `action_protocol=False`, `rich_guidance=False`.
These opt-in implementations remain solely for reproducible ablations.
Strict operator/feature-selection validation, transactional execution,
materialized-state consistency, candidate archive/input feedback and generation
diagnostics remain enabled. `strict_response_parse=True` independently masks
explicit quoted/fenced examples and unfinished reasoning before parsing actions.
This does not turn malformed final-answer prose or repeated actions into a valid
answer. The shared client and Sandbox keep their existing defaults for BAT.

## Outputs

`best_pipeline.yaml` is the selected effective pipeline, including any logged
mandatory completion. `agent_log.json` records checkpoint and generation
settings plus the complete assistant/environment transcript. `tree.json`
stores parameterized paths and all materialized tree nodes.
`llm_generations.jsonl` records call progress, host timings, token counts,
finish reasons and parser outcomes as the run proceeds.

## Verification

The protocol tests are CPU-only and require no dataset:

```bash
python -m unittest baselines.DeepPrep.test_deepprep_protocol -v
```

Local weight loading uses `DPPBENCH_LLM_QUANTIZATION=auto` by default: FP8
when CUDA hardware and torchao support it, otherwise unquantized weights with
a warning. Set `none` to disable quantization or `fp8` to require it strictly.
CPU loading uses FP32; this does not imply an 8B model fits available memory.
Quantization is optional; install compatible torchao/transformers on the GPU
server if required. Model choices and downstream-feedback defaults are retained.
