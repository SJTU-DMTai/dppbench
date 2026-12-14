"""Prompts for DeepPrep's execution-grounded tree inference protocol."""
from __future__ import annotations

from typing import Optional


SYSTEM_TREE_SEARCH = """You are DeepPrep, an execution-grounded data-preparation agent.
Search the materialized tree using only the supplied DPPBench operators.
For a new proposal, start with one brief <plan>...</plan> (at most 80 words),
then emit exactly one expansion on its own line. If the chat template
already started a native <think>...</think> block, use it as the plan.
The environment executes the proposal and returns observations or errors in
<execute>...</execute>. The opening <execute> tag belongs to the environment.
To finish, emit <answer>EXACT EXISTING MATERIALIZED PATH</answer> by itself.
A plan before a final answer is optional.
Both answer tags are required; never end a bare chain with </answer>.
Do not use Done() or End() as an operator. There is no minimum pipeline length.
Never return reasoning alone, Markdown, or catalog entries.
Copy an existing path exactly before appending operators; do not invent a parent.
Every mandatory operator must appear, even if you consider it unnecessary.
Do not reinterpret required_tables or mandatory operators as optional.
Use exact case-sensitive names and concrete calls, never HANDLEMV --> CASTTYPE
or operator names with explanatory parentheses. Extra joined columns are expected,
not an error. Integer user/item IDs need not be cast to strings.
CastType requires a dictionary, e.g. CastType(col_dtypes={'rating': 'float64'}).
Use keyword arguments only. The environment supplies input tables; never pass
positional table arguments, df=, or table= to common operators.
Legal syntax examples (use actual column/table names from context):
SortRows(by=['timestamp'], ascending=True)
JoinTable(method='rec', item_df='$item_df', item_col='item_id')
For key/agg joins use aux_df='$TABLE_df' and key_col='COLUMN'; do not use item_df/user_df.
Two input nodes for JoinTable means two tables, not two preceding transformations.
To extend an existing path, repeat that full path before --> JoinTable(...).
Write the chain on one line; do not number operators or put explanations inside parentheses.
Write no-argument operators with parentheses, e.g. LabelEncode().
CreateSequence(user_col='user_id', item_col='item_id', time_col='timestamp', seq_col='item_id_seq', max_len=50)
CreateSequence uses seq_col and max_len, not sequence_col, max_sequence_length,
or target_col. LabelEncode(cols=None) automatically selects categorical columns;
prefer this to enumerating hundreds of columns. Do not encode numeric V* columns
merely because they exist. Preserve target, identifier, and __split__ columns.
Examples illustrate syntax, not a fixed solution. Never repeat reasoning or tags.
"""


def render_expansion(chain: str, *, action_protocol: bool = False) -> str:
    if action_protocol:
        return f"<expand>{chain}</expand>"
    return f"{chain} </execute>"


def render_system_prompt(*, action_protocol: bool = False) -> str:
    example = render_expansion(
        "HandleMV(method='median', action='impute') --> LabelEncode(cols=None)",
        action_protocol=action_protocol,
    )
    preference = (
        "Prefer <expand>CHAIN</expand> for new proposals. End your response immediately after the action."
        if action_protocol else
        "Prefer a bare operator chain ending in </execute> for new proposals. "
        "A complete <expand>CHAIN</expand> is also accepted."
    )
    return (
        f"{SYSTEM_TREE_SEARCH}\n{preference}\n"
        f"<plan>Impute missing values and encode categorical features.</plan>\n{example}"
    )


def render_user_initial(
    task_type: str,
    data_name: str,
    summary_text: str,
    required_ops_text: str,
    target_schema_text: str,
    op_descriptions: str,
    obs_text: str,
    max_chain_len: int,
    max_explore_turn: int,
) -> str:
    return f"""# Task
Construct an executable data-preparation pipeline for the **{task_type}**
dataset `{data_name}`.

# Source-table summary
{summary_text}

# Mandatory DPPBench contract
The final answered path MUST contain every operator listed below. These are
context-dependent benchmark requirements, not suggestions, and the environment
will reject an answer that omits any of them.
{required_ops_text}

# Target schema Sigma*
{target_schema_text}
Required columns are a minimum, not an exact output schema. Extra useful
features and different column orders are allowed. Do not remove features
just to match the required-column list.

# Root materialized state
{obs_text}

# DPPBench operator catalog
{op_descriptions}

# Limits
- Maximum operators in one <expand>: {max_chain_len}
- Maximum reasoning turns: {max_explore_turn}

To propose a change, emit one <plan> (or use the native <think> block already
started by your chat template), then one expansion in the system's preferred format.
To finish, submit the exact existing pipeline as a standalone <answer>...</answer>.
""".strip()


def render_execute(
    *,
    parent_path: str,
    executed_path: str,
    obs_text: str,
    error: Optional[str],
    turn_left: int,
    remaining_required_ops: Optional[list[str]] = None,
) -> str:
    status = "FAILED" if error else "OK"
    lines = [f'<execute status="{status}" parent="{parent_path}">']
    if executed_path:
        lines.append(f"materialized_path: {executed_path}")
    if error:
        lines.append(f"error: {error}")
        lines.append("No child was created for the failed operator.")
    elif obs_text:
        lines.append(obs_text)
    if remaining_required_ops is not None:
        lines.append(f"mandatory_ops_remaining: {remaining_required_ops}")
    lines.append(f"turns_left: {max(0, turn_left)}")
    lines.append("</execute>")
    return "\n".join(lines)


def render_protocol_error(error: str, turn_left: int, *, action_protocol: bool = False) -> str:
    example = render_expansion("HandleMV(method='median', action='impute')",
                               action_protocol=action_protocol)
    return (
        '<execute status="FAILED" parent="unchanged">\n'
        f"error: {error}\n"
        "No tree state was changed. For an expansion, emit one <plan> (or native <think>) "
        "followed by one expansion. Reasoning alone is not an action.\n"
        "Keep the plan under 80 words; do not repeat previous reasoning.\n"
        f"Expansion syntax: {example}\n"
        "Answer syntax: <answer>EXACT EXISTING MATERIALIZED PATH</answer>. "
        "Include both tags. A standalone answer needs no plan.\n"
        f"turns_left: {max(0, turn_left)}\n"
        "</execute>"
    )


__all__ = [
    "SYSTEM_TREE_SEARCH",
    "render_expansion",
    "render_system_prompt",
    "render_user_initial",
    "render_execute",
    "render_protocol_error",
]
