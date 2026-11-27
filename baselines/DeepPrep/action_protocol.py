"""Conservative action boundaries shared by parsing and local generation."""
from __future__ import annotations

import re


CLOSING_ACTIONS = ("</execute>", "</expand>", "</answer>")
_REASONING = re.compile(r"<(think|plan)>.*?</\1>", re.DOTALL)
_OPEN_REASONING = re.compile(r"<(?:think|plan)>")
_FENCES = re.compile(r"(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*(?:\n|$)")


def action_surface(text: str) -> str:
    """Mask explicit reasoning and quoted examples without moving offsets."""
    def blank(match):
        return re.sub(r"[^\n]", " ", match.group())
    text = _REASONING.sub(blank, text)
    # Qwen can put the opening thinking tag in the prompt rather than output.
    if "</think>" in text:
        end = text.rfind("</think>") + len("</think>")
        text = re.sub(r"[^\n]", " ", text[:end]) + text[end:]
    opened = _OPEN_REASONING.search(text)
    if opened:
        text = text[:opened.start()] + re.sub(r"[^\n]", " ", text[opened.start():])
    text = _FENCES.sub(blank, text)
    # An incomplete fence also prevents an example from becoming an action.
    fence = re.search(r"(?m)^[ \t]*(?:```|~~~)", text)
    if fence:
        text = text[:fence.start()] + re.sub(r"[^\n]", " ", text[fence.start():])
    text = re.sub(r"(?m)^[ \t]*>.*$", blank, text)
    text = re.sub(r"`[^`\n]*`", blank, text)
    return text


def complete_action(text: str) -> str | None:
    """Stop only a whole standalone action, not a tag mentioned in prose.

    Untagged explanatory prose is deliberately not guessed to be reasoning.
    Such responses continue to EOS/max tokens and use the normal parser.
    Operator legality and materialization are still checked by the agent.
    """
    surface = action_surface(text).strip()
    if not surface or not surface.endswith(CLOSING_ACTIONS):
        return None
    # Lazy import avoids a client/agent import cycle and keeps transformers optional.
    from .tree_agent import parse_response
    parsed = parse_response(surface)
    if parsed.kind not in ("expand", "answer") or not parsed.chain_str:
        return None
    if parsed.kind == "answer":
        if parsed.chain_str.strip().lower() in ("root", "<root>"):
            return None
        pattern = r"<answer(?:\s[^>]*)?>.*?</answer>"
    elif surface.startswith("<expand"):
        pattern = r"<expand(?:\s[^>]*)?>.*?</expand>"
    else:
        from .tree_agent import _NATIVE_EXECUTE_RE
        return "execute" if _NATIVE_EXECUTE_RE.fullmatch(surface) else None
    return parsed.kind if re.fullmatch(pattern, surface, re.DOTALL) else None


class ActionBoundary:
    """Token-context-aware detector; closing tags need not be special tokens."""

    def __init__(self, tokenizer, prompt_length: int):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.tail_tokens = max(24, max(len(tokenizer.encode(tag, add_special_tokens=False))
                                      for tag in CLOSING_ACTIONS) + 8)
        self.reason = None

    def check(self, row) -> bool:
        generated = row[self.prompt_length:]
        tail = self.tokenizer.decode(generated[-self.tail_tokens:], skip_special_tokens=False)
        if not tail.rstrip().endswith(CLOSING_ACTIONS):
            return False
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        self.reason = complete_action(text)
        return self.reason is not None


__all__ = ["action_surface", "complete_action", "ActionBoundary"]
