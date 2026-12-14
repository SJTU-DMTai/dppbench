"""Unified LLM client used by DeepPrep.

Two backends are supported:
  * ``backend="api"``  — OpenAI-compatible HTTP API (default; requires only
    the ``openai`` SDK). API credentials are loaded from the project-level
    ``apikeys.json`` file.
  * ``backend="local"``  — a local Hugging Face ``transformers`` model. This
    is loaded **lazily** inside ``chat()`` so that environments that only have
    the OpenAI SDK installed are unaffected.

The class purposely keeps the surface tiny (``chat(messages, system=None)``)
so that both inference and the optional RL trainer can share it.
"""
from __future__ import annotations

import os
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional

from baselines.common.api_keys import load_openai_compatible_api_config
from baselines.common.budget import get_active_budget
from baselines.common.llm_quantization import (fp8_quantization_config, local_torch_dtype,
    require_accelerate, model_dtype_kwargs, LocalModelInitializationError)


@dataclass
class LLMConfig:
    backend: str = "api"           # "api" | "local"
    model: str = "gpt-4o-mini"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.01
    top_p: float = 1.0
    max_tokens: int = 2048
    timeout: int = 600
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    enable_thinking: Optional[bool] = None
    repetition_penalty: float = 1.0
    action_stopping: bool = False


class LLMClient:
    """Tiny wrapper providing a uniform ``chat(messages, system=None)`` API.

    The backend is chosen at construction time. The local backend is loaded
    lazily so the OpenAI-only path has zero extra dependencies.
    """

    def __init__(
        self,
        backend: str = "api",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.01,
        top_p: float = 1.0,
        max_tokens: int = 2048,
        timeout: int = 600,
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
        enable_thinking: Optional[bool] = None,
        repetition_penalty: float = 1.0,
        action_stopping: bool = False,
        diagnostics_dir=None,
        capture_generation: bool = False,
        api_max_retries: Optional[int] = None,
    ) -> None:
        if backend not in ("api", "local"):
            raise ValueError(f"Unknown LLM backend {backend!r}")
        if api_key is not None or base_url is not None:
            raise ValueError(
                "LLM API credentials must be loaded from apikeys.json; "
                "do not pass api_key/base_url through code or CLI."
            )
        api_config = (
            load_openai_compatible_api_config() if backend == "api" else {}
        )
        resolved_model = model or os.environ.get("DEEPPREP_MODEL")
        if backend == "local" and not resolved_model:
            raise ValueError(
                "backend='local' requires llm_model or DEEPPREP_MODEL to point "
                "to a local model checkpoint."
            )
        self.cfg = LLMConfig(
            backend=backend,
            model=resolved_model or os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            api_key=api_config.get("api_key"),
            base_url=api_config.get("base_url"),
            temperature=temperature,
            top_p=float(top_p),
            max_tokens=max_tokens,
            timeout=timeout,
            torch_dtype=torch_dtype,
            device_map=device_map,
            enable_thinking=enable_thinking,
            repetition_penalty=repetition_penalty,
            action_stopping=action_stopping,
        )
        # Lazy-initialised handles
        self._api_client = None     # openai.OpenAI
        self._local_model = None    # transformers model
        self._local_tokenizer = None
        self.total_tokens_used = 0
        self.last_response: Optional[str] = None
        self.diagnostics_path = Path(diagnostics_dir) / "llm_generations.jsonl" if diagnostics_dir else None
        self.generation_records = []
        self._generation = None
        self._capture_generation = capture_generation
        self.last_generation = None
        self._api_max_retries = api_max_retries
        self._grammar_compiler = None

    def _diagnostic(self, event, **values):
        if self.diagnostics_path is None:
            return
        record = dict(event=event, call=len(self.generation_records) + 1)
        record.update(values)
        self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.diagnostics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
            handle.flush()

    def record_parse_outcome(self, action):
        if self.diagnostics_path is not None and self.generation_records:
            self.generation_records[-1]["parser_outcome"] = action.kind
            self._diagnostic("parser_outcome", call=len(self.generation_records),
                             parser_outcome=action.kind)

    # ------------------------------------------------------------------
    @property
    def backend(self) -> str:
        return self.cfg.backend

    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        *,
        response_grammar: Optional[str] = None,
    ) -> str:
        """Send a list of ``{"role", "content"}`` messages and return the
        assistant text. ``system`` is prepended to ``messages`` if provided.
        """
        if response_grammar is not None and self.cfg.backend != "local":
            raise ValueError("response_grammar requires the local Transformers backend")
        if self._capture_generation:
            self.last_generation = None
        budget = get_active_budget()
        if budget is not None:
            budget.consume_llm_call()
        if system is not None:
            messages = [{"role": "system", "content": system}, *messages]
        started = time.perf_counter()
        self._generation = dict(backend=self.cfg.backend, load_seconds=0.,
                                generation_seconds=0., prompt_tokens=None, completion_tokens=None,
                                finish_reason=None, max_token_hit=False)
        self._diagnostic("generation_start", max_tokens=self.cfg.max_tokens if max_tokens is None else max_tokens)
        try:
            if self.cfg.backend == "api":
                answer = self._chat_api(messages, temperature=temperature, max_tokens=max_tokens)
            elif response_grammar is not None:
                answer = self._chat_local(messages, temperature=temperature, max_tokens=max_tokens,
                                          response_grammar=response_grammar)
            else:
                answer = self._chat_local(messages, temperature=temperature, max_tokens=max_tokens)
        except Exception as exc:
            self._generation.update(error=f"{type(exc).__name__}: {exc}", finish_reason="error")
            raise
        finally:
            self._generation["total_seconds"] = time.perf_counter() - started
            if self._capture_generation:
                self.last_generation = dict(self._generation)
            self._diagnostic("generation_end", **self._generation)
            if self.diagnostics_path is not None:
                self.generation_records.append(dict(self._generation))
        if budget is not None:
            budget.check_resources()
        return answer

    # ------------------------------------------------------------------
    # API backend
    # ------------------------------------------------------------------
    def _ensure_api_client(self):
        if self._api_client is not None:
            return
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai package is required for backend='api'. "
                "pip install openai"
            ) from e
        kwargs: dict[str, Any] = {"api_key": self.cfg.api_key}
        if self.cfg.base_url:
            kwargs["base_url"] = self.cfg.base_url
        kwargs["timeout"] = self.cfg.timeout
        if self._api_max_retries is not None:
            kwargs["max_retries"] = self._api_max_retries
        self._api_client = OpenAI(**kwargs)

    def _chat_api(self, messages: list[dict], temperature: Optional[float], max_tokens: Optional[int] = None) -> str:
        started = time.perf_counter()
        try:
            self._ensure_api_client()
        finally:
            if self._generation is not None:
                self._generation["load_seconds"] = time.perf_counter() - started
        temp = self.cfg.temperature if temperature is None else float(temperature)
        started = time.perf_counter()
        try:
            completion = self._api_client.chat.completions.create(
                model=self.cfg.model,
                messages=messages,
                temperature=temp,
                max_tokens=self.cfg.max_tokens if max_tokens is None else max_tokens,
                timeout=self.cfg.timeout,
            )
        finally:
            if self._generation is not None:
                self._generation["generation_seconds"] = time.perf_counter() - started
        usage = getattr(completion, "usage", None)
        from baselines.common.search_cost import record_work
        values = {name: getattr(usage, name, None) for name in
                  ("prompt_tokens", "completion_tokens", "total_tokens")}
        counts = {name: int(value) for name, value in values.items() if value is not None}
        if self._generation is not None:
            reason = getattr(completion.choices[0], "finish_reason", None)
            self._generation.update(generation_seconds=time.perf_counter() - started,
                                    prompt_tokens=values["prompt_tokens"],
                                    completion_tokens=values["completion_tokens"],
                                    finish_reason=reason, max_token_hit=reason == "length")
        if values["total_tokens"] is not None:
            self.total_tokens_used += int(values["total_tokens"])
        record_work("llm_tokens", calls=1, missing_usage_calls=int(len(counts) != 3), **counts)
        ans = completion.choices[0].message.content or ""
        self.last_response = ans
        return ans

    # ------------------------------------------------------------------
    # Local backend (lazy)
    # ------------------------------------------------------------------
    def _ensure_local_model(self):
        if self._local_model is not None:
            return
        try:
            self._load_local_model()
        except LocalModelInitializationError:
            raise
        except Exception as exc:
            raise LocalModelInitializationError(
                f"Cannot initialize local model {self.cfg.model!r}: {type(exc).__name__}: {exc}"
            ) from exc

    def _load_local_model(self):
        require_accelerate(self.cfg.device_map)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "transformers is required for backend='local'. "
                "pip install transformers torch"
            ) from e
        tok = AutoTokenizer.from_pretrained(self.cfg.model, trust_remote_code=True)
        if not getattr(tok, "chat_template", None):
            raise RuntimeError(
                "The local checkpoint tokenizer has no chat_template; "
                "provide the official tokenizer files instead of a base model."
            )
        quantization = fp8_quantization_config(self.cfg.device_map)
        self._weight_quantization = "torchao_fp8_weight_only" if quantization is not None else None
        dtype = self.cfg.torch_dtype
        if dtype in ("auto", "bfloat16"):
            dtype = local_torch_dtype(self.cfg.device_map)
        mdl = AutoModelForCausalLM.from_pretrained(
            self.cfg.model,
            trust_remote_code=True,
            **model_dtype_kwargs(dtype),
            device_map=self.cfg.device_map,
            quantization_config=quantization,
        )
        mdl.eval()
        self._local_tokenizer = tok
        self._local_model = mdl

    def _grammar_logits_processor(self, grammar, eos_ids):
        try:
            import xgrammar
            from xgrammar.contrib.hf import LogitsProcessor
        except ImportError as exc:
            raise RuntimeError("Constrained DAG generation requires a compatible xgrammar installation") from exc
        if self._grammar_compiler is None:
            info = xgrammar.TokenizerInfo.from_huggingface(
                self._local_tokenizer, vocab_size=self._local_model.config.vocab_size,
                stop_token_ids=eos_ids,
            )
            self._grammar_compiler = xgrammar.GrammarCompiler(info)
        return LogitsProcessor(self._grammar_compiler.compile_grammar(grammar))

    def _chat_local(self, messages: list[dict], temperature: Optional[float], max_tokens: Optional[int] = None,
                    *, response_grammar: Optional[str] = None) -> str:
        started = time.perf_counter()
        try:
            self._ensure_local_model()
        finally:
            if self._generation is not None:
                self._generation["load_seconds"] = time.perf_counter() - started
        self._diagnostic("model_ready", load_seconds=time.perf_counter() - started)
        tok = self._local_tokenizer
        mdl = self._local_model
        template_options = {}
        if self.cfg.enable_thinking is not None:
            template_options["enable_thinking"] = self.cfg.enable_thinking
        prompt = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
        import torch  # noqa: WPS433  -- local-only import
        inputs = tok(prompt, return_tensors="pt").to(mdl.device)
        prompt_tokens = int(inputs["attention_mask"].sum().item())
        if self._generation is not None:
            self._generation["prompt_tokens"] = prompt_tokens
        self._diagnostic("prompt_ready", prompt_tokens=prompt_tokens)
        temp = self.cfg.temperature if temperature is None else float(temperature)
        eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
        generation_kwargs = {}
        boundary = None
        if response_grammar is not None:
            if not eos_ids:
                raise ValueError("Constrained generation requires a tokenizer EOS token")
            generation_kwargs["logits_processor"] = [self._grammar_logits_processor(response_grammar, eos_ids)]
            generation_kwargs["forced_eos_token_id"] = None
            if self._generation is not None:
                self._generation["constrained_decoding"] = True
        elif self.cfg.action_stopping:
            from transformers import StoppingCriteria, StoppingCriteriaList
            from .action_protocol import ActionBoundary
            boundary = ActionBoundary(tok, inputs["input_ids"].shape[1])
            class CompleteActionCriteria(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return torch.tensor([boundary.check(row) for row in input_ids],
                                        dtype=torch.bool, device=input_ids.device)
            generation_kwargs["stopping_criteria"] = StoppingCriteriaList([CompleteActionCriteria()])
        else:
            for marker in ("</expand>", "</answer>"):
                marker_ids = tok.encode(marker, add_special_tokens=False)
                if len(marker_ids) == 1 and marker_ids[0] not in eos_ids:
                    eos_ids.append(marker_ids[0])
        started = time.perf_counter()
        try:
            with torch.no_grad():
                out = mdl.generate(
                    **inputs,
                    max_new_tokens=self.cfg.max_tokens if max_tokens is None else max_tokens,
                    do_sample=temp > 0,
                    temperature=max(temp, 0.01),
                    top_p=self.cfg.top_p,
                    repetition_penalty=self.cfg.repetition_penalty,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=eos_ids or None,
                    **generation_kwargs,
                )
        finally:
            if self._generation is not None:
                self._generation["generation_seconds"] = time.perf_counter() - started
        generation_seconds = time.perf_counter() - started
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        from baselines.common.search_cost import record_work
        completion_tokens = int(gen_ids.numel())
        limit = self.cfg.max_tokens if max_tokens is None else max_tokens
        if self._generation is not None:
            action_stop = boundary.reason if boundary is not None else None
            eos_stop = bool(completion_tokens and int(gen_ids[-1].item()) in eos_ids)
            self._generation.update(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                                    generation_seconds=generation_seconds,
                                    finish_reason=("action_" + action_stop if action_stop else
                                                   "eos" if eos_stop else
                                                   "max_tokens" if completion_tokens >= limit else "other"),
                                    max_token_hit=completion_tokens >= limit)
        self.total_tokens_used += prompt_tokens + completion_tokens
        record_work("llm_tokens", calls=1, missing_usage_calls=0,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens)
        # DeepPrep action markers may be registered as special tokens. They
        # must survive decoding so the protocol parser can see them.
        ans = tok.decode(gen_ids, skip_special_tokens=False)
        self.last_response = ans
        return ans

    # ------------------------------------------------------------------
    def attach_local_model(self, model, tokenizer) -> None:
        """Inject an externally loaded HF model (e.g. by ``RLTrainer``) so
        inference and training can share the same weights without reloading.
        """
        self._local_model = model
        self._local_tokenizer = tokenizer
        self._grammar_compiler = None
        self.cfg.backend = "local"

    def runtime_metadata(self) -> dict:
        """Serializable checkpoint and generation metadata for run logs."""
        metadata = {
            "backend": self.cfg.backend,
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "max_new_tokens": self.cfg.max_tokens,
            "enable_thinking": self.cfg.enable_thinking,
            "repetition_penalty": self.cfg.repetition_penalty,
            "torch_dtype": self.cfg.torch_dtype,
            "weight_quantization": getattr(self, "_weight_quantization", None),
            "device_map": self.cfg.device_map,
            "total_tokens_used": self.total_tokens_used,
            "action_stopping": self.cfg.action_stopping,
            "generation_diagnostics": str(self.diagnostics_path) if self.diagnostics_path else None,
        }
        tok = self._local_tokenizer
        if tok is not None:
            metadata["chat_template"] = getattr(tok, "chat_template", None)
            metadata["special_tokens_map"] = getattr(tok, "special_tokens_map", {})
        return metadata


__all__ = ["LLMClient", "LLMConfig"]
