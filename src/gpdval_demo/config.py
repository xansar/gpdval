"""LLM provider abstraction — wraps OpenAI and Anthropic clients, plus agentic loop."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from anthropic import NOT_GIVEN, Anthropic
from openai import OpenAI


class ProviderType(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


def _detect_provider(model: str) -> ProviderType:
    """Detect provider from model name prefix."""
    model_lower = model.lower()
    if any(p in model_lower for p in ("gpt", "o1", "o3", "o4", "davinci", "deepseek")):
        return ProviderType.OPENAI
    if any(p in model_lower for p in ("claude",)):
        return ProviderType.ANTHROPIC
    msg = f"Cannot detect provider for model '{model}'. Use a known model name prefix (gpt-*, claude-*, deepseek*)."
    raise ValueError(msg)


def get_openai_client(model: str) -> OpenAI:
    """Create an OpenAI client, auto-configuring base_url for known providers.

    DeepSeek models automatically use https://api.deepseek.com.
    Set DEEPSEEK_API_KEY env var (or OPENAI_API_KEY as fallback).
    """
    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", None)

    if "deepseek" in model.lower() and not base_url:
        base_url = "https://api.deepseek.com"

    return OpenAI(api_key=api_key, base_url=base_url)


class LLMProvider:
    """Unified interface for OpenAI and Anthropic chat completions."""

    def __init__(
        self,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
    ):
        openai_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        anthropic_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")

        self._openai = OpenAI(api_key=openai_key) if openai_key else None
        self._anthropic = Anthropic(api_key=anthropic_key) if anthropic_key else None

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a completion, routing to the correct provider based on the model name."""
        provider = _detect_provider(model)

        if provider == ProviderType.OPENAI:
            return self._generate_openai(prompt, system_prompt, model, temperature, max_tokens)
        return self._generate_anthropic(prompt, system_prompt, model, temperature, max_tokens)

    def _generate_openai(
        self, prompt: str, system: str, model: str, temperature: float, max_tokens: int
    ) -> str:
        if self._openai is None:
            raise RuntimeError("OpenAI client not available — set OPENAI_API_KEY")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._openai.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""

    def _generate_anthropic(
        self, prompt: str, system: str, model: str, temperature: float, max_tokens: int
    ) -> str:
        if self._anthropic is None:
            raise RuntimeError("Anthropic client not available — set ANTHROPIC_API_KEY")
        resp = self._anthropic.messages.create(
            model=model,
            system=system if system else NOT_GIVEN,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.content[0].text


# ---------------------------------------------------------------------------
# Shared tool definition for the agentic loop
# ---------------------------------------------------------------------------

RUN_PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute Python code in a sandbox with openpyxl available for xlsx manipulation. "
            "Reference/input files are in the directories specified in your system prompt. "
            "Use environment variables INPUT_DIR, OUTPUT_DIR (rollout) or "
            "SUBMISSION_A_DIR, SUBMISSION_B_DIR, GROUND_TRUTH_DIR (judge) to locate files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute. Use openpyxl to read/write xlsx files.",
                }
            },
            "required": ["code"],
        },
    },
}

# ---------------------------------------------------------------------------
# Agentic loop — shared by rollout and judge
# ---------------------------------------------------------------------------


def run_agentic_loop(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    execute_tool: Callable[[str, dict[str, Any]], str],
    is_final_answer: Callable[[str], bool],
    parse_final_answer: Callable[[str], Any],
    max_turns: int = 20,
    thinking_prompt: str = (
        "Continue working on the task. Call a tool when you have code to execute, "
        'or output "Final Answer:" when completely done.'
    ),
    max_retries: int = 3,
    trajectory_log: str | None = None,
    verbose: bool = True,
    on_turn: Callable[[int, int], None] | None = None,
) -> tuple[Any, int, list[dict[str, Any]]]:
    """Run an agentic conversation loop with tool calling and Final Answer detection.

    Args:
        client: OpenAI client instance.
        model: Model name to use.
        system_prompt: System-level instructions.
        user_prompt: Initial user message.
        tools: List of tool definitions (OpenAI function calling format).
        execute_tool: Callback to execute a tool by name and arguments dict.
                      Returns the tool result string.
        is_final_answer: Returns True if the assistant message content signals completion.
        parse_final_answer: Extracts the structured result from the final answer text.
        max_turns: Maximum conversation turns before giving up.
        thinking_prompt: Message injected after plain-text assistant responses
                         to keep the loop going.
        max_retries: Max API retries on transient errors.
        trajectory_log: Optional path to a .jsonl file for real-time trajectory
                        streaming. Each message is written as a JSON line immediately
                        when appended to the conversation.

    Returns:
        Tuple of (parsed_result, num_turns, messages).
        messages is the full conversation history including all LLM responses,
        tool calls, and tool results.

    Raises:
        RuntimeError: If max_turns is exceeded without Final Answer.
    """
    import os as _os

    def _emit(msg: dict):
        """Append to in-memory messages and write to trajectory_log if set."""
        messages.append(msg)
        if trajectory_log is not None:
            with open(trajectory_log, "a") as _f:
                _f.write(json.dumps(msg, ensure_ascii=False) + "\n")
                _f.flush()
                _os.fsync(_f.fileno())

    messages: list[dict[str, Any]] = []
    _emit({"role": "system", "content": system_prompt})
    _emit({"role": "user", "content": user_prompt})

    for turn in range(1, max_turns + 1):
        if on_turn:
            on_turn(turn, max_turns)
        if verbose:
            print(f"  [turn {turn}/{max_turns}] Calling {model}...", flush=True)

        # Call API with retries
        resp = None
        last_error = None
        for attempt in range(max_retries):
            try:
                t_api = time.time()
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                )
                if verbose:
                    print(f"  [turn {turn}/{max_turns}] API response in {time.time() - t_api:.1f}s", flush=True)
                break
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
                if status in (429, 500, 502, 503, 504):
                    wait = 2**attempt
                    print(f"  [api] Retry {attempt + 1}/{max_retries} after {wait}s: {exc}", flush=True)
                    time.sleep(wait)
                else:
                    raise

        if resp is None:
            raise RuntimeError(f"API call failed after {max_retries} retries: {last_error}")

        msg = resp.choices[0].message
        content = msg.content or ""
        reasoning_content = getattr(msg, "reasoning_content", None) or ""

        # Case 1: Final Answer detected
        if content and is_final_answer(content):
            if verbose:
                print(f"  [turn {turn}/{max_turns}] Final Answer detected", flush=True)
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning_content:
                assistant_msg["reasoning_content"] = reasoning_content
            _emit(assistant_msg)
            result = parse_final_answer(content)
            return result, turn, messages

        # Case 2: Tool calls
        if msg.tool_calls:
            if verbose:
                n_tools = len(msg.tool_calls)
                print(f"  [turn {turn}/{max_turns}] {n_tools} tool call(s), executing...", flush=True)

            # Append assistant message with tool calls
            assistant_msg = {
                "role": "assistant",
                "content": content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            if reasoning_content:
                assistant_msg["reasoning_content"] = reasoning_content
            _emit(assistant_msg)

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                t_tool = time.time()
                tool_result = execute_tool(tc.function.name, args)
                if verbose:
                    result_preview = tool_result[:200].replace("\n", " ")
                    print(f"  [turn {turn}/{max_turns}] tool done in {time.time() - t_tool:.1f}s → {result_preview}...", flush=True)
                _emit({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_result,
                })
            continue

        # Case 3: Plain text (thinking/planning) — inject prompt to continue
        if verbose:
            text_preview = content[:150].replace("\n", " ")
            print(f"  [turn {turn}/{max_turns}] text response → {text_preview}...", flush=True)
        assistant_msg = {"role": "assistant", "content": content}
        if reasoning_content:
            assistant_msg["reasoning_content"] = reasoning_content
        _emit(assistant_msg)
        _emit({"role": "user", "content": thinking_prompt})

    raise RuntimeError(f"Agent did not produce Final Answer within {max_turns} turns.")