"""
Reformat mmdra-hf/mmdr-sft-trajectories-260209 from inline tool calling to
multi-turn format compatible with LLaMA-Factory's sharegpt + Qwen3 template.

Original format:
  system / user / assistant(all-in-one with <call_tool> and <tool_output> inline)

Target format:
  system / human / function_call / observation / function_call / observation / ... / gpt

Roles:
  - function_call  (even, assistant): contains JSON tool call
      [{"name": "tool_name", "arguments": {"query": "..."}}]
      Thinking <think>...</think> can prefix the JSON.
  - observation (odd, user): tool output text (template wraps in <tool_response>)
  - gpt (even, assistant): final answer or intermediate assistant text

This means during SFT:
  - system, human, observation turns → masked (not trained on)
  - function_call, gpt turns → trained on
"""

import json
import re
import os
from datasets import load_dataset, Dataset
from collections import Counter

# ── Tool argument key mapping ────────────────────────────────────────────────
# Each tool maps its freeform argument to a named key
TOOL_ARG_KEYS = {
    "serper_web_search": "query",
    "serper_scholar_search": "query",
    "serper_image_search": "query",
    "google_search": "query",
    "browse_webpage": "url",
    "url_context": "url",
    "code_execution": "code",
    "computer_use": "action",
}
DEFAULT_ARG_KEY = "query"

# ── Tool definitions (for the `tools` field) ─────────────────────────────────
TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "serper_web_search", "description": "Search the web for information using a text query.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "serper_scholar_search", "description": "Search academic papers and scholarly articles.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search query for academic content"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "serper_image_search", "description": "Search for images on the web.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The image search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "google_search", "description": "Search Google for information.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "browse_webpage", "description": "Browse and retrieve content from a specific URL.", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "The URL to browse"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "url_context", "description": "Get context/content from a URL.", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "The URL to get context from"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "code_execution", "description": "Execute Python code to perform calculations, generate charts, or process data.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "The Python code to execute"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "computer_use", "description": "Perform a computer action.", "parameters": {"type": "object", "properties": {"action": {"type": "string", "description": "The action to perform"}}, "required": ["action"]}}},
]

# ── Regex patterns ───────────────────────────────────────────────────────────
CALL_PATTERN = re.compile(
    r'<call_tool\s+name="([^"]+)">(.*?)</call_tool>', re.DOTALL
)
OUTPUT_PATTERN = re.compile(
    r'<tool_output>(.*?)</tool_output>', re.DOTALL
)


def parse_assistant_turn(content: str):
    """
    Parse the assistant turn content into a sequence of events:
    - ("text", text_content)     — free text / thinking
    - ("call", tool_name, args)  — tool call
    - ("output", output_content) — tool output
    sorted by position in the original string.
    """
    events = []

    for m in CALL_PATTERN.finditer(content):
        events.append((m.start(), m.end(), "call", m.group(1), m.group(2)))

    for m in OUTPUT_PATTERN.finditer(content):
        events.append((m.start(), m.end(), "output", m.group(1), None))

    events.sort(key=lambda x: x[0])

    # Now walk through and extract text segments between events
    segments = []
    pos = 0
    for start, end, etype, val1, val2 in events:
        # Text before this event
        if start > pos:
            text = content[pos:start].strip()
            if text:
                segments.append(("text", text))

        if etype == "call":
            segments.append(("call", val1, val2.strip()))
        elif etype == "output":
            segments.append(("output", val1))

        pos = end

    # Text after last event (the final answer)
    if pos < len(content):
        text = content[pos:].strip()
        if text:
            segments.append(("text", text))

    return segments


def make_function_call_content(tool_name: str, tool_args: str, thinking_prefix: str = "") -> str:
    """
    Build the function_call turn content with <tool_call> tags around JSON.
    The FunctionFormatter first checks for <tool_call> tags and extracts
    JSON from within them; everything outside becomes thinking text.
    """
    arg_key = TOOL_ARG_KEYS.get(tool_name, DEFAULT_ARG_KEY)
    call_json = [{"name": tool_name, "arguments": {arg_key: tool_args}}]
    json_str = json.dumps(call_json, ensure_ascii=False)
    tool_call_block = f"<tool_call>\n{json_str}\n</tool_call>"
    if thinking_prefix:
        tp = thinking_prefix.strip()
        # Ensure thinking is in <think> tags
        if not tp.startswith("<think>"):
            tp = f"<think>\n{tp}\n</think>\n\n"
        elif not tp.endswith("\n\n"):
            tp = tp.rstrip("\n") + "\n\n"
        return tp + tool_call_block
    return tool_call_block


def reformat_example(example: dict) -> dict:
    """
    Convert one example from inline format to multi-turn sharegpt format.
    """
    convs = example["conversations"]

    system_msg = None
    user_msg = None
    assistant_content = None

    for msg in convs:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            system_msg = content
        elif role == "user":
            user_msg = content
        elif role == "assistant":
            assistant_content = content

    if assistant_content is None:
        return None

    # Parse the assistant turn
    segments = parse_assistant_turn(assistant_content)

    # Build multi-turn conversation
    new_convs = []
    if system_msg:
        new_convs.append({"from": "system", "value": system_msg})
    new_convs.append({"from": "human", "value": user_msg or ""})

    # Build turns: accumulate everything between calls into observation turns.
    # Only a new "call" starts a new function_call turn; text between outputs
    # is included in the observation.
    pending_text = ""  # text to prefix the NEXT function_call (thinking)
    pending_obs_parts = []  # parts of the current observation turn
    in_observation_phase = False  # True after the first output following a call

    def flush_observation():
        """Merge accumulated observation parts into a single observation turn."""
        nonlocal pending_obs_parts, in_observation_phase
        if pending_obs_parts:
            merged = "\n".join(pending_obs_parts)
            new_convs.append({"from": "observation", "value": merged})
            pending_obs_parts = []
        in_observation_phase = False

    for seg in segments:
        if seg[0] == "call":
            # Flush pending observation (from previous call's outputs)
            flush_observation()
            tool_name = seg[1]
            tool_args = seg[2]
            fc_content = make_function_call_content(tool_name, tool_args, pending_text)
            new_convs.append({"from": "function_call", "value": fc_content})
            pending_text = ""

        elif seg[0] == "output":
            in_observation_phase = True
            pending_obs_parts.append(seg[1])

        elif seg[0] == "text":
            if in_observation_phase:
                # Text between outputs — include in the observation
                pending_obs_parts.append(seg[1])
            else:
                # Text before a call — accumulate as thinking prefix
                pending_text = (pending_text + "\n" + seg[1]).strip() if pending_text else seg[1]

    # Flush remaining observation
    flush_observation()

    # If there's remaining text (final answer, after all tool calls)
    if pending_text:
        new_convs.append({"from": "gpt", "value": pending_text})

    # Ensure the conversation ends with a response (gpt/function_call)
    non_system = [m for m in new_convs if m["from"] != "system"]
    if non_system and non_system[-1]["from"] in ("observation", "human"):
        # Add empty assistant turn so the last turn is a response
        new_convs.append({"from": "gpt", "value": ""})
        non_system = [m for m in new_convs if m["from"] != "system"]

    # Validate alternation per LLaMA-Factory convention:
    # even indices (0, 2, 4, ...): user/observation (prompt side)
    # odd indices (1, 3, 5, ...): assistant/function_call/gpt (response side)
    # Total must be even (pairs of prompt-response)
    valid = True
    prompt_roles = {"human", "observation"}
    response_roles = {"gpt", "function_call"}
    for i, msg in enumerate(non_system):
        expected = prompt_roles if i % 2 == 0 else response_roles
        if msg["from"] not in expected:
            valid = False
            break

    if len(non_system) % 2 != 0:
        valid = False

    if not valid:
        # Fallback: if alternation is broken, try a simpler split
        # Use gpt/human roles instead
        new_convs = []
        if system_msg:
            new_convs.append({"from": "system", "value": system_msg})
        new_convs.append({"from": "human", "value": user_msg or ""})

        pending_text = ""
        for seg in segments:
            if seg[0] == "text":
                pending_text = (pending_text + "\n" + seg[1]).strip() if pending_text else seg[1]
            elif seg[0] == "call":
                tool_name = seg[1]
                tool_args = seg[2]
                call_text = f'<call_tool name="{tool_name}">{tool_args}</call_tool>'
                gpt_content = (pending_text + "\n" + call_text).strip() if pending_text else call_text
                new_convs.append({"from": "gpt", "value": gpt_content})
                pending_text = ""
            elif seg[0] == "output":
                new_convs.append({"from": "human", "value": f"<tool_output>{seg[1]}</tool_output>"})

        if pending_text:
            new_convs.append({"from": "gpt", "value": pending_text})

    # Build tool definitions from the tools actually used in this example
    used_tools = set()
    for seg in segments:
        if seg[0] == "call":
            used_tools.add(seg[1])
    tools = [t for t in TOOL_DEFINITIONS if t["function"]["name"] in used_tools]

    result = {
        "id": example.get("id", ""),
        "conversations": new_convs,
        "tools": json.dumps(tools, ensure_ascii=False) if tools else "",
    }
    return result


def main():
    print("Loading dataset: mmdra-hf/mmdr-sft-trajectories-260209")
    ds = load_dataset("mmdra-hf/mmdr-sft-trajectories-260209", split="train")
    print(f"Loaded {len(ds)} examples")

    reformatted = []
    role_counter = Counter()
    n_skipped = 0
    n_fallback = 0

    for i in range(len(ds)):
        result = reformat_example(ds[i])
        if result is None:
            n_skipped += 1
            continue

        # Check if this used the fallback path
        roles_used = set(m["from"] for m in result["conversations"])
        if "function_call" not in roles_used and "observation" not in roles_used:
            n_fallback += 1

        for msg in result["conversations"]:
            role_counter[msg["from"]] += 1

        reformatted.append(result)

    print(f"\nReformatted {len(reformatted)} examples ({n_skipped} skipped, {n_fallback} used fallback)")
    print(f"\nRole distribution:")
    for role, cnt in role_counter.most_common():
        print(f"  {role:20s}  {cnt}")

    # Show a sample
    print("\n" + "=" * 80)
    print("Sample reformatted example (first with tool calls):")
    print("=" * 80)
    for ex in reformatted[:1]:
        for j, msg in enumerate(ex["conversations"][:12]):
            preview = msg["value"][:200]
            if len(msg["value"]) > 200:
                preview += f"... [{len(msg['value'])} chars]"
            print(f"  [{j}] from={msg['from']:20s} | {preview}")
        n_turns = len(ex["conversations"])
        if n_turns > 12:
            print(f"  ... ({n_turns} turns total)")
        if ex["tools"]:
            print(f"  tools: {ex['tools'][:200]}...")

    # Save as JSONL
    output_dir = "/checkpoint/comem/rulin/dr-tulu/mm-dr/data"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "mmdr-sft-trajectories-260209-multiturn.json")

    with open(output_path, "w") as f:
        json.dump(reformatted, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {output_path}")
    print(f"Total examples: {len(reformatted)}")


if __name__ == "__main__":
    main()

