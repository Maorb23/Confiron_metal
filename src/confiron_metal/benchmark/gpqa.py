"""Explicit GPQA answer instructions for frozen workloads."""

import copy

LEGACY_ANSWER_INSTRUCTION = "End with Final answer: <A, B, C, or D>."
DEFAULT_ANSWER_INSTRUCTION = (
    "Choose the single best answer.\n"
    "Respond with exactly one line: Final answer: <LETTER>\n"
    "Replace LETTER with A, B, C, or D.\n"
    "Do not include explanations, calculations, or repeat the question."
)


def replace_answer_instruction(messages, instruction, previous=LEGACY_ANSWER_INSTRUCTION):
    """Replace only the known final instruction, leaving questions/choices unchanged."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("GPQA answer instruction must be nonempty text")
    if not isinstance(previous, str) or not previous.strip():
        raise ValueError("Previous GPQA answer instruction must be nonempty text")
    result = copy.deepcopy(messages)
    if not result or result[-1].get("role") != "user":
        raise ValueError("GPQA messages must end with a user question")
    suffix = "\n" + previous.strip()
    content = result[-1]["content"].rstrip()
    if not content.endswith(suffix):
        raise ValueError("GPQA prompt does not end with its recorded answer instruction")
    result[-1]["content"] = content[:-len(suffix)] + "\n" + instruction.strip()
    return result


def rewrite_gpqa_rows(rows, config, instruction):
    """Create new rows with locally recounted prompt lengths; never edit source files."""
    from transformers import AutoTokenizer

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("GPQA_ANSWER_INSTRUCTION must be nonempty text or None")
    previous = config.get("gpqa_answer_instruction", LEGACY_ANSWER_INSTRUCTION)
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"], local_files_only=True, trust_remote_code=False,
    )
    output = []
    for source in rows:
        if source.get("task") != "gpqa_diamond":
            raise ValueError("Answer instruction overrides require GPQA Diamond rows")
        row = copy.deepcopy(source)
        row["messages"] = replace_answer_instruction(row["messages"], instruction, previous)
        tokens = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True, return_dict=False,
            **config.get("chat_template_kwargs", {"enable_thinking": False}),
        )
        row["prompt_tokens"] = len(tokens)
        if len(tokens) + config["generation"]["max_tokens"] > config["context"]:
            raise ValueError(f"GPQA prompt {row['id']} plus output budget exceeds context; "
                             "shorten the instruction or reduce the output limit")
        output.append(row)
    return output
