# mental_prediction.py

import re
import json
from functools import lru_cache

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_NAME = "unsloth/qwen3-1.7b"
ADAPTER_REPO = "TRanHieu009/mental-health-qwen3-1.7b-qlora"

sample_cases = [
    (
        "Không vấn đề – mức độ ví dụ 0",
        "Tôi cảm thấy bình thường, ngủ ngon, ăn uống ổn và không lo lắng gì.",
    ),
    (
        "Nhẹ – mức độ ví dụ 1",
        "Gần đây tôi hơi buồn và mất hứng với một vài việc, nhưng vẫn sinh hoạt và làm việc bình thường.",
    ),
    (
        "Trung bình – mức độ ví dụ 2",
        "Tôi thường cảm thấy xuống tinh thần và mệt mỏi; một số ngày tôi rất khó tập trung vào công việc.",
    ),
    (
        "Lo âu – mức độ ví dụ 3",
        "Tôi hay lo lắng, tim đập nhanh, khó ngủ và thường xuyên căng thẳng trong nhiều tuần.",
    ),
    (
        "Căng thẳng – mức độ ví dụ 4",
        "Áp lực công việc khiến tôi choáng ngợp; tôi khó làm việc bình thường và thường xuyên cảm thấy tuyệt vọng.",
    ),
    (
        "Trầm cảm – mức độ ví dụ 5",
        "Gần đây tôi cảm thấy tuyệt vọng, nghĩ đến việc tự làm hại bản thân, không thể ăn hoặc ngủ và không thể làm được việc hằng ngày.",
    ),
]


def extract_condition_json(response: str):
    """
    Tries to robustly extract the JSON-like result from the model's response.
    Handles:
      - <think>...</think> blocks
      - Proper { ... } JSON
      - Bare `"condition": "...", "severity_score": N` without braces.
    """
    # Remove <think>...</think> blocks
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    # Try to find a proper JSON object `{ ... }`
    json_match = re.search(r"\{[^{}]*\}", response, flags=re.DOTALL)
    if json_match:
        candidate = json_match.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Fallback: `"condition": "...", "severity_score": 3` without braces
    pair_match = re.search(
        r'"condition"\s*:\s*"([^"]+)"\s*,\s*"severity_score"\s*:\s*([0-9]+)',
        response,
        flags=re.DOTALL,
    )
    if pair_match:
        condition = pair_match.group(1).strip()
        severity = int(pair_match.group(2))
        return {
            "condition": condition,
            "severity_score": severity,
        }

    # If nothing works, just return the raw response text
    return response


@lru_cache(maxsize=1)
def load_model_and_tokenizer():
    """
    Load base Qwen3 model + QLoRA adapter.
    Cached with lru_cache so it loads only once per process.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_REPO,
        use_fast=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(model, ADAPTER_REPO)
    model.eval()

    return model, tokenizer


def predict_mood(user_text: str, max_new_tokens: int = 128):
    """
    Run mental-health condition + severity prediction using the trained QLoRA adapter.
    Returns (parsed_json_or_raw, raw_text).
    severity_score is expected in [0, 5].
    """
    model, tokenizer = load_model_and_tokenizer()

    system_prompt = (
        "You are a specialized mental-health assessment assistant. "
        "Your task is to analyze a short user text describing their emotional, cognitive, "
        "or behavioral state. You must identify the most likely mental-health condition "
        "expressed and estimate the severity of that condition.\n\n"
        "Return the result strictly in the following JSON format:\n"
        '{"condition": "<condition_name>", "severity_score": <integer_0_to_5>}\n\n'
        "- condition = the primary mental-health condition expressed.\n"
        "- severity_score = integer from 0 (none) to 5 (very severe).\n\n"
        "Do not provide explanations. Output only the JSON object."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]

    # Qwen3 chat formatting
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )

    # Slice out only the generated continuation
    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    parsed = extract_condition_json(response_text)
    return parsed, response_text
