import re
import json
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ------------------------------
# 1. Streamlit page config
# ------------------------------
st.set_page_config(
    page_title="Mental Health QLoRA Demo",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 Mental Health Assessment – QLoRA Demo")
st.write(
    "This demo uses a QLoRA-finetuned **Qwen3-1.7B** model to predict "
    "**condition** and **severity_score** from a short Vietnamese or English text."
)

# ------------------------------
# 2. JSON extraction helper
# ------------------------------
def extract_condition_json(response: str):
    """
    Tries to robustly extract the JSON-like result from the model's response.
    Handles:
      - <think>...</think> blocks
      - Proper { ... } JSON
      - Bare `"condition": "...", "severity_score": N` without braces.
    """
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    json_match = re.search(r"\{[^{}]*\}", response, flags=re.DOTALL)
    if json_match:
        candidate = json_match.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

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

    return response


# ------------------------------
# 3. Load model + tokenizer
# ------------------------------
@st.cache_resource(show_spinner="Loading QLoRA model from Hugging Face…")
def load_model_and_tokenizer():
    base_model_name = "unsloth/qwen3-1.7b"
    adapter_repo = "TRanHieu009/mental-health-qwen3-1.7b-qlora"

    tokenizer = AutoTokenizer.from_pretrained(
        adapter_repo,
        use_fast=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(model, adapter_repo)
    model.eval()

    return model, tokenizer


# ------------------------------
# 4. Prediction function
# ------------------------------
def predict(model, tokenizer, user_text, max_new_tokens: int = 128, temperature: float = 0.5):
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

    # Deterministic generation (no sampling) by default.
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return extract_condition_json(response_text), response_text


# ------------------------------
# 5. Streamlit UI
# ------------------------------
default_example = (
    "Gần đây mình thường xuyên mất ngủ, cảm thấy kiệt sức và không còn hứng thú "
    "với công việc như trước. Mình hay tự trách bản thân và thấy mọi thứ vô vọng."
)
if "user_input" not in st.session_state:
    st.session_state["user_input"] = default_example

user_input = st.text_area(
    "Nhập đoạn mô tả cảm xúc / trạng thái tâm lý của bạn:",
    key="user_input",
    height=150,
)

col_left, col_right = st.columns([1, 1])


# Six sample cases covering severity 0 -> 5. Labels follow the format:
# "<Condition> - mức độ ví dụ <severity>"
sample_cases = [
    (
        "No issues - mức độ ví dụ 0",
        "Tôi cảm thấy bình thường, ngủ ngon, ăn uống ổn và không lo lắng gì.",
    ),
    (
        "Mild - mức độ ví dụ 1",
        "Gần đây tôi hơi buồn và mất hứng với vài việc, nhưng vẫn sinh hoạt bình thường.",
    ),
    (
        "Moderate - mức độ ví dụ 2",
        "I often feel low and tired; I have trouble concentrating at work some days.",
    ),
    (
        "Anxiety - mức độ ví dụ 3",
        "Tôi hay lo lắng, tim đập nhanh, khó ngủ và thường xuyên căng thẳng trong nhiều tuần.",
    ),
    (
        "Stress - mức độ ví dụ 4",
        "Work pressure is overwhelming; I have trouble functioning and feel hopeless frequently.",
    ),
    (
        "Depression - mức độ ví dụ 5",
        "Gần đây tôi cảm thấy tuyệt vọng, nghĩ đến việc tự làm hại bản thân, không thể ăn hoặc ngủ. Tôi không thể làm được việc hàng ngày.",
    ),
]

def set_example(text: str):
    st.session_state["user_input"] = text

with col_left:
    st.write("Chọn ví dụ nhanh:")
    for label, txt in sample_cases:
        st.button(label, on_click=set_example, args=(txt,))

with col_right:
    run_btn = st.button("🔍 Analyze", type="primary")

# ------------------------------
# 6. Analyze + nicer result layout
# ------------------------------
if run_btn:
    if not user_input.strip():
        st.warning("Vui lòng nhập nội dung trước khi phân tích.")
    else:
        model, tokenizer = load_model_and_tokenizer()
        with st.spinner("Đang phân tích bằng mô hình QLoRA…"):
            parsed, raw = predict(model, tokenizer, user_input.strip(), temperature=0.5)

        st.subheader("📌 Kết quả dự đoán")

        # If we got a dict JSON, render a nicer card
        if isinstance(parsed, dict):
            condition = str(parsed.get("condition", "")).strip()
            severity = parsed.get("severity_score", 0)

            # Basic sanitization / defaulting
            try:
                severity = int(severity)
            except Exception:
                severity = 0
            severity = max(0, min(severity, 5))

            # Display-friendly condition & emoji
            cond_lower = condition.lower()
            emoji_map = {
                "depression": "😔",
                "stress": "⚡",
                "anxiety": "😰",
                "none": "🙂",
            }
            emoji = emoji_map.get(cond_lower, "🧠")
            condition_display = condition.capitalize() if condition else "Unknown"

            # Severity text
            severity_labels = {
                0: "0 – Không có / rất nhẹ",
                1: "1 – Nhẹ, nên để ý",
                2: "2 – Vừa, nên chủ động chăm sóc",
                3: "3 – Nặng, nên cân nhắc tìm hỗ trợ chuyên gia",
                4: "4 – Rất nặng, cần hỗ trợ chuyên sâu",
                5: "5 – Cực kỳ nghiêm trọng, nên tìm trợ giúp khẩn cấp",
            }


            severity_text = severity_labels.get(severity, "")

            # Map 0–3 → 0–100 for bar width
            severity_percent = int((severity / 5) * 100) if severity > 0 else 0

            # Nice card layout
            st.markdown(
                f"""
<div style="
    padding: 1.1rem 1.25rem;
    border-radius: 0.9rem;
    border: 1px solid #e5e7eb;
    background: linear-gradient(135deg, #f9fafb, #eef2ff);
">
  <div style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: #6b7280;">
    Predicted condition
  </div>
  <div style="display:flex; align-items:center; gap:0.5rem; margin-top:0.25rem;">
    <div style="font-size: 1.6rem;">{emoji}</div>
    <div style="font-size: 1.4rem; font-weight: 700; color:#111827;">
      {condition_display}
    </div>
  </div>

  <div style="margin-top: 1rem; font-size: 0.9rem; color:#6b7280;">
    Severity
  </div>
  <div style="font-size: 1rem; font-weight: 600; color:#111827;">
    {severity}/5 · {severity_text}
  </div>

  <div style="
      margin-top: 0.45rem;
      width: 100%;
      height: 8px;
      border-radius: 999px;
      background: #e5e7eb;
      overflow: hidden;
  ">
    <div style="
        width: {severity_percent}%;
        height: 100%;
        background: #6366f1;
        border-radius: 999px;
        transition: width 0.3s ease-out;
    "></div>
  </div>
</div>
                """,
                unsafe_allow_html=True,
            )

            # Keep JSON + raw available for debugging / dev
            with st.expander("🔧 JSON output"):
                st.json(parsed)

        else:
            # If we couldn't parse JSON, just show whatever we got
            st.write("Không trích xuất được JSON, hiển thị raw output:")
            st.code(str(parsed))

        with st.expander("🔍 Raw model output"):
            st.code(raw)


st.markdown(
    """
---
**Lưu ý (disclaimer):**  
Mô hình này chỉ mang tính chất tham khảo kỹ thuật, **không** thay thế được chẩn đoán hay tư vấn từ chuyên gia tâm lý / bác sĩ.
Nếu bạn đang gặp khủng hoảng, hãy tìm sự trợ giúp từ chuyên gia hoặc dịch vụ hỗ trợ khẩn cấp tại địa phương.
"""
)
