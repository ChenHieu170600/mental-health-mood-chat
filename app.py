# app.py

import streamlit as st

from chat import call_openrouter_chat, DEFAULT_CHAT_MODEL
from mental_prediction import predict_mood, sample_cases

# ------------------------------
# 1. Page config
# ------------------------------
st.set_page_config(
    page_title="Mental Chat + Mood Detection",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Mental Health Chat + Mood Detection")
st.caption(
    "Chat with an AI assistant via OpenRouter, while a QLoRA model estimates your mood "
    "based on each message. (Demo – not a clinical tool.)"
)

# ------------------------------
# 2. Sidebar: settings
# ------------------------------
with st.sidebar:
    st.header("⚙️ Chat Settings")

    selected_model = st.text_input(
        "OpenRouter model",
        value=DEFAULT_CHAT_MODEL,
        help="Any model available on OpenRouter, e.g. `openai/gpt-4o-mini`, `google/gemma-3-27b-it:free`",
    )

    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.05)
    max_tokens = st.slider("Max tokens", 64, 2048, 512, 64)

    system_prompt = st.text_area(
        "System prompt",
        value=(
            "Bạn là một trợ lý AI thân thiện, giao tiếp nhẹ nhàng, không phán xét. "
            "Ưu tiên trả lời bằng tiếng Việt trừ khi người dùng rõ ràng muốn tiếng Anh."
        ),
        height=140,
    )

    st.markdown("---")
    st.markdown(
        "**Lưu ý:** Phần *Mood Detection* dùng model QLoRA nội bộ, "
        "chỉ mang tính chất demo / nghiên cứu, không phải chẩn đoán y khoa."
    )

# ------------------------------
# 3. Session state for chat
# ------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []  # list of {"role": "user"/"assistant", "content": str}

# Layout: left = chat, right = mood panel (latest message)
col_chat, col_mood = st.columns([2, 1])

# ------------------------------
# 4. Chat history (left)
# ------------------------------
with col_chat:
    # 1) Show chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    st.markdown("### 🎯 Ví dụ nhanh")
    selected_example = None

    # 2) Render buttons for sample cases
    for idx, (label, txt) in enumerate(sample_cases):
        if st.button(label, key=f"example_{idx}"):
            selected_example = txt

    # 3) If user clicked a sample, treat it as the message
    if selected_example is not None:
        user_input = selected_example
    else:
        # Fallback: normal chat input
        user_input = st.chat_input("Nhập tin nhắn của bạn...")


# ------------------------------
# 5. Helper to render mood card (right)
# ------------------------------
def render_mood_card(parsed):
    if not isinstance(parsed, dict):
        st.write("Không trích xuất được JSON mood hợp lệ.")
        st.code(str(parsed))
        return

    condition = str(parsed.get("condition", "")).strip()
    severity = parsed.get("severity_score", 0)

    try:
        severity = int(severity)
    except Exception:
        severity = 0
    severity = max(0, min(severity, 5))

    cond_lower = condition.lower()
    emoji_map = {
        "depression": "😔",
        "stress": "⚡",
        "anxiety": "😰",
        "none": "🙂",
    }
    emoji = emoji_map.get(cond_lower, "🧠")
    condition_display = condition.capitalize() if condition else "Unknown"

    severity_labels = {
        0: "0 – Không có / rất nhẹ",
        1: "1 – Nhẹ, nên để ý",
        2: "2 – Vừa, nên chủ động chăm sóc",
        3: "3 – Nặng, nên cân nhắc tìm hỗ trợ chuyên gia",
        4: "4 – Rất nặng, cần hỗ trợ chuyên sâu",
        5: "5 – Cực kỳ nghiêm trọng, nên tìm trợ giúp khẩn cấp",
    }
    severity_text = severity_labels.get(severity, "")

    severity_percent = int((severity / 5) * 100) if severity > 0 else 0

    st.markdown(
        f"""
<div style="
    padding: 1.1rem 1.25rem;
    border-radius: 0.9rem;
    border: 1px solid #e5e7eb;
    background: linear-gradient(135deg, #f9fafb, #eef2ff);
    margin-bottom: 0.75rem;
">
  <div style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: #6b7280;">
    Predicted mood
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


# ------------------------------
# 6. When user sends a new message
# ------------------------------
if user_input:
    # Add user message to history (chat pane)
    st.session_state["messages"].append({"role": "user", "content": user_input})

    # Show user bubble immediately
    with col_chat:
        with st.chat_message("user"):
            st.markdown(user_input)

    # Build messages for OpenRouter
    api_messages = [{"role": "system", "content": system_prompt}] + st.session_state["messages"]

    # Call OpenRouter for chat response
    with col_chat:
        with st.chat_message("assistant"):
            with st.spinner("Đang trả lời từ OpenRouter..."):
                try:
                    assistant_text = call_openrouter_chat(
                        api_messages,
                        model=selected_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except Exception as e:
                    assistant_text = f"❌ Error calling OpenRouter: `{e}`"

            st.markdown(assistant_text)

    # Save assistant message to history
    st.session_state["messages"].append(
        {"role": "assistant", "content": assistant_text}
    )

    # Mood prediction for *this* user message
    with col_mood:
        st.subheader("🧩 Mood Detection (latest message)")
        with st.spinner("Đang phân tích mood bằng QLoRA…"):
            parsed_mood, raw_mood = predict_mood(user_input)

        render_mood_card(parsed_mood)
        with st.expander("🔧 JSON mood output"):
            st.json(parsed_mood if isinstance(parsed_mood, dict) else {"raw": str(parsed_mood)})
        with st.expander("🔍 Raw model output"):
            st.code(raw_mood)
else:
    # If no new message, still show last mood (if you want)
    with col_mood:
        st.subheader("🧩 Mood Detection (latest message)")
        st.info("Gửi một tin nhắn mới để mô hình dự đoán mood của bạn.")
        

st.markdown(
    """
---
**Disclaimer:**  
Ứng dụng này chỉ dành cho mục đích demo / nghiên cứu, **không** thay thế được chẩn đoán, điều trị hoặc tư vấn từ bác sĩ, nhà tâm lý hoặc các chuyên gia sức khỏe tâm thần.  
Nếu bạn đang trong khủng hoảng hoặc có ý nghĩ tự làm hại bản thân, hãy tìm trợ giúp khẩn cấp tại địa phương.
"""
)
