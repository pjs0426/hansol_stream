"""
Gemini API 기반 챗봇 (Streamlit)

API 키 처리 우선순위:
  1) Streamlit Secrets (st.secrets["GEMINI_API_KEY"])  ← 배포 환경 권장
  2) 웹페이지 사이드바 입력                              ← Secrets가 없을 때

실행:  streamlit run app.py
"""

import streamlit as st
from google import genai
from google.genai import types

# ----------------------------------------------------------------------------
# 페이지 설정
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Gemini 챗봇", page_icon="🤖", layout="centered")

MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]


# ----------------------------------------------------------------------------
# API 키 가져오기: Secrets 우선 → 없으면 사이드바 입력
# ----------------------------------------------------------------------------
def get_api_key() -> str | None:
    # 1) Streamlit Secrets (Community Cloud의 Settings → Secrets 에 저장)
    try:
        key = st.secrets["GEMINI_API_KEY"]
        if key:
            st.sidebar.success("🔐 Secrets에 저장된 API 키를 사용합니다.")
            return key
    except (KeyError, FileNotFoundError):
        pass

    # 2) 웹페이지에서 직접 입력
    st.sidebar.info("API 키가 Secrets에 없어 직접 입력이 필요합니다.")
    key = st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        help="https://aistudio.google.com/apikey 에서 발급",
        placeholder="AIza...",
    )
    return key or None


# ----------------------------------------------------------------------------
# 사이드바
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ 설정")
api_key = get_api_key()
model = st.sidebar.selectbox("모델 선택", MODELS, index=0)
system_prompt = st.sidebar.text_area(
    "시스템 프롬프트 (선택)",
    value="당신은 친절하고 똑똑한 한국어 AI 비서입니다.",
    height=100,
)
if st.sidebar.button("🗑️ 대화 초기화", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

st.sidebar.caption("발급: https://aistudio.google.com/apikey")


# ----------------------------------------------------------------------------
# 본문
# ----------------------------------------------------------------------------
st.title("🤖 Gemini 챗봇")

if not api_key:
    st.warning("👈 왼쪽 사이드바에 Gemini API 키를 입력하면 대화를 시작할 수 있습니다.")
    st.stop()

# 클라이언트 생성 (키가 바뀌면 새로 생성)
@st.cache_resource(show_spinner=False)
def get_client(key: str):
    return genai.Client(api_key=key)

client = get_client(api_key)

# 대화 기록 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 기존 대화 렌더링
for msg in st.session_state.messages:
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["content"])


def to_gemini_history(messages: list[dict]) -> list[types.Content]:
    """세션 기록을 Gemini Content 형식으로 변환 (assistant → model)."""
    history = []
    for m in messages:
        role = "user" if m["role"] == "user" else "model"
        history.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
    return history


# 사용자 입력
if prompt := st.chat_input("메시지를 입력하세요..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            chat = client.chats.create(
                model=model,
                history=to_gemini_history(st.session_state.messages[:-1]),
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt or None,
                ),
            )

            def stream():
                for chunk in chat.send_message_stream(prompt):
                    if chunk.text:
                        yield chunk.text

            answer = st.write_stream(stream)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:  # noqa: BLE001
            st.error(f"오류가 발생했습니다: {e}")
            # 실패한 사용자 메시지는 기록에서 제거하여 다음 시도에 영향 없도록 함
            st.session_state.messages.pop()
