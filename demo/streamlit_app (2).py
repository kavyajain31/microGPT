"""Chat with a Shakespeare character, powered by microGPT (a small GPT trained from scratch)."""
from pathlib import Path

import streamlit as st

from numpy_gpt import NumpyGPT

st.set_page_config(page_title="microGPT", page_icon="🎭")

CHARACTERS = ["ROMEO", "JULIET", "GLOUCESTER", "LADY CAPULET", "MENENIUS", "FIRST CITIZEN"]
USER_NAME = "YOU"
MAX_REPLY_CHARS = 350


@st.cache_resource
def load_model():
    return NumpyGPT(Path(__file__).parent / "wide.npz")


model = load_model()


def build_prompt(messages, character):
    """Write the conversation as a play script, ending with the character's cue to speak."""
    script = "".join(f"{USER_NAME if m['role'] == 'user' else character}:\n{m['content']}\n\n" for m in messages)
    return script + f"{character}:\n"


def reply_stream(prompt, temperature):
    """Stream one speech: stop at the blank line that ends a speech in the training data."""
    text = ""
    for ch in model.stream(prompt, MAX_REPLY_CHARS, temperature):
        text += ch
        if text.endswith("\n\n") and len(text.strip()) >= 20:
            return
        yield ch


# ---- sidebar ----
with st.sidebar:
    st.header("🎭 microGPT")
    character = st.selectbox("Talk to", CHARACTERS)
    temperature = st.slider("Temperature", 0.3, 1.5, 0.8, step=0.05, help="Lower is safer, higher is wilder")
    if st.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()
    st.caption(
        f"A {model.n_params / 1e6:.1f}M-parameter GPT built from scratch in PyTorch and trained on "
        "Tiny Shakespeare, one character at a time. It is **not** an assistant: it can't answer questions, "
        "it writes what a character in a play might say next, and it only remembers the last ~128 characters."
    )
    st.caption("Code: github.com/kavyajain31/microGPT")

# ---- chat ----
st.title("Chat with a Shakespeare character")
messages = st.session_state.setdefault("messages", [])

# read the input first, so the history below already includes the new message
user_text = st.chat_input(f"Message {character.title()}...")
if user_text:
    messages.append({"role": "user", "content": user_text})

if not messages:
    st.info(f"Say something to **{character.title()}** below. Try: *Good morrow, who goes there?*")

for m in messages:
    with st.chat_message("user" if m["role"] == "user" else "assistant", avatar=None if m["role"] == "user" else "🎭"):
        st.markdown(m["content"])

if user_text:
    with st.chat_message("assistant", avatar="🎭"):
        reply = st.write_stream(reply_stream(build_prompt(messages, character), temperature))
    messages.append({"role": "assistant", "content": reply.strip()})
