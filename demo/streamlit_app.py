"""Streamlit demo for microGPT: type a prompt, get Shakespeare-style text."""
from pathlib import Path

import streamlit as st

from numpy_gpt import NumpyGPT

st.set_page_config(page_title="microGPT", page_icon="🎭")


@st.cache_resource
def load_model():
    return NumpyGPT(Path(__file__).parent / "wide.npz")


model = load_model()

st.title("🎭 microGPT")
st.write(
    f"A character-level GPT built from scratch in PyTorch: {model.n_params / 1e6:.1f}M parameters, "
    f"{model.n_layer} layers, {model.n_head} heads, {model.n_embd}-dim, trained on Tiny Shakespeare. "
    "It learned the shape of a play, but the sentences won't make sense."
)
st.caption("Code and training results: github.com/kavyajain31/microGPT")

prompt = st.text_area("Prompt", value="ROMEO:", height=80)
c1, c2, c3 = st.columns(3)
n_tokens = c1.slider("Characters", 50, 500, 300, step=50)
temperature = c2.slider("Temperature", 0.3, 1.5, 0.8, step=0.05, help="Lower is safer, higher is wilder")
seed = c3.number_input("Seed (-1 = random)", value=-1, step=1)

if st.button("Generate", type="primary"):
    with st.spinner("Writing..."):
        st.session_state["out"] = model.generate(
            prompt, n_tokens, temperature, None if seed < 0 else int(seed)
        )

if "out" in st.session_state:
    st.text_area("Generated text", value=st.session_state["out"], height=420)
