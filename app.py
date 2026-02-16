import streamlit as st
import torch
import config
from src.model import GPTLanguageModel
from src.dataset import load_data, get_tokenizer

st.set_page_config(page_title="Bard-Mini SLM", page_icon="🎭")

st.title("🎭 Project Bard-Mini")
st.markdown("""
This is a Small Language Model (SLM) trained on Tiny Shakespeare.
It uses a decoder-only Transformer architecture.
""")

@st.cache_resource
def load_model_and_tokenizer():
    text = load_data()
    encode, decode, vocab_size, stoi, itos = get_tokenizer(text)

    model = GPTLanguageModel(vocab_size)
    try:
        model.load_state_dict(torch.load(config.best_model_path, map_location=torch.device('cpu')))
    except FileNotFoundError:
        pass

    model.eval()
    return model, encode, decode

model, encode, decode = load_model_and_tokenizer()

# Sidebar for configuration
st.sidebar.header("Generation Settings")
max_tokens = st.sidebar.slider("Max New Tokens", 50, 1000, 200)
temperature = st.sidebar.slider("Temperature", 0.1, 2.0, 1.0)

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Enter a prompt (e.g., 'ROMEO:')"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Generating..."):
            # Encode prompt
            start_ids = encode(prompt)
            x = torch.tensor(start_ids, dtype=torch.long)[None, ...] # (1, T)

            # Generate (simple sampling from model)
            y = model.generate(x, max_new_tokens=max_tokens, temperature=temperature)
            completion = decode(y[0].tolist())

            # Display completion
            st.markdown(completion)

    st.session_state.messages.append({"role": "assistant", "content": completion})
