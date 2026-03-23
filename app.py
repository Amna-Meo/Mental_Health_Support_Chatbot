"""
Streamlit web interface for the mental health support chatbot.
"""
import streamlit as st
from model_utils import load_chatbot
import os


# Page configuration
st.set_page_config(
    page_title="Mental Health Support Chatbot",
    page_icon="💙",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stTextInput > div > div > input {
        background-color: white;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
    }
    .bot-message {
        background-color: #f3e5f5;
        border-left: 5px solid #9c27b0;
    }
    .disclaimer {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ffc107;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path):
    """Load the chatbot model (cached)."""
    return load_chatbot(model_path)


def main():
    """Main Streamlit app."""
    st.title("💙 Mental Health Support Chatbot")
    st.markdown("---")

    # Disclaimer
    st.markdown("""
        <div class="disclaimer">
            <strong>⚠️ Important Disclaimer:</strong><br>
            This chatbot is for emotional support and is not a substitute for professional mental health care.
            If you're experiencing a crisis, please contact a mental health professional or crisis helpline immediately.
        </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        model_path = st.text_input(
            "Model Path",
            value="./mental_health_chatbot",
            help="Path to the fine-tuned model directory"
        )

        st.subheader("Generation Parameters")
        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Higher values make responses more creative"
        )

        max_length = st.slider(
            "Max Response Length",
            min_value=50,
            max_value=300,
            value=150,
            step=10
        )

        top_p = st.slider(
            "Top P",
            min_value=0.1,
            max_value=1.0,
            value=0.9,
            step=0.05,
            help="Nucleus sampling parameter"
        )

        if st.button("Clear Conversation"):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.markdown("""
            ### Crisis Resources
            - **National Suicide Prevention Lifeline**: 988
            - **Crisis Text Line**: Text HOME to 741741
            - **International Association for Suicide Prevention**: [www.iasp.info](https://www.iasp.info)
        """)

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "chatbot" not in st.session_state:
        try:
            with st.spinner("Loading chatbot model..."):
                st.session_state.chatbot = load_model(model_path)
            st.success("Chatbot loaded successfully!")
        except Exception as e:
            st.error(f"Error loading chatbot: {e}")
            st.info("Make sure you've trained the model first by running: `python train.py`")
            st.stop()

    # Display chat history
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong><br>
                    {message["content"]}
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="chat-message bot-message">
                    <strong>Supporter:</strong><br>
                    {message["content"]}
                </div>
            """, unsafe_allow_html=True)

    # Chat input
    user_input = st.chat_input("Share what's on your mind...")

    if user_input:
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # Generate response
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.chatbot.generate_response(
                    user_input,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p
                )

                # Add bot response to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

                st.rerun()

            except Exception as e:
                st.error(f"Error generating response: {e}")


if __name__ == "__main__":
    main()
