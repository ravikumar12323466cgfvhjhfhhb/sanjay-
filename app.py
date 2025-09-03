import streamlit as st
from ibm_watson import AssistantV2
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from transformers import pipeline

# --- IBM Watson Assistant Setup ---
ibm_api_key = "YOUR_IBM_WATSON_API_KEY"
ibm_url = "YOUR_IBM_WATSON_URL"
assistant_id = "YOUR_IBM_ASSISTANT_ID"

authenticator = IAMAuthenticator(ibm_api_key)
assistant = AssistantV2(
    version='2023-08-01',
    authenticator=authenticator
)
assistant.set_service_url(ibm_url)

# Start session with IBM Watson Assistant
session_response = assistant.create_session(assistant_id=assistant_id).get_result()
session_id = session_response['session_id']

# --- HuggingFace Pipeline for text generation ---
generator = pipeline('text-generation', model='gpt2')  # Or any model you want

# --- Streamlit UI ---
st.title("Personal Finance Chatbot")

# User profile selection
user_type = st.selectbox("I am a:", ["Student", "Professional"])

if 'conversation' not in st.session_state:
    st.session_state.conversation = []

def get_ibm_watson_response(message):
    response = assistant.message(
        assistant_id=assistant_id,
        session_id=session_id,
        input={
            'message_type': 'text',
            'text': message
        }
    ).get_result()
    # Extract the response text
    watson_texts = []
    for res in response['output']['generic']:
        if res['response_type'] == 'text':
            watson_texts.append(res['text'])
    return " ".join(watson_texts)

def generate_text_with_hf(prompt):
    results = generator(prompt, max_length=100, num_return_sequences=1)
    return results[0]['generated_text']

def adapt_tone(text, user_type):
    # Simple tone adaptation example
    if user_type == "Student":
        return text + " 😊 Remember, saving early can make a huge difference!"
    else:
        return text + " 💼 Let me know if you want investment tips."

user_input = st.text_input("Ask your financial question:")

if st.button("Send") and user_input:
    st.session_state.conversation.append(("User", user_input))
    
    # Get Watson NLP analysis
    watson_reply = get_ibm_watson_response(user_input)
    
    # Generate further response / budget summary / suggestions using HuggingFace model
    combined_prompt = f"User is a {user_type}. Financial query: {user_input}. Watson says: {watson_reply}. Provide clear advice:"
    hf_reply = generate_text_with_hf(combined_prompt)
    
    final_reply = adapt_tone(hf_reply, user_type)
    
    st.session_state.conversation.append(("Bot", final_reply))
    
for speaker, msg in st.session_state.conversation:
    if speaker == "User":
        st.markdown(f"**You:** {msg}")
    else:
        st.markdown(f"**Bot:** {msg}")




