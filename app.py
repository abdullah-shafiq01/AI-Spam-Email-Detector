from pathlib import Path
import joblib
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='AI Spam Email Detector', page_icon='📧')
st.title('AI Spam Email Detector')
st.write('Enter an email message to classify it as spam or normal (ham).')
model_path = BASE / 'spam_model.joblib'
if not model_path.exists():
    st.error('Model not found. Run python train.py in the project folder first.')
    st.stop()
model = joblib.load(model_path)
message = st.text_area('Email message', height=180, placeholder='Type or paste an email here...')
if st.button('Detect Spam'):
    if not message.strip():
        st.warning('Please enter an email message first.')
    else:
        result = model.predict([message])[0]
        if result == 'spam':
            st.error('Prediction: SPAM')
        else:
            st.success('Prediction: NORMAL EMAIL (HAM)')
        st.caption('This is a classroom model, not a reliable security filter.')
