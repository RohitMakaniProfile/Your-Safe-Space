import os
import uuid
from datetime import datetime
from typing import Dict, Optional, List
import asyncio
import threading  # Using the standard threading library for robustness
import smtplib  # NEW: Importing smtplib directly
from email.message import EmailMessage  # NEW: Importing EmailMessage directly

import nltk
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# --- LangChain and AI Model Imports ---
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureChatOpenAI

# --- CrewAI is no longer imported ---

# --------------------------------------------------------------------------
# 1. INITIAL SETUP
# --------------------------------------------------------------------------

load_dotenv()
if not os.getenv("AZURE_OPENAI_API_KEY"):
    raise ValueError("Azure OpenAI credentials not found. Please create a .env file.")

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

app = FastAPI(title="PW Prerna Wellness Chatbot API", version="6.0.0_FINAL")
app.mount("/static", StaticFiles(directory="static"), name="static")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


# --------------------------------------------------------------------------
# 2. Pydantic Models
# --------------------------------------------------------------------------

class ChatMessage(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str


# --------------------------------------------------------------------------
# 3. KNOWLEDGE BASE & LLM SETUP
# --------------------------------------------------------------------------

def load_knowledge_base(file_path="prerna_text.txt"):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"'{file_path}' not found.")


def create_vector_store(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_text(text=text)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_texts(chunks, embedding=embeddings)


def initialize_llm():
    return AzureChatOpenAI(
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        temperature=0.7,
    )


print("Loading knowledge base and initializing AI model...")
prerna_knowledge = load_knowledge_base()
vector_db = create_vector_store(prerna_knowledge)
azure_llm = initialize_llm()
print("AI Model ready.")


def create_conversational_chain(vector_store, llm):
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key='answer')
    custom_prompt_template = """
    You are an empathetic AI assistant for PW Prerna for teenage students. Based on the chat history and context, provide a supportive response.
    NEVER give clinical advice. If a user expresses severe distress, your primary response is to guide them to the helpline.
    Context: {context}
    Chat History: {chat_history}
    Question: {question}
    Your Empathetic Response:
    """
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "chat_history", "question"])
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_db.as_retriever(),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt}
    )


# --------------------------------------------------------------------------
# 4. SESSION & INTELLIGENCE LAYERS
# --------------------------------------------------------------------------

sessions: Dict[str, ConversationalRetrievalChain] = {}


def get_or_create_session(session_id: Optional[str] = None) -> str:
    if session_id and session_id in sessions:
        return session_id
    new_session_id = str(uuid.uuid4())
    sessions[new_session_id] = create_conversational_chain(vector_db, azure_llm)
    return new_session_id


EMOTION_KEYWORDS = {'anxiety': ['anxious', 'worried', 'nervous', 'panic', 'scared'],
                    'sadness': ['sad', 'depressed', 'hopeless', 'empty', 'worthless'],
                    'anger': ['angry', 'mad', 'furious'], 'loneliness': ['alone', 'lonely', 'isolated']}
CRISIS_KEYWORDS = ['suicide', 'suicidal', 'kill myself', 'wanna die', 'want to die', 'end my life', 'end it all',
                   'don\'t want to live', 'hurt myself', 'self harm']


def detect_emotion(message: str) -> str:
    msg_lower = message.lower()
    for emotion, keywords in EMOTION_KEYWORDS.items():
        if any(keyword in msg_lower for keyword in keywords): return emotion
    return 'neutral'


def detect_crisis_by_keyword(message: str) -> bool:
    msg_lower = " " + message.lower().replace("'", "") + " "
    if any(keyword in msg_lower for keyword in CRISIS_KEYWORDS): return True
    return False


async def is_crisis_escalation(current_message: str, chat_history: List[str]) -> bool:
    if not chat_history:
        return False
    context_history = "\n".join(chat_history[-4:])
    classifier_llm = AzureChatOpenAI(
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        temperature=0.0,
    )
    prompt = f"""
    Previous conversation:
    {context_history}
    New user message: "{current_message}"
    Based on the previous conversation about self-harm or severe distress, does the new user message confirm or escalate the intent to self-harm?
    Answer only with "high" if it is a clear escalation or confirmation. Otherwise, answer "low".
    """
    try:
        response = await classifier_llm.ainvoke(prompt)
        decision = response.content.strip().lower()
        print(f"AI Crisis Classifier Decision: '{decision}'")
        return "high" in decision
    except Exception as e:
        print(f"AI Crisis Classifier Error: {e}")
        return False


# --- NEW: Email Alert Function (No AI, No CrewAI) ---
def send_alert_email(crisis_message: str, session_id: str, emotion: str):
    """
    Directly sends a crisis alert email using smtplib.
    This runs in a separate thread and uses no AI.
    """
    print("\n--- [ALERT THREAD STARTED] ---")
    sender_email = os.environ.get("EMAIL_ADDRESS")
    app_password = os.environ.get("APP_PASSWORD")
    recipient_email = os.environ.get("ALERT_RECIPIENT_EMAIL")

    if not all([sender_email, app_password, recipient_email]):
        error_msg = "Error: Gmail credentials (EMAIL_ADDRESS, APP_PASSWORD, ALERT_RECIPIENT_EMAIL) are not fully set in the .env file."
        print(f"--- [CRITICAL EMAIL FAILURE] ---\n{error_msg}\n-------------------------------\n")
        return

    try:
        # Format the email content
        subject = f"CRITICAL ALERT: Student in Distress ({emotion}) - Session {session_id}"
        body = f"""
        A high-priority crisis alert was triggered by the PW Prerna Chatbot.

        Session ID: {session_id}
        Detected Emotion: {emotion}
        Triggering Message: "{crisis_message}"
        Time: {datetime.now().isoformat()}

        Please investigate this session immediately.
        """

        msg = EmailMessage()
        msg.set_content(body)
        msg['Subject'] = subject
        msg['From'] = sender_email
        msg['To'] = recipient_email
        msg['X-Priority'] = '1'

        print(f"Connecting to Gmail SMTP to send alert to {recipient_email}...")
        server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
        server.login(sender_email, app_password)
        server.send_message(msg)
        server.quit()
        print("Alert email sent successfully.")
        print("--- [ALERT THREAD FINISHED] --- \n")

    except smtplib.SMTPAuthenticationError as e:
        error_msg = f"Gmail login failed. Please check your EMAIL_ADDRESS and ensure your APP_PASSWORD is correct and has no spaces. Error: {e}"
        print(f"\n--- [CRITICAL EMAIL FAILURE] ---\n{error_msg}\n-------------------------------\n")

    except Exception as e:
        error_msg = f"An unexpected error occurred while sending the email: {e}"
        print(f"\n--- [CRITICAL EMAIL FAILURE] ---\n{error_msg}\n-------------------------------\n")


# --------------------------------------------------------------------------
# 5. API ENDPOINTS
# --------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.1.1/css/all.min.css">
        <title>PW Prerna - Wellness Chatbot</title>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600&display=swap');
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { font-family: 'Poppins', sans-serif; background-color: #eef5ff; display: flex; justify-content: center; align-items: center; min-height: 100vh; }
            .wrapper { width: 100%; max-width: 900px; background: #fff; border-radius: 16px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1); display: flex; flex-direction: column; height: 90vh; max-height: 800px; }
            .header-banner { background: url('/static/image_d3f7a1.jpg') center center / cover; padding: 2rem; border-radius: 16px 16px 0 0; color: white; text-align: left; position: relative; }
            .header-banner::before { content: ''; position: absolute; top: 0; left: 0; right: 0; bottom: 0; background: rgba(0, 0, 0, 0.3); border-radius: 16px 16px 0 0; z-index: 1; }
            .header-content { position: relative; z-index: 2; }
            .header-banner h1 { font-size: 2rem; font-weight: 600; text-shadow: 1px 1px 5px rgba(0,0,0,0.5); }
            .header-banner p { font-size: 1rem; opacity: 0.9; text-shadow: 1px 1px 3px rgba(0,0,0,0.5); }
            .info-bar { background-color: #e0f8f0; color: #0d5a43; padding: 1rem; text-align: center; font-size: 0.9rem; font-weight: 500; }
            .box { flex: 1; padding: 20px; overflow-y: auto; background-color: #f9f9f9; display: flex; flex-direction: column; }
            .item { display: flex; max-width: 75%; margin-bottom: 15px; animation: fadeIn 0.3s ease; }
            .item .icon { background: #2D3748; color: white; width: 40px; height: 40px; text-align: center; line-height: 40px; border-radius: 50%; flex-shrink: 0; }
            .item .msg { background: #EDF2F7; color: #2D3748; border-radius: 18px; padding: 12px 18px; margin-left: 15px; }
            .item.right { align-self: flex-end; flex-direction: row-reverse; }
            .item.right .icon { background: #6B46C1; }
            .item.right .msg { background: #6B46C1; color: white; margin-left: 0; margin-right: 15px; }
            .typing-area { padding: 20px; border-top: 1px solid #e2e8f0; background: #fff; }
            .input-field { display: flex; align-items: center; gap: 10px; }
            .input-field input { flex: 1; height: 45px; border: 1px solid #ccc; border-radius: 25px; padding: 0 20px; font-size: 1rem; font-family: 'Poppins', sans-serif; outline: none; transition: border-color 0.2s; }
            .input-field input:focus { border-color: #6B46C1; }
            .input-field button { width: 45px; height: 45px; border: none; background: #6B46C1; color: white; border-radius: 50%; font-size: 1.2rem; cursor: pointer; transition: background-color 0.2s; }
            .input-field button:hover { background: #553c9a; }
            @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
        </style>
    </head>
    <body>
        <div class="wrapper">
            <div class="header-banner"><div class="header-content"><h1>PW PRERNA</h1><p>Supporting Your Journey To Emotional Wellness</p></div></div>
            <div class="info-bar"><i class="fas fa-phone"></i> Need support? Reach out to us on: +91 9990500122 (Mon to Sat, 10 AM to 9 PM)</div>
            <div class="box" id="chatBox"></div>
            <div class="typing-area"><div class="input-field"><input type="text" id="messageInput" placeholder="Type your message here..." required><button id="sendButton"><i class="fas fa-paper-plane"></i></button></div></div>
        </div>
        <script>
            document.addEventListener("DOMContentLoaded", () => { new PrernaChat(); });
            class PrernaChat {
                constructor() {
                    this.sessionId = localStorage.getItem('prerna_session_id') || null;
                    this.chatBox = document.getElementById('chatBox');
                    this.messageInput = document.getElementById('messageInput');
                    this.sendButton = document.getElementById('sendButton');
                    this.initializeEventListeners();
                    this.addMessage("Hello! I'm your PW Prerna wellness companion. How are you feeling today?", 'bot');
                }
                initializeEventListeners() {
                    this.sendButton.addEventListener('click', () => this.sendMessage());
                    this.messageInput.addEventListener('keypress', (e) => { if (e.key === 'Enter') this.sendMessage(); });
                }
                async sendMessage() {
                    const messageText = this.messageInput.value.trim();
                    if (!messageText) return;
                    this.addMessage(messageText, 'user');
                    this.messageInput.value = '';
                    try {
                        const response = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ message: messageText, session_id: this.sessionId }) });
                        if (!response.ok) { throw new Error(`Server responded with ${response.status}`); }
                        const data = await response.json();
                        if (data.session_id) { this.sessionId = data.session_id; localStorage.setItem('prerna_session_id', this.sessionId); }
                        this.addMessage(data.response, 'bot');
                    } catch (error) { console.error('Error:', error); this.addMessage('I apologize, but there seems to be a connection issue. Please try again later.', 'bot'); }
                }
                addMessage(text, type) {
                    const item = document.createElement('div');
                    item.className = `item ${type === 'user' ? 'right' : ''}`;
                    const icon = document.createElement('div');
                    icon.className = 'icon';
                    icon.innerHTML = `<i class="fas fa-${type === 'user' ? 'user' : 'robot'}"></i>`;
                    const msg = document.createElement('div');
                    msg.className = 'msg';
                    msg.innerHTML = `<p>${text}</p>`;
                    item.appendChild(icon);
                    item.appendChild(msg);
                    if (type === 'user') { item.innerHTML = ''; item.appendChild(msg); item.appendChild(icon); }
                    this.chatBox.appendChild(item);
                    this.scrollToBottom();
                }
                scrollToBottom() { this.chatBox.scrollTop = this.chatBox.scrollHeight; }
            }
        </script>
    </body>
    </html>
    """


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(chat_message: ChatMessage):
    session_id = get_or_create_session(chat_message.session_id)
    user_conversational_chain = sessions[session_id]

    chat_history_messages = user_conversational_chain.memory.chat_memory.messages
    chat_history_text = [msg.content for msg in chat_history_messages]

    is_crisis = detect_crisis_by_keyword(chat_message.message)
    if not is_crisis:
        is_crisis = await is_crisis_escalation(chat_message.message, chat_history_text)

    try:
        result = await user_conversational_chain.ainvoke({"question": chat_message.message})
        ai_response = result.get("answer", "I'm here to listen. Could you tell me more?")
    except Exception as e:
        print(f"Error invoking main chain: {e}")
        ai_response = "I'm having a little trouble processing that. Could you rephrase?"

    if is_crisis:
        emotion = detect_emotion(chat_message.message)
        print(f"CRISIS DETECTED for session {session_id}. Emotion: {emotion}. Initiating alert.")

        alert_thread = threading.Thread(
            target=send_alert_email,  # Call the new function directly
            args=(chat_message.message, session_id, emotion)
        )
        alert_thread.start()

        response_text = ("I'm very concerned by what you've shared. "
                         "It’s important to speak with someone who can support you right now. "
                         "Please call our helpline immediately at +91 9990500122 to speak with a trained counselor.")
        return ChatResponse(response=response_text, session_id=session_id)

    return ChatResponse(response=ai_response, session_id=session_id)


# --------------------------------------------------------------------------
# 6. MAIN EXECUTION BLOCK
# --------------------------------------------------------------------------

if __name__ == "__main__":
    print("Starting FastAPI server for Prerna Chatbot...")
    uvicorn.run(app, host="0.0.0.0", port=8002)