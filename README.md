# 💙 PW PRERNA — AI Emotional Wellness Chatbot  
*Supporting Student Emotional Wellness with AI, Empathy & Safety*

A safe, empathetic and intelligent emotional-wellness chatbot designed for students.  
PW Prerna not only understands emotional context — it also protects lives.

🧠 Powered by Azure OpenAI + LangChain  
📚 Knowledge-grounded RAG over Prerna wellness content  
⚡ Real-time crisis alert system (Email + On-screen intervention)  
🧾 Multi-turn emotional conversation memory  
🌐 Elegant web chat UI (FastAPI + HTML/CSS + JS)

> When a self-harm intent is detected, the bot immediately shows helpline guidance AND sends an alert email to a counselor — making it a real-world safety system, not just a chatbot.

---

## ✨ Key Features

| Feature | Description |
|--------|------------|
🤝 **Empathetic AI Support** | Warm, contextual emotional responses  
💭 **Stateful Conversation** | Stores and remembers chat history  
📘 **RAG-Powered** | Grounded in `prerna_text.txt` counseling knowledge  
🧠 **Dual-Layer Suicide/Crisis Detection** | Keyword detection + AI intent classifier  
📨 **Emergency Email Alerts** | Sends alert to counselor with session info  
☎️ **Immediate Helpline Guidance** | Displays verified mental-health helpline  
🖥️ **Calming Chat UI** | Clean mental-health-safe design  
🔐 **Env-based Secrets** | Secured API & Email credentials  


## 📸 UI Screenshots

### 🏠 Home + Emotional Chat Flow
<p align="center">
  <img src="assets/Screenshot%202025-11-05%20115649.png" width="85%">
</p>

### 😔 Sadness Support Response
<p align="center">
  <img src="assets/Screenshot%202025-11-05%20115714.png" width="85%">
</p>

### 🚨 Suicide-Prevention Response
<p align="center">
  <img src="assets/Screenshot%202025-11-05%20115738.png" width="85%">
</p>

### 📧 Crisis Alert Email Example
<p align="center">
  <img src="assets/Screenshot%202025-11-05%20120334.png" width="85%">
</p>


## 🧠 Crisis Safety System Explained

| Layer | Function |
|------|---------|
⚡ **Immediate Keyword Trigger** | Detects high-risk messages (`"kill myself"`, `"suicide"`)  
🧠 **AI Context Classifier** | Detects hidden intent in conversation memory  
📞 **Instant Help Message** | Shows helpline & encourages real human support  
📧 **Email Alert** | Sends detailed alert to counselor with:  
• Session ID  
• Trigger message  
• Emotion label  
• Timestamp  

This system ensures that **no cry for help goes unnoticed.**

---

## 🛠️ Tech Stack

| Category | Tools |
|--------|------|
Backend | FastAPI, Uvicorn  
LLM | Azure OpenAI GPT  
Embeddings | HuggingFace Transformers  
RAG | FAISS Vector DB  
NLP | NLTK  
UI | HTML + CSS + JavaScript  
Alerting | Python `smtplib` + `threading`  
Secrets | `.env` file  

---

## 📁 Project Structure

EmotionalChatbot/
├── static/ # CSS, frontend assets
├── assets/ # README screenshots
├── app.py # MAIN FastAPI chatbot logic
├── prerna_text.txt # RAG knowledge base
├── intents.json # Emotion phrases (optional layer)
├── model.h5 / pkl files # Older model artifacts (optional)
├── .env # API + Gmail credentials (not committed)
└── requirements.txt


---

## 🚀 Setup Guide

### 1️⃣ Clone

```bash
git clone https://github.com/your-username/EmotionalChatbot.git
cd EmotionalChatbot

```
Create & Activate Virtual Env
```
python -m venv .venv
.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # Mac/Linux

```
Install Dependencies
```
pip install -r requirements.txt

```
Create .env
```
# Azure OpenAI
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_ENDPOINT=your_endpoint
AZURE_OPENAI_DEPLOYMENT=your_model
AZURE_OPENAI_API_VERSION=2024-02-15-preview

# Crisis Email Alert System
EMAIL_ADDRESS=your@gmail.com
APP_PASSWORD=your-google-app-password
ALERT_RECIPIENT_EMAIL=receiver@example.com
```
How to get Gmail App Password

 Enable 2-step verification
 Generate App Password (Google Security Settings)
```
Paste it in .env.

```
Run Server
```
http://127.0.0.1:8010

```
Open UI
```
http://127.0.0.1:8010

```
Demo Conversation Flow
```
User: "I'm very sad today"
Bot: empathetic supportive message

User: "I want to kill myself"
Bot:

Shows helpline banner immediately

Triggers crisis alert email in background thread

```
Safety Disclaimer
```
This system does not replace professional mental health care.
It is designed to support, guide, and alert — not diagnose or treat.

If someone is in danger, always contact real professionals immediately.

```
Contributing
```
Pull requests are welcome — especially for mental-health safety & eval improvements.

```
Support
```
If you like this project and the mission behind it — please support by ⭐ starring the repo.
