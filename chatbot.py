import os
from dotenv import load_dotenv

# --- LangChain and RAG Components ---
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureChatOpenAI

# Load environment variables from .env file
load_dotenv()

# Check for required API keys
if not os.getenv("AZURE_OPENAI_API_KEY"):
    raise ValueError("Azure OpenAI credentials not found. Please create a .env file.")


# --- PART 1: KNOWLEDGE BASE AND MODEL SETUP ---

def load_knowledge_base(file_path="prerna_text.txt"):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        print(f"\n--- ERROR: Knowledge base file '{file_path}' not found. ---")
        exit()


def create_vector_store(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_text(text=text)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return vector_store


def initialize_llm():
    return AzureChatOpenAI(
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        temperature=0.7,
    )


# --- PART 2: CREATING THE STATEFUL CONVERSATIONAL CHAIN ---

def create_conversational_chain(vector_store, llm):
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    custom_prompt_template = """
    You are an empathetic and supportive AI assistant for PW Prerna for teenage students.
    Use the following context and chat history to answer the user's question.
    Always maintain a supportive and non-judgmental tone. NEVER give clinical or medical advice.
    If the user expresses severe distress or talks about self-harm, IMMEDIATELY and GENTLY guide them to the helpline: "It sounds like you are going through a very difficult time. It’s important to speak with someone who can support you right now. Please call our helpline at +91 9990500122 to speak with a trained counselor."

    Context: {context}
    Chat History: {chat_history}
    User's Question: {question}
    Your Empathetic Response:
    """

    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "chat_history", "question"]
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt}
    )
    return chain


# --- PART 3: MAIN CHATBOT EXECUTION ---
if __name__ == "__main__":
    print("Initializing stateful conversational chatbot...")
    prerna_knowledge = load_knowledge_base()
    vector_db = create_vector_store(prerna_knowledge)
    azure_llm = initialize_llm()

    prerna_chatbot_chain = create_conversational_chain(vector_db, azure_llm)

    print("\n-------------------------------------------")
    print("PW Prerna Chatbot is ready to help!")
    print("Type 'quit' to exit.")
    print("-------------------------------------------\n")

    print("Prerna Bot: Hello! I'm the PW Prerna assistant. How can I support your emotional wellness today?")

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            print("Prerna Bot: Take care! Remember, help is always available.")
            break

        # --- NEW FIX: This block ignores empty user input ---
        if not user_input.strip():
            continue
        # ---------------------------------------------------

        try:
            result = prerna_chatbot_chain.invoke({"question": user_input})
            response = result["answer"]
        except ValueError as e:
            if "content filter" in str(e):
                response = ("It sounds like you are going through a very difficult time. "
                            "It’s important to speak with someone who can support you right now. "
                            "Please call our helpline at +91 9990500122 to speak with a trained counselor.")
            else:
                response = "I'm sorry, I encountered an error. Please try rephrasing your message."

        print(f"Prerna Bot: {response}")