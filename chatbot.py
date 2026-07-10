"""
chatbot.py — LangGraph + Gemini powered RAG health chatbot
              for the AI Diabetes Risk Predictor.

ARCHITECTURE (LangGraph StateGraph — linear pipeline):

    [START]
       │
       ▼
  inject_profile        ← Node 1: formats user health data into context string
       │
       ▼
  retrieve_context      ← Node 2: RAG — vector similarity search on knowledge base
       │
       ▼
  generate_response     ← Node 3: Gemini 1.5 Flash generates personalized reply
       │
       ▼
    [END]

FREE GEMINI API:
    1. Go to https://aistudio.google.com/app/apikey
    2. Click "Create API Key" — completely free
    3. Set env var:  export GOOGLE_API_KEY=your_key_here

INSTALL:
    pip install langchain langchain-google-genai langgraph faiss-cpu
"""

import os
from typing import Optional, List, TypedDict
from fastapi import HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()   # loads .env from the project root

# ── LangChain / LangGraph imports ─────────────────────────────────────────
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, START, END


# ══════════════════════════════════════════════════════════════════════════
# 1.  FastAPI REQUEST / RESPONSE MODELS
# ══════════════════════════════════════════════════════════════════════════

class ChatMessage(BaseModel):
    role: str        # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []
    user_profile: Optional[dict] = None
    session_id: Optional[str] = None


# ══════════════════════════════════════════════════════════════════════════
# 2.  RAG KNOWLEDGE BASE  (diabetes domain knowledge, chunked for retrieval)
# ══════════════════════════════════════════════════════════════════════════

_RAW_KNOWLEDGE = """
SECTION: What is Diabetes
Type 2 diabetes is a chronic condition where the body does not use insulin properly, known as insulin resistance. The pancreas initially makes extra insulin, but over time cannot keep up, causing blood sugar to rise. Type 1 diabetes is an autoimmune condition where the pancreas produces little or no insulin. Prediabetes is a condition where blood sugar is higher than normal but not yet in the diabetic range. Gestational diabetes occurs during pregnancy. Early detection and lifestyle changes can prevent or delay type 2 diabetes.

SECTION: Key Risk Factors for Diabetes
High BMI raises risk significantly — BMI over 25 is overweight, over 30 is obese. High fasting blood glucose above 100 mg/dL indicates prediabetes. Elevated HbA1c above 5.7 percent signals risk. Age above 45 years increases risk. Family history of diabetes is a major factor. Hypertension (high blood pressure) is closely linked to diabetes. History of heart disease increases metabolic risk. Smoking causes insulin resistance and raises blood sugar. Physical inactivity reduces insulin sensitivity. Poor diet high in sugar and refined carbohydrates contributes directly to diabetes risk.

SECTION: Blood Glucose Reference Ranges
Fasting blood glucose: Normal is below 100 mg/dL. Prediabetes is 100 to 125 mg/dL. Diabetes is 126 mg/dL or above. Post-meal glucose at 2 hours: Normal is below 140. Prediabetes is 140 to 199. Diabetes is 200 or above. Random glucose of 200 or above with symptoms indicates diabetes. Target for people managing diabetes is below 130 mg/dL fasting and below 180 after meals.

SECTION: HbA1c Interpretation
HbA1c below 5.7 percent is Normal. HbA1c between 5.7 percent and 6.4 percent indicates Prediabetes. HbA1c of 6.5 percent and above indicates Diabetes. The ADA treatment target for diabetics is below 7 percent. HbA1c reflects average blood sugar over the past 2 to 3 months. A 1 percent reduction in HbA1c reduces diabetes complications by about 40 percent. HbA1c should be tested every 3 months for diabetics and every 6 months for prediabetics.

SECTION: BMI Categories and Health Impact
BMI under 18.5 is Underweight. BMI between 18.5 and 24.9 is Normal weight. BMI between 25.0 and 29.9 is Overweight. BMI 30 and above is Obese and significantly raises diabetes risk. Even losing just 5 to 10 percent of body weight significantly reduces diabetes risk. Belly fat (visceral fat) is more dangerous than overall weight for diabetes risk. Waist circumference over 35 inches for women or 40 inches for men also raises risk independently of BMI.

SECTION: Recommended Foods for Diabetes Prevention and Management
Non-starchy vegetables like broccoli, spinach, cauliflower, kale, and peppers are low in carbs and high in fiber. Fatty fish such as salmon, sardines, and mackerel provide omega-3 fatty acids that reduce inflammation. Legumes including lentils, chickpeas, kidney beans, and black beans are high in protein and fiber and slow glucose release. Whole grains like steel-cut oats, brown rice, quinoa, and barley have a lower glycemic index. Berries such as blueberries, strawberries, and raspberries are rich in antioxidants and have lower glycemic impact. Avocado provides healthy monounsaturated fats that slow sugar absorption. Nuts and seeds including almonds, walnuts, chia seeds, and flaxseed help regulate blood sugar. Eggs provide excellent protein with minimal impact on blood sugar. Greek yogurt offers protein and probiotics. Apple cider vinegar before meals can lower post-meal blood glucose. Cinnamon may improve insulin sensitivity.

SECTION: Foods to Avoid for Diabetes
Sugary drinks including soda, fruit juice, sports drinks, and energy drinks spike blood glucose instantly. White bread, white rice, and refined pasta digest rapidly into sugar. Sweets, cakes, biscuits, and pastries combine sugar and refined flour for a double blood sugar hit. Deep-fried and ultra-processed foods contain trans fats that cause inflammation and insulin resistance. High-sodium processed foods worsen hypertension which is linked to diabetes complications. Red and processed meats like bacon and deli meats increase cardiovascular and metabolic risk. Alcohol causes unpredictable blood glucose swings and adds empty calories. Flavored yogurts and breakfast cereals often contain hidden sugars.

SECTION: Meal Timing and Healthy Eating Habits
Eat at consistent times each day to regulate the body's insulin response cycle. Never skip breakfast as it causes overeating later and glucose spikes. Eat 5 to 6 smaller meals instead of 3 large ones to keep blood sugar stable. Walk for 10 minutes after each meal to lower post-meal blood glucose by up to 22 percent. Use the Plate Method: half non-starchy vegetables, a quarter lean protein, a quarter complex carbohydrates. Eat slowly as it takes 20 minutes for satiety signals to reach the brain. Avoid eating within 2 hours of bedtime. Drink water before meals to reduce overeating.

SECTION: Exercise Guidelines for Diabetes
Cardio exercise such as brisk walking, cycling, and swimming for 30 to 45 minutes, 3 to 5 times per week directly lowers blood glucose. Strength training 2 to 3 times per week builds muscle mass which acts as a glucose sponge and improves long-term blood sugar control. Yoga and stretching reduce cortisol which raises blood glucose when chronically elevated. The best time to exercise is 1 to 2 hours after a meal. Avoid intense exercise if blood glucose is below 100 mg/dL. Even 10 minute walks 3 times per day is clinically effective. Stay hydrated during exercise. Start slowly and build gradually — consistency matters more than intensity.

SECTION: Lifestyle Tips for Managing Diabetes Risk
Losing 5 to 10 percent of body weight significantly reduces diabetes risk. Quitting smoking improves insulin sensitivity within weeks. Sleep 7 to 9 hours per night as poor sleep raises blood sugar and hunger hormones. Manage stress through meditation and breathing exercises as cortisol directly raises blood glucose. Monitor blood glucose regularly if at risk. Schedule HbA1c tests every 3 to 6 months if diabetic. Stay well hydrated with at least 8 glasses of water daily. Build a support network of family, friends, or a diabetes support group.

SECTION: Medications for Diabetes (Informational Only)
Metformin is the standard first-line medication for type 2 diabetes and reduces liver glucose production. SGLT2 inhibitors help kidneys remove excess glucose through urine and protect the heart. GLP-1 receptor agonists like semaglutide stimulate insulin release, reduce appetite, and support weight loss. DPP-4 inhibitors stimulate insulin release after meals with minimal side effects. Insulin in various forms is used for more advanced type 2 diabetes or type 1 diabetes. Always consult a doctor before starting, changing, or stopping any medication.

SECTION: Warning Signs and When to Seek Medical Help
Warning signs of high blood sugar: frequent urination, increased thirst, blurry vision, extreme fatigue, slow healing wounds, and frequent infections. Warning signs of low blood sugar: shakiness, sweating, rapid heartbeat, and confusion. Seek emergency care if blood glucose exceeds 300 mg/dL. Diabetic ketoacidosis symptoms: nausea, vomiting, fruity breath, rapid breathing, and abdominal pain — call emergency services immediately. Regular screenings for eyes, kidneys, and feet are essential for diagnosed diabetics.

SECTION: Hypertension and Diabetes Connection
High blood pressure and diabetes frequently occur together and multiply cardiovascular risk. Target blood pressure for diabetics is below 130 over 80 mmHg. Reduce sodium to under 1500 mg per day if hypertensive. Potassium-rich foods like bananas and sweet potatoes help lower blood pressure. Regular aerobic exercise and weight loss are highly effective for blood pressure control. The DASH diet is clinically proven to reduce blood pressure.

SECTION: Heart Disease and Diabetes Connection
Heart disease and diabetes share major risk factors including obesity, hypertension, high cholesterol, and smoking. People with diabetes have 2 to 4 times higher risk of cardiovascular disease. A heart-healthy diet rich in fatty fish, vegetables, and whole grains also helps prevent diabetes. Limit red meat and avoid processed meats. Statins are often prescribed to manage cholesterol in diabetics. Regular cardiovascular checkups are essential for diabetics.
"""


# ══════════════════════════════════════════════════════════════════════════
# 3.  VECTOR STORE & LLM — lazy singletons (initialized on first request)
# ══════════════════════════════════════════════════════════════════════════

_vectorstore: Optional[FAISS] = None
_llm: Optional[ChatGoogleGenerativeAI] = None


def _build_vectorstore() -> FAISS:
    """
    Splits the knowledge base into chunks and creates a FAISS vector store
    using Google's free embedding model (models/embedding-001).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=60,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_text(_RAW_KNOWLEDGE)
    docs   = [Document(page_content=c) for c in chunks]

    api_key    = os.environ.get("GOOGLE_API_KEY")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )
    return FAISS.from_documents(docs, embeddings)


def _get_vectorstore() -> FAISS:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = _build_vectorstore()
    return _vectorstore


def _get_llm() -> ChatGoogleGenerativeAI:
    global _llm
    if _llm is None:
        api_key = os.environ.get("GOOGLE_API_KEY")
        _llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",    # free tier — current stable model
            google_api_key=api_key,
            temperature=0.35,
            max_output_tokens=1024,
        )
    return _llm


# ══════════════════════════════════════════════════════════════════════════
# 4.  LANGGRAPH STATE  (the dict flowing through every node)
# ══════════════════════════════════════════════════════════════════════════

class ChatState(TypedDict):
    user_message:    str
    chat_history:    List[dict]       # [{"role": str, "content": str}, ...]
    user_profile:    Optional[dict]
    profile_context: str              # built by inject_profile node
    rag_context:     str              # built by retrieve_context node
    response:        str              # built by generate_response node


# ══════════════════════════════════════════════════════════════════════════
# 5.  LANGGRAPH NODES
# ══════════════════════════════════════════════════════════════════════════

def inject_profile(state: ChatState) -> ChatState:
    """
    Node 1 — Formats the user's health profile into a rich context string
    that gets embedded in the LLM system prompt for full personalization.
    """
    profile = state.get("user_profile")

    if not profile:
        state["profile_context"] = (
            "No health profile available yet (user has not run the prediction). "
            "Provide helpful general diabetes information and encourage them to "
            "fill in the prediction form for personalized advice."
        )
        return state

    prob          = profile.get("probability")
    prediction    = profile.get("prediction")
    risk_tier     = profile.get("risk_tier", "unknown")
    hba1c         = profile.get("HbA1c_level")
    glucose       = profile.get("blood_glucose_level")
    bmi           = profile.get("bmi")
    hypertension  = profile.get("hypertension", 0)
    heart_disease = profile.get("heart_disease", 0)
    smoking       = profile.get("smoking_history", "Not specified")
    age           = profile.get("age")
    gender        = profile.get("gender", "Not specified")

    # Build dynamic personalization hints for the LLM
    flags = []
    if hypertension:
        flags.append("has hypertension — always mention low-sodium diet and blood pressure control")
    if heart_disease:
        flags.append("has heart disease — recommend heart-healthy foods and only low-impact exercise")
    if smoking and smoking.lower() not in ("never", "no info"):
        flags.append(f"smoking history is '{smoking}' — gently encourage cessation if relevant")
    if bmi:
        bmi_f = float(bmi)
        if bmi_f >= 30:
            flags.append("BMI indicates obesity — weight loss advice is very relevant")
        elif bmi_f >= 25:
            flags.append("BMI indicates overweight — moderate weight loss advice is relevant")
    if hba1c:
        h = float(hba1c)
        if h >= 6.5:
            flags.append("HbA1c is in diabetic range — be supportive, practical, and focus on management")
        elif h >= 5.7:
            flags.append("HbA1c is in prediabetes range — focus on reversal through lifestyle change")
    if glucose:
        g = float(glucose)
        if g >= 126:
            flags.append("fasting glucose is in diabetic range — address this specifically")
        elif g >= 100:
            flags.append("fasting glucose is in prediabetes range — lifestyle change can reverse this")
    if age and int(age) >= 45:
        flags.append("age 45+ is a risk factor — frame advice for sustained long-term habits")

    personalization_notes = (
        "\n".join(f"  • {f}" for f in flags)
        if flags else
        "  • No specific high-risk flags — general healthy lifestyle guidance is appropriate"
    )

    state["profile_context"] = f"""
=== THIS USER'S COMPLETE HEALTH PROFILE ===
Gender:              {gender}
Age:                 {age or 'Not specified'} years
BMI:                 {bmi or 'Not provided'}
Blood Glucose:       {f"{glucose} mg/dL" if glucose else 'Not provided'}
HbA1c Level:         {f"{hba1c}%" if hba1c else 'Not provided'}
Hypertension:        {'Yes' if hypertension else 'No'}
Heart Disease:       {'Yes' if heart_disease else 'No'}
Smoking History:     {smoking}
AI Risk Probability: {f"{prob}%" if prob is not None else 'Not assessed'}
Prediction Result:   {'Diabetes Detected' if prediction == 1 else 'No Diabetes Detected' if prediction == 0 else 'Not assessed'}
Risk Tier:           {risk_tier.title() if risk_tier else 'Unknown'}

Personalization guidance:
{personalization_notes}

ALWAYS tailor responses to this specific profile. Reference their actual numbers
(e.g. "your HbA1c of X..." or "with your blood glucose at Y...") to make the
conversation feel personal and relevant to their situation.
===========================================
"""
    return state


def retrieve_context(state: ChatState) -> ChatState:
    """
    Node 2 — RAG retrieval: semantic similarity search on the FAISS
    knowledge base to find the most relevant information for the query.
    Augments the query with profile terms for better retrieval accuracy.
    """
    query   = state["user_message"]
    profile = state.get("user_profile") or {}

    # Augment query with health data keywords for better RAG retrieval
    extra_terms = []
    if profile.get("HbA1c_level"):
        extra_terms.append(f"HbA1c {profile['HbA1c_level']}")
    if profile.get("blood_glucose_level"):
        extra_terms.append(f"blood glucose {profile['blood_glucose_level']}")
    if profile.get("hypertension"):
        extra_terms.append("hypertension blood pressure")
    if profile.get("heart_disease"):
        extra_terms.append("heart disease cardiovascular")

    augmented_query = query + (
        " " + " ".join(extra_terms) if extra_terms else ""
    )

    try:
        vs   = _get_vectorstore()
        docs = vs.similarity_search(augmented_query, k=4)
        state["rag_context"] = "\n\n---\n\n".join(d.page_content for d in docs)
    except Exception as e:
        import traceback
        print("\n" + "="*60)
        print("❌ RAG RETRIEVAL ERROR (Node 2 — retrieve_context):")
        print("="*60)
        traceback.print_exc()
        print("="*60 + "\n")
        state["rag_context"] = f"(RAG retrieval unavailable: {e}. Using general knowledge.)"

    return state


def generate_response(state: ChatState) -> ChatState:
    """
    Node 3 — Calls Gemini 1.5 Flash via LangChain to generate the final
    personalized reply using profile context + RAG context + chat history.
    """
    system_prompt = f"""You are HealthBot — a warm, knowledgeable, and empathetic AI health assistant embedded inside an AI Diabetes Risk Predictor application.

YOUR PERSONALITY:
- Friendly and encouraging, never alarmist or scary
- Concise: 2 to 4 short paragraphs max unless the user asks for more detail
- Use 1 to 2 emojis per response to stay friendly, but don't overdo it
- Always recommend consulting a doctor for actual medical decisions
- Never diagnose anything — provide evidence-based information and guidance only
- If asked something completely unrelated to health, politely redirect

THIS USER'S HEALTH PROFILE:
{state['profile_context']}

RELEVANT KNOWLEDGE RETRIEVED FOR THIS QUESTION:
{state['rag_context']}

RESPONSE GUIDELINES:
- Start directly with a useful answer — no filler phrases like "Great question!"
- Reference the user's actual health numbers when relevant to make it personal
- End with one small concrete actionable tip OR a brief word of encouragement
- For lists, use short bullet points (3 to 5 items max)
- Keep the tone conversational, like a knowledgeable friend who happens to know medicine
"""

    # Build full message list: system + history + current message
    lc_messages = [SystemMessage(content=system_prompt)]

    for msg in state["chat_history"][-16:]:   # last 8 exchanges
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))

    lc_messages.append(HumanMessage(content=state["user_message"]))

    try:
        llm    = _get_llm()
        result = llm.invoke(lc_messages)
        state["response"] = result.content
    except Exception as e:
        import traceback
        import logging
        logging.getLogger(__name__).error("Gemini LLM error in generate_response", exc_info=True)
        # User-friendly message — no internal details exposed
        state["response"] = (
            "I'm having trouble connecting to the AI service right now. "
            "Please try again in a moment. If this keeps happening, check "
            "that your GOOGLE_API_KEY is set correctly in the .env file. 🙏"
        )

    return state


# ══════════════════════════════════════════════════════════════════════════
# 6.  BUILD & COMPILE THE LANGGRAPH PIPELINE
# ══════════════════════════════════════════════════════════════════════════

def _build_graph():
    """
    Assembles the LangGraph StateGraph:
      START → inject_profile → retrieve_context → generate_response → END
    """
    builder = StateGraph(ChatState)

    builder.add_node("inject_profile",    inject_profile)
    builder.add_node("retrieve_context",  retrieve_context)
    builder.add_node("generate_response", generate_response)

    builder.add_edge(START,               "inject_profile")
    builder.add_edge("inject_profile",    "retrieve_context")
    builder.add_edge("retrieve_context",  "generate_response")
    builder.add_edge("generate_response", END)

    return builder.compile()


# Compile once at module import time
_graph = _build_graph()


# ══════════════════════════════════════════════════════════════════════════
# 7.  FASTAPI HANDLER  (called from app.py's POST /chat endpoint)
# ══════════════════════════════════════════════════════════════════════════

async def handle_chat(request: ChatRequest) -> dict:
    """
    Entry point called by app.py.
    Validates the API key, builds the initial LangGraph state,
    runs the 3-node pipeline in a thread (non-blocking), and returns the reply.
    """
    import asyncio
    from functools import partial

    if not os.environ.get("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail=(
                "GOOGLE_API_KEY is not set. "
                "Get your free key at https://aistudio.google.com/app/apikey "
                "and add it to your .env file."
            )
        )

    initial_state: ChatState = {
        "user_message":    request.message,
        "chat_history":    [
            {"role": m.role, "content": m.content}
            for m in request.history
        ],
        "user_profile":    request.user_profile,
        "profile_context": "",
        "rag_context":     "",
        "response":        "",
    }

    try:
        # _graph.invoke() is synchronous — run in a thread so it
        # doesn't block FastAPI's async event loop (which caused the hang)
        loop        = asyncio.get_event_loop()
        fn          = partial(_graph.invoke, initial_state)
        final_state = await loop.run_in_executor(None, fn)
        return {"reply": final_state["response"]}
    except Exception as e:
        import traceback
        import logging
        logging.getLogger(__name__).error("LangGraph pipeline error in handle_chat", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=(
                "The health assistant encountered an error. "
                "Please try again in a moment."
            )
        )