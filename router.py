import json
import os
import logging
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Initialize OpenAI Client (this will use OPENAI_API_KEY from environment)
# If no key is set, it might raise an error during instantiation or API calls.
# We use a dummy key if none exists just to allow the module to load, though for true use it requires a valid key.
api_key = os.environ.get("OPENAI_API_KEY", "dummy_key")
client = OpenAI(api_key=api_key)

# Setup basic logging for application errors/info
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load system prompts
PROMPT_FILE = os.path.join(os.path.dirname(__file__), 'prompts.json')
try:
    with open(PROMPT_FILE, 'r') as f:
        PERSONA_PROMPTS = json.load(f)
except Exception as e:
    logger.error(f"Failed to load prompts.json: {e}")
    PERSONA_PROMPTS = {}

CLASSIFIER_PROMPT = """Your task is to classify the user's intent. Based on the user message below, choose one of the following labels: code, data, writing, career, unclear.
Respond with a single JSON object containing two keys: 'intent' (the label you chose) and 'confidence' (a float from 0.0 to 1.0, representing your certainty).
Do not provide any other text or explanation. Only output valid JSON."""

def classify_intent(message: str) -> dict:
    """Classifies the intent of a user message using an LLM."""
    default_response = {"intent": "unclear", "confidence": 0.0}
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": CLASSIFIER_PROMPT},
                {"role": "user", "content": message}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        
        response_text = response.choices[0].message.content
        result = json.loads(response_text)
        
        # Enforce structure
        if "intent" not in result or "confidence" not in result:
            return default_response
            
        allowed_intents = ["code", "data", "writing", "career", "unclear"]
        if result["intent"] not in allowed_intents:
            result["intent"] = "unclear"
            
        return result
        
    except Exception as e:
        logger.error(f"Error classifying intent: {e}")
        return default_response

def route_and_respond(message: str, intent_data: dict) -> str:
    """Routes the message to the appropriate persona and generates a response."""
    intent = intent_data.get("intent", "unclear")
    confidence = intent_data.get("confidence", 0.0)
    
    # Confidence threshold stretch goal
    if confidence < 0.7:
        intent = "unclear"
    
    if intent == "unclear" or intent not in PERSONA_PROMPTS:
        return "I'm not quite sure how to help with that. Are you asking for help with coding, data analysis, writing, or career advice?"

    system_prompt = PERSONA_PROMPTS[intent]
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message}
            ],
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return "Sorry, I encountered an error while processing your request."

def log_request(intent: str, confidence: float, user_message: str, final_response: str, log_file="route_log.jsonl"):
    """Logs the routing decision and response details to a JSONL file."""
    log_entry = {
        "intent": intent,
        "confidence": confidence,
        "user_message": user_message,
        "final_response": final_response
    }
    
    # Use absolute or relative path safely
    log_path = os.path.join(os.path.dirname(__file__), log_file)
    try:
        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        logger.error(f"Error writing to log file: {e}")

def process_message(message: str) -> str:
    """Full pipeline: classify, respond, and log."""
    intent_data = classify_intent(message)
    intent = intent_data.get("intent", "unclear")
    confidence = intent_data.get("confidence", 0.0)
    
    final_response = route_and_respond(message, intent_data)
    
    log_request(intent, confidence, message, final_response)
    
    return final_response
