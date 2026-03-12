import json
from unittest.mock import patch, MagicMock
from router import process_message
from main import TEST_MESSAGES
import os

def mock_openai_response(content):
    mock_msg = MagicMock()
    mock_msg.message.content = content
    mock_choice = MagicMock()
    mock_choice.message = mock_msg.message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    return mock_response

def side_effect_mock(*args, **kwargs):
    # This is a basic mock that simulates classifier vs generation output based on the system prompt context
    messages = kwargs.get("messages", [])
    system_prompt = messages[0]["content"] if messages else ""
    user_msg = messages[-1]["content"].lower()
    
    if "classify the user's intent" in system_prompt:
        if "python" in user_msg or "sql" in user_msg or "bug" in user_msg or "function" in user_msg:
            return mock_openai_response('{"intent": "code", "confidence": 0.95}')
        elif "average" in user_msg or "pivot table" in user_msg:
            return mock_openai_response('{"intent": "data", "confidence": 0.90}')
        elif "awkward" in user_msg or "rewrite" in user_msg or "verbose" in user_msg:
            return mock_openai_response('{"intent": "writing", "confidence": 0.88}')
        elif "interview" in user_msg or "career" in user_msg or "cover letter" in user_msg:
            return mock_openai_response('{"intent": "career", "confidence": 0.92}')
        else:
            return mock_openai_response('{"intent": "unclear", "confidence": 0.5}')
    else:
        # Final response generation
        return mock_openai_response("This is a mocked response generated for the user based on the selected persona.")

if __name__ == "__main__":
    print("Generating mock route_log.jsonl...")
    if os.path.exists("route_log.jsonl"):
        os.remove("route_log.jsonl")
        
    with patch('router.client.chat.completions.create', side_effect=side_effect_mock):
        for msg in TEST_MESSAGES:
            process_message(msg)
            
    print("Done! Generated route_log.jsonl.")
