import pytest
import json
from unittest.mock import patch, MagicMock
from router import classify_intent, route_and_respond, process_message

# Helper to mock OpenAI ChatCompletion response
def mock_openai_response(content):
    mock_msg = MagicMock()
    mock_msg.message.content = content
    mock_choice = MagicMock()
    mock_choice.message = mock_msg.message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    return mock_response

class TestClassifier:
    @patch('router.client.chat.completions.create')
    def test_valid_json_classification(self, mock_create):
        mock_create.return_value = mock_openai_response('{"intent": "code", "confidence": 0.95}')
        result = classify_intent("How do I sort a list in Python?")
        assert result == {"intent": "code", "confidence": 0.95}

    @patch('router.client.chat.completions.create')
    def test_invalid_category_classification(self, mock_create):
        mock_create.return_value = mock_openai_response('{"intent": "cooking", "confidence": 0.9}')
        result = classify_intent("How do I bake a cake?")
        # Should fallback to unclear if intent is not allowed
        assert result == {"intent": "unclear", "confidence": 0.9}

    @patch('router.client.chat.completions.create')
    def test_malformed_json_classification(self, mock_create):
        mock_create.return_value = mock_openai_response('this is not json')
        result = classify_intent("Hello")
        # Should gracefully degrade
        assert result == {"intent": "unclear", "confidence": 0.0}

    @patch('router.client.chat.completions.create')
    def test_missing_keys_classification(self, mock_create):
        mock_create.return_value = mock_openai_response('{"intent": "data"}') # Missing confidence
        result = classify_intent("Explain this SQL")
        assert result == {"intent": "unclear", "confidence": 0.0}

class TestRouter:
    @patch('router.client.chat.completions.create')
    def test_route_and_respond_unclear(self, mock_create):
        # Even if mock_create is patched, unclear should NOT call the LLM
        intent_data = {"intent": "unclear", "confidence": 0.0}
        result = route_and_respond("Blah blah", intent_data)
        assert mock_create.call_count == 0
        assert "not quite sure" in result

    @patch('router.client.chat.completions.create')
    def test_route_and_respond_low_confidence(self, mock_create):
        # Stretch goal: confidence < 0.7 routes to unclear
        intent_data = {"intent": "code", "confidence": 0.5}
        result = route_and_respond("Blah blah", intent_data)
        assert mock_create.call_count == 0
        assert "not quite sure" in result

    @patch('router.client.chat.completions.create')
    def test_route_and_respond_valid(self, mock_create):
        mock_create.return_value = mock_openai_response("Here is your code.")
        intent_data = {"intent": "code", "confidence": 0.9}
        result = route_and_respond("Write a function.", intent_data)
        assert mock_create.call_count == 1
        assert result == "Here is your code."
