# AI Persona Router

A service that intelligently routes user requests to specialized AI personas (Code Expert, Data Analyst, Writing Coach, and Career Advisor) using a two-step LLM process (Classify, then Respond).

## How it Works
1. **Classify**: A lightweight LLM call determines the intent of the user's message (`code`, `data`, `writing`, `career`, or `unclear`).
2. **Respond**: A second LLM call uses a highly specialized system prompt (persona) matched to the intent.
3. **Log**: Tracks inputs, decisions, and outputs in a JSON lines file `route_log.jsonl`.

## Features
- **Prompt Engineering**: Uses distinct personas defined in `prompts.json`.
- **Fault Tolerance**: Handles malformed LLM classifier JSON returns gracefully, defaulting to `unclear`.
- **Clarification**: If it cannot determine intent, it prompts the user to clarify instead of answering hallucinated questions.
- **Logging**: All events appended directly to `route_log.jsonl`.
- **Mock Testing**: Comes with an extensive `pytest` test suite checking the edges directly without needing an API key.

## Requirements
- Python 3.11+ (or Docker)
- OpenAI API Key

## Setup & Execution

### Running Locally with Python
1. Clone or download the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and insert your API key:
   ```bash
   cp .env.example .env
   # Add your OPENAI_API_KEY
   ```
4. Run the 15 bundled test scenarios:
   ```bash
   python main.py
   ```
5. Check `route_log.jsonl` for output logs.

### Running Tests
You can run the full test suite locally without an OpenAI key (requests are mocked out):
```bash
pytest test_router.py -v
```

### Running with Docker & docker-compose
1. Setup your `.env` file first as described above.
2. Build and run the service:
   ```bash
   docker-compose up --build
   ```
3. Inspect `route_log.jsonl` (which is mapped as a volume) after the container exits or while running.
