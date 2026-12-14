# Z3-US Chatbot

An AI-powered document chatbot for resume and document question answering.

## Features

- Upload PDF or text files
- Retrieve the most relevant sections with embeddings
- Ask follow-up questions in a chat interface
- Uses an OpenAI API key stored locally or through Streamlit secrets
- Includes document chunking, similarity search, source citations, and chat history

## Run locally

```bash
git clone https://github.com/trozanN/z3-us-chatbot.git
cd z3-us-chatbot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_KEY="your-api-key"
streamlit run app.py
```

On Windows PowerShell, set the key with:

```powershell
$env:OPENAI_API_KEY="your-api-key"
```

Open the URL shown by Streamlit, upload a PDF or text file, and start asking
questions.

## Tests

```bash
python -m unittest discover -s tests
```
An improved AI chatbot for resume and document question answering
