# Meeting Intelligence

Meeting Intelligence helps teams capture meetings, turn audio into searchable transcripts and reports, and ask questions across meeting records and reference documents. The chatbot includes source passages and filters for a meeting date and title.

## Features

- Record meetings on Windows or upload an audio file for transcription.
- Create transcripts and reports, then index them for retrieval.
- Upload reference documents and ask questions in department-scoped chat.
- Browse meeting records and previous conversations.

## Project structure

```text
frontend/           React and Vite user interface
backend/
  api/              Node.js API and authentication
  worker/           Python service for meetings, documents, and chat
  src/              Audio, transcription, RAG, and chat history modules
  scripts/          Local setup and development launcher
  requirements.txt  Python dependencies
data/               Local meeting records, documents, and search data
```

The root package files coordinate both services. Audio, temporary uploads, environment files, installed dependencies, and build output are ignored by Git.

## Run locally on Windows

Install Node.js and Python, then open PowerShell in the project root.

1. Copy the example configuration and fill in your provider keys and department access codes.

   ```powershell
   Copy-Item .env.example .env
   ```

2. Install dependencies.

   ```powershell
   npm run setup
   ```

3. Start the frontend, API, and worker.

   ```powershell
   npm run dev
   ```

Open [Host Studio](http://localhost:5173/host) to record or upload a meeting, and [Team Chat](http://localhost:5173/chat) to ask questions. The API runs on port 4000 and the Python worker on port 8000.

The local recorder uses Windows audio capture. Cloud deployment, permanent cloud storage, and automatic laptop sync require additional configuration.
