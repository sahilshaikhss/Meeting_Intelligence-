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

## Deploy the chatbot to Azure App Service

The demo uses the Solutions employee code and the Solutions meeting knowledge. Chat conversations are temporary and isolated within each signed-in session. The demo does not expose the Host workspace. Local saved conversations are unchanged.

1. Create an Azure App Service web app using **Code**, **Python 3.11**, and **Linux**. F1 has limited memory and CPU. The local search models may require a larger plan.
2. In the web app's **Settings > Environment variables**, add:
   - `SCM_DO_BUILD_DURING_DEPLOYMENT` = `true`
   - `SESSION_SECRET` = a long random secret
   - `SOLUTIONS_EMP_CODE` = the demo access code
   - `GROQ_API_KEY` for Groq, and/or `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT` and `AZURE_OPENAI_API_VERSION` for Azure OpenAI
3. Under **Settings > Configuration**, set the startup command to `bash backend/scripts/azure-code-start.sh`. Enable HTTPS Only.
4. Download the web app publish profile in Azure. In the private GitHub repository, add its contents as an Actions secret named `AZURE_WEBAPP_PUBLISH_PROFILE`. Add the app name as an Actions variable named `AZURE_WEBAPP_NAME`. Treat the publish profile as a password.
5. On GitHub open **Actions > Deploy chatbot to Azure App Service > Run workflow**. The workflow builds the frontend and deploys the code. Azure installs Python packages during deployment.
6. Open the web app URL and sign in using the Solutions employee code. Ask a question and select a meeting by date and title. Test another browser session and sign out to confirm temporary chat isolation.

The workflow includes the committed transcripts, summaries, company documents, and vector index. It excludes chat history and audio. Updating meeting data on GitHub requires a new workflow run to deploy it. The app copies the deployed data into /home/meeting-data on first startup; subsequent deployments preserve that directory. Remove or refresh that data deliberately when updating the deployed knowledge base.

The first search may download embedding models and can take time. Azure and AI provider usage can incur charges. Chat sessions are in memory and end on logout, expiry, or server restart.
