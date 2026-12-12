# Meeting Intelligence

Separate React frontend, Node API, and Python meeting worker.

First-time setup: run npm run setup in PowerShell. Then run npm run dev. The web app opens Host Studio at http://localhost:5173/host and Employee Chat at http://localhost:5173/chat. The Node API uses port 4000; the Python worker uses port 8000.

apps/web contains the React interface. apps/api contains Node authentication and API routes. apps/worker contains the Python service. Existing Python modules remain under src. The copied data folder stays local to this copy; the worker sets MEETING_DATA_DIR to this folder's data directory.

The local login uses department credentials from .env. Secrets stay on the server and are not sent to the browser.
