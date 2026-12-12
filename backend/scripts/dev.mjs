import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../", import.meta.url));
const windows = process.platform === "win32";
const python = existsSync(join(root, ".venv", "Scripts", "python.exe")) ? join(root, ".venv", "Scripts", "python.exe") : "python";
const commands = [
  { name: "API", command: process.execPath, args: ["--watch", "backend/api/src/server.js"] },
  { name: "WORKER", command: python, args: ["-u", "-m", "uvicorn", "backend.worker.api:app", "--host", "127.0.0.1", "--port", "8000", "--no-access-log", "--log-level", "warning"] },
  { name: "WEB", command: process.execPath, args: [join(root, "node_modules/vite/bin/vite.js"), "--host", "127.0.0.1"], cwd: "frontend" }
];
const children = [];
let stopping = false;

async function assertPortFree(port) {
  await new Promise((resolve, reject) => {
    const probe = createServer();
    probe.once("error", reject);
    probe.listen(port, "127.0.0.1", () => probe.close((error) => error ? reject(error) : resolve()));
  });
}

function start(item) {
  const child = spawn(item.command, item.args, { cwd: item.cwd ? join(root, item.cwd) : root, env: { ...process.env, PYTHONPATH: [root, join(root, 'backend')].join(windows ? ';' : ':') }, stdio: "inherit", windowsHide: true });
  child.on("error", (error) => console.error("[" + item.name + "] " + error.message));
  child.on("exit", (code) => {
    if (code && !stopping) {
      console.error("[" + item.name + "] exited with code " + code);
      stopAll();
    }
  });
  children.push(child);
}

function stopAll() {
  if (stopping) return;
  stopping = true;
  for (const child of children) if (!child.killed) child.kill();
  setTimeout(() => process.exit(0), 400);
}

async function waitFor(url, label) {
  for (let attempt = 0; attempt < 60; attempt += 1) {
    if (stopping) throw new Error("Startup cancelled.");
    try { if ((await fetch(url)).ok) return; } catch {}
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
  throw new Error(label + " did not become ready within 60 seconds.");
}

function openUrl(url) {
  const command = windows ? "cmd.exe" : process.platform === "darwin" ? "open" : "xdg-open";
  const args = windows ? ["/c", "start", "", url] : [url];
  const child = spawn(command, args, { detached: true, stdio: "ignore", windowsHide: true });
  child.unref();
}

process.on("SIGINT", stopAll);
process.on("SIGTERM", stopAll);
for (const port of [4000, 8000, 5173]) {
  try { await assertPortFree(port); }
  catch {
    console.error(`[STARTUP] Port ${port} is already in use. Stop the other Meeting Intelligence terminal, then run npm run dev again.`);
    process.exit(1);
  }
}

for (const item of commands) start(item);

try {
  await Promise.all([
    waitFor("http://127.0.0.1:4000/api/health", "Node API"),
    waitFor("http://127.0.0.1:8000/health", "Python worker"),
    waitFor("http://127.0.0.1:5173/", "React frontend")
  ]);
  openUrl("http://localhost:5173/host");
  openUrl("http://localhost:5173/chat");
  console.log("\nHost: http://localhost:5173/host");
  console.log("Chat: http://localhost:5173/chat");
}
catch (error) {
  console.error(error.message);
  stopAll();
  process.exitCode = 1;
}


