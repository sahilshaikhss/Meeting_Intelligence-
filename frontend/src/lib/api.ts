export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch("/api" + path, {
    ...options,
    headers,
    credentials: "include"
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || body.detail || "The request could not be completed.");
  return body as T;
}

export function postJson(body: unknown): RequestInit {
  return { method: "POST", body: JSON.stringify(body) };
}

export function uploadWithProgress<T>(path: string, form: FormData, onProgress: (percent: number | null) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.upload.onprogress = event => onProgress(event.lengthComputable ? Math.floor(event.loaded / event.total * 100) : null);
    request.upload.onload = () => onProgress(100);
    request.onload = () => {
      const body = request.response;
      if (request.status >= 200 && request.status < 300 && body) resolve(body as T);
      else reject(new Error(body?.error || body?.detail || "The upload could not be completed."));
    };
    request.onerror = () => reject(new Error("Connection lost while uploading audio."));
    request.open("POST", "/api" + path);
    request.responseType = "json";
    request.withCredentials = true;
    request.send(form);
  });
}
