export const API_URL = "http://127.0.0.1:8000";

async function handle(res) {
  let data = null;
  try {
    data = await res.json();
  } catch {
    // response had no JSON body
  }
  if (!res.ok) {
    const detail = data && data.detail;
    let message = `Request failed (status ${res.status})`;
    if (typeof detail === "string") message = detail;
    else if (Array.isArray(detail)) message = detail.map((d) => d.msg).join("; ");
    throw new Error(message);
  }
  return data;
}

async function request(path, options) {
  try {
    return await handle(await fetch(`${API_URL}${path}`, options));
  } catch (err) {
    if (err instanceof TypeError) {
      throw new Error(`Cannot reach the analysis server at ${API_URL}. Is the backend running?`);
    }
    throw err;
  }
}

export const apiGet = (path) => request(path);

export const apiPost = (path, body) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

// Files are sent as form data; the browser sets the content type itself.
export const apiUpload = (path, formData) => request(path, { method: "POST", body: formData });

export const apiDelete = (path) => request(path, { method: "DELETE" });