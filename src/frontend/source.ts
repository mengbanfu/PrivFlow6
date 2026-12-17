/// <reference types="vite/client" />

// The self-contained viewer embeds a fixed, read-only subset of the public
// experiment records. It never falls back to a running service or opens a job.
const records = document.getElementById("privflow-records");
const snapshot = records ? JSON.parse(records.textContent || "{}") : null;
export const offline = snapshot !== null;
export let library = snapshot?.library;
export async function initLibrary() {
  if (!offline && !library) library = await api("library");
  return library;
}
const files = new Map<string, string>();
function local(file: string) {
  if (!files.has(file)) {
    const data = Uint8Array.from(atob(snapshot.files[file]), (c) =>
      c.charCodeAt(0),
    );
    const type = file.endsWith(".json") ? "application/json" : "text/csv";
    files.set(file, URL.createObjectURL(new Blob([data], { type })));
  }
  return files.get(file)!;
}
export const savedStudy = offline
  ? { ...snapshot.team, csv: local("five_metrics.csv") }
  : undefined;
export function reportLink(name: "summary" | "composition" | "metrics") {
  return offline
    ? local(name + (name === "metrics" ? ".csv" : ".json"))
    : "/api/export/" + name;
}
export async function api(path: string, body?: unknown) {
  if (offline) {
    if (path === "replay" && body === undefined)
      return library.records[0].strategies;
    if (body !== undefined || !Object.hasOwn(snapshot, path))
      throw Error("离线阅览不连接本机服务。");
    return snapshot[path];
  }
  const r = await fetch(
    "/api/" + path,
    body !== undefined
      ? {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-PrivFlow": "local",
          },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!r.ok) {
    const err = await r.json().catch(() => ({}));
    throw Error(
      typeof err.detail === "string"
        ? err.detail
        : "请求未完成，请检查本机服务。",
    );
  }
  return r.json();
}
