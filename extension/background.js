// The page itself may not call 127.0.0.1, so the request is made here.
const SERVER = "http://127.0.0.1:8000";

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.type !== "check") return;
  fetch(`${SERVER}/api/dlp`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: msg.text, explain: false }),
    signal: AbortSignal.timeout(25000),  // Chrome stops an idle service worker after 30 s
  })
    .then(async (r) => (r.ok ? reply({ result: await r.json() }) : reply({ error: `HTTP ${r.status}` })))
    .catch((e) => reply({ error: String(e) }));
  return true;  // the reply comes later
});
