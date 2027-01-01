// Holds back every text paste until office-judge has checked it.
// If the check fails for any reason, nothing is pasted.

function notice(text, color) {
  document.getElementById("office-judge-notice")?.remove();
  const box = document.createElement("div");
  box.id = "office-judge-notice";
  box.textContent = text;
  box.style.cssText = `position:fixed; right:16px; bottom:16px; z-index:2147483647; max-width:360px; padding:12px 16px;
    border-radius:8px; background:${color}; color:#fff; font:14px/1.6 system-ui,sans-serif; white-space:pre-wrap; cursor:pointer;`;
  box.onclick = () => box.remove();
  document.documentElement.append(box);
  return box;
}

function rememberCaret(field) {
  if ("selectionStart" in field) {
    const { selectionStart, selectionEnd } = field;
    return () => { field.focus(); field.setSelectionRange(selectionStart, selectionEnd); };
  }
  const selection = getSelection();
  const range = selection.rangeCount ? selection.getRangeAt(0).cloneRange() : null;
  return () => { field.focus(); if (range) { selection.removeAllRanges(); selection.addRange(range); } };
}

async function check(text) {
  try {
    return await chrome.runtime.sendMessage({ type: "check", text });
  } catch (e) {
    return { error: String(e) };
  }
}

async function onPaste(ev) {
  const text = ev.clipboardData?.getData("text/plain");
  if (!text?.trim()) return;  // images and files are not checked
  const target = ev.composedPath()[0];
  const element = target instanceof Element ? target : target.parentElement;
  const field = element?.closest("textarea, input, [contenteditable]:not([contenteditable=false])");
  if (!field) return;
  ev.preventDefault();
  ev.stopImmediatePropagation();

  const restoreCaret = rememberCaret(field);
  const checking = notice("office-judge 檢查中…", "#3b6ea5");
  const { result, error } = (await check(text)) ?? { error: "no reply" };
  checking.remove();

  if (error || !["pass", "mask", "block"].includes(result?.action)) {
    notice("office-judge 沒有回應，所以先不貼上。請確認本機的 office-judge 有在執行。", "#cf222e");
    return;
  }
  const reasons = result.reasons.map((r) => "・" + r).join("\n");
  if (result.action === "block") {
    notice("這段內容沒有貼上：\n" + reasons, "#cf222e");
    return;
  }
  restoreCaret();
  document.execCommand("insertText", false, result.action === "mask" ? result.masked_text : text);
  if (result.action === "mask") {
    const box = notice("已遮罩後貼上：\n" + reasons, "#9a6700");
    setTimeout(() => box.remove(), 8000);
  }
}

window.addEventListener("paste", onPaste, true);
