/* Keep page-local controls working when Dash swaps routes without reloading. */
(() => {
  const byId = (id) => document.getElementById(id);

  document.addEventListener("click", (event) => {
    const toggle = byId("chat-toggle");
    if (!toggle) return;
    const isOpen = toggle.getAttribute("aria-expanded") === "true";
    if (toggle.contains(event.target) || isOpen) {
      toggle.setAttribute("aria-expanded", String(!isOpen));
    }

    const starter = event.target.closest("#chat-shell button[data-prompt]");
    if (starter) {
      const question = byId("chat-question");
      window.dash_clientside.set_props("chat-question", { value: starter.dataset.prompt });
      requestAnimationFrame(() => {
        question.focus();
        question.setSelectionRange(question.value.length, question.value.length);
      });
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      byId("chat-toggle")?.setAttribute("aria-expanded", "false");
    }
    if (
      event.target.id !== "chat-question" || event.isComposing || event.repeat ||
      event.key !== "Enter" || !(event.metaKey || event.ctrlKey)
    ) return;
    event.preventDefault();
    const send = byId("chat-send");
    if (send && !send.disabled && !send.hidden) send.click();
  });

  // Dash inserts a turn before Markdown, MathJax and earlier images have their final height.
  // Keep the latest question in view through those layout changes, until the user explores.
  let thread;
  let turn;
  let following = false;
  let frame;
  const alignTurn = () => {
    if (!following || frame) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      if (!following || !thread?.isConnected) return;
      const question = thread.querySelector(":scope > .chat-user:last-of-type");
      if (!question) return;
      const viewportTop = thread.getBoundingClientRect().top;
      const questionTop = question.getBoundingClientRect().top;
      const replyTop = question.nextElementSibling?.getBoundingClientRect().top ?? questionTop;
      // Long questions should still leave room to read the beginning of the answer.
      const anchor = Math.max(questionTop - 20, replyTop - thread.clientHeight * 0.35);
      thread.scrollTop += anchor - viewportTop;
    });
  };

  const layout = new ResizeObserver(alignTurn);
  const trackTurn = (changes) => {
    const current = byId("chat-thread");
    if (thread === current && !changes.some(change =>
      change.target === current || change.attributeName === "data-turn"
    )) return;

    layout.disconnect();
    const question = current?.querySelector(":scope > .chat-user:last-of-type");
    const next = question?.dataset.turn;
    if (thread !== current || next !== turn) {
      thread = current;
      turn = next;
      following = Boolean(question);
    }
    if (!following) return;
    thread.setAttribute("data-following", "");
    layout.observe(thread);
    for (const message of thread.children) layout.observe(message);
    alignTurn();
  };

  const release = (event) => {
    if (!following || !thread?.contains(event.target)) return;
    following = false;
    thread.removeAttribute("data-following");
    layout.disconnect();
  };
  for (const event of ["pointerdown", "wheel", "touchmove"]) {
    document.addEventListener(event, release, { capture: true, passive: true });
  }
  document.addEventListener("keydown", (event) => {
    if (["PageUp", "PageDown", "Home", "End", "ArrowDown", "ArrowUp", " "].includes(event.key)) {
      release(event);
    }
  });
  new MutationObserver(trackTurn).observe(document.documentElement, {
    childList: true,
    subtree: true,
    attributeFilter: ["data-turn"],
  });
  trackTurn([]);
})();
