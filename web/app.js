const form = document.querySelector("#chat-form");
const appShell = document.querySelector("#app-shell");
const authScreen = document.querySelector("#auth-screen");
const authForm = document.querySelector("#auth-form");
const authLoading = document.querySelector("#auth-loading");
const authTitle = document.querySelector("#auth-title");
const authCopy = document.querySelector("#auth-copy");
const authUsername = document.querySelector("#auth-username");
const authPassword = document.querySelector("#auth-password");
const authError = document.querySelector("#auth-error");
const authSubmit = document.querySelector("#auth-submit");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const messageList = document.querySelector("#message-list");
const welcome = document.querySelector("#welcome");
const errorBanner = document.querySelector("#error-banner");
const attachButton = document.querySelector("#attach-files");
const fileInput = document.querySelector("#file-input");
const uploadStatus = document.querySelector("#upload-status");
const speechStatus = document.querySelector("#speech-status");
const voiceInputButton = document.querySelector("#voice-input");
const historyList = document.querySelector("#chat-history");
const mobileHistoryButton = document.querySelector("#mobile-history");
const historyDialog = document.querySelector("#history-dialog");
const mobileHistoryList = document.querySelector("#mobile-chat-history");
const closeHistoryButton = document.querySelector("#close-history");
const accountUsername = document.querySelector("#account-username");
const logoutButtons = [
  document.querySelector("#logout-button"),
  document.querySelector("#mobile-logout"),
];
const newChatButtons = [
  document.querySelector("#new-chat"),
  document.querySelector("#mobile-new-chat"),
];

const CHAT_STORAGE_KEY = "hathes.conversations.v1";
const ACTIVE_CHAT_STORAGE_KEY = "hathes.activeConversation.v1";
const history = [];
let conversations = [];
let activeConversationId = null;
let isAuthenticated = false;
let conversationSaveQueue = Promise.resolve();
let isSending = false;
let isUploading = false;
let speechRequestId = 0;
let voiceRecognition = null;
let isListening = false;

function loadLegacyConversations() {
  try {
    const stored = JSON.parse(localStorage.getItem(CHAT_STORAGE_KEY) || "[]");
    if (!Array.isArray(stored)) return [];
    return stored.filter((conversation) =>
      conversation
      && typeof conversation.id === "string"
      && typeof conversation.title === "string"
      && Number.isFinite(conversation.updatedAt)
      && Array.isArray(conversation.messages)
      && conversation.messages.every((message) =>
        message
        && ["user", "assistant"].includes(message.role)
        && typeof message.content === "string",
      ),
    );
  } catch {
    return [];
  }
}

function loadActiveConversationId() {
  try {
    return localStorage.getItem(ACTIVE_CHAT_STORAGE_KEY);
  } catch {
    return null;
  }
}

function rememberActiveConversation(conversationId) {
  try {
    localStorage.setItem(
      ACTIVE_CHAT_STORAGE_KEY,
      conversationId || "new",
    );
  } catch {
    errorBanner.textContent =
      "This browser couldn't remember the selected conversation.";
    errorBanner.hidden = false;
  }
}

function saveConversations() {
  try {
    conversations.sort((first, second) => second.updatedAt - first.updatedAt);
    conversations = conversations.slice(0, 40);
  } catch {
    errorBanner.textContent = "Could not prepare this conversation to save.";
    errorBanner.hidden = false;
    return;
  }
  renderConversationLists();
  const conversation = getActiveConversation();
  if (!isAuthenticated || !conversation) return;

  const snapshot = JSON.stringify(conversation);
  conversationSaveQueue = conversationSaveQueue.then(async () => {
    const response = await authenticatedFetch("/api/chats", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation: JSON.parse(snapshot) }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not save this conversation.");
    errorBanner.hidden = true;
  }).catch((error) => {
    errorBanner.textContent = error instanceof Error
      ? error.message
      : "Could not save this conversation.";
    errorBanner.hidden = false;
  });
}

function renderConversationLists() {
  for (const list of [historyList, mobileHistoryList]) {
    list.replaceChildren();
    if (!conversations.length) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "Your conversations will appear here.";
      list.append(empty);
      continue;
    }

    for (const conversation of conversations) {
      const entry = document.createElement("div");
      entry.className = "history-entry";
      const button = document.createElement("button");
      button.className = "history-item";
      button.type = "button";
      button.classList.toggle(
        "active",
        conversation.id === activeConversationId,
      );
      button.setAttribute("aria-current",
        conversation.id === activeConversationId ? "true" : "false");
      button.addEventListener("click", () => {
        if (openConversation(conversation.id) && historyDialog.open) {
          historyDialog.close();
        }
      });

      const title = document.createElement("span");
      title.className = "history-item-title";
      title.textContent = conversation.title;
      button.append(title);
      const deleteButton = document.createElement("button");
      deleteButton.className = "history-delete";
      deleteButton.type = "button";
      deleteButton.setAttribute(
        "aria-label",
        `Delete conversation: ${conversation.title}`,
      );
      deleteButton.textContent = "×";
      deleteButton.addEventListener("click", () => {
        deleteConversation(conversation.id);
      });
      entry.append(button, deleteButton);
      list.append(entry);
    }
  }
}

function getActiveConversation() {
  return conversations.find(
    (conversation) => conversation.id === activeConversationId,
  );
}

async function deleteConversation(conversationId) {
  try {
    const response = await authenticatedFetch(
      `/api/chats/${encodeURIComponent(conversationId)}`,
      { method: "DELETE" },
    );
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not delete this conversation.");
  } catch (error) {
    errorBanner.textContent = error instanceof Error
      ? error.message
      : "Could not delete this conversation.";
    errorBanner.hidden = false;
    return;
  }

  conversations = conversations.filter(
    (conversation) => conversation.id !== conversationId,
  );
  if (activeConversationId === conversationId) {
    activeConversationId = null;
    rememberActiveConversation(null);
    history.length = 0;
    messageList.replaceChildren();
    uploadStatus.textContent = "";
    welcome.hidden = false;
  }
  renderConversationLists();
}

function persistMessage(message) {
  const conversation = getActiveConversation();
  if (!conversation) return;
  conversation.messages.push(message);
  conversation.messages = conversation.messages.slice(-80);
  conversation.updatedAt = Date.now();
  saveConversations();
}

function updateFileStatus(sources) {
  const files = sources
    .filter((source) => source.kind === "file")
    .map((source) => source.label);
  uploadStatus.textContent = files.length
    ? `Files used in this answer: ${files.join(", ")}`
    : "No uploaded files were used in this answer.";
}

function showAuthentication({ setupRequired, error = "" }) {
  isAuthenticated = false;
  appShell.hidden = true;
  authScreen.hidden = false;
  authLoading.hidden = true;
  authForm.hidden = false;
  authTitle.textContent = setupRequired ? "Create your account" : "Welcome back";
  authCopy.textContent = setupRequired
    ? "Create a local account to start chatting. You’ll use it to return to your saved conversations."
    : "Sign in to continue to your saved conversations.";
  authSubmit.textContent = setupRequired ? "Create account" : "Sign in";
  authPassword.autocomplete = setupRequired ? "new-password" : "current-password";
  authError.textContent = error;
  authError.hidden = !error;
  authPassword.value = "";
  conversations = [];
  activeConversationId = null;
  history.length = 0;
  messageList.replaceChildren();
  renderConversationLists();
}

function showAuthenticatedApp(username) {
  isAuthenticated = true;
  authScreen.hidden = true;
  appShell.hidden = false;
  accountUsername.textContent = username;
}

async function authenticatedFetch(url, options = {}) {
  const response = await fetch(url, options);
  if (response.status === 401) {
    showAuthentication({
      setupRequired: false,
      error: "Your session expired. Sign in again to continue.",
    });
  }
  return response;
}

async function migrateLegacyConversations() {
  const legacyConversations = loadLegacyConversations();
  for (const conversation of legacyConversations) {
    const response = await authenticatedFetch("/api/chats", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Could not move old chats into your account.");
    }
  }
  if (legacyConversations.length) {
    localStorage.removeItem(CHAT_STORAGE_KEY);
  }
}

async function loadServerConversations() {
  const response = await authenticatedFetch("/api/chats");
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Could not load your saved chats.");
  if (!Array.isArray(result.conversations)) {
    throw new Error("The saved chat list returned an invalid response.");
  }
  conversations = result.conversations;
  renderConversationLists();

  const rememberedId = loadActiveConversationId();
  const selected = conversations.find((item) => item.id === rememberedId)
    || conversations[0];
  if (selected) openConversation(selected.id);
  else resetChat();
}

async function showAuthenticatedAndLoad(username) {
  showAuthenticatedApp(username);
  try {
    await migrateLegacyConversations();
  } catch (error) {
    errorBanner.textContent = error instanceof Error
      ? error.message
      : "Could not move older chats into your account.";
    errorBanner.hidden = false;
  }
  try {
    await loadServerConversations();
  } catch (error) {
    errorBanner.textContent = error instanceof Error
      ? error.message
      : "Could not load your saved chats.";
    errorBanner.hidden = false;
  }
}

async function checkAuthentication() {
  try {
    const response = await fetch("/api/auth/status");
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not check your account.");
    if (result.authenticated && typeof result.username === "string") {
      await showAuthenticatedAndLoad(result.username);
      return;
    }
    showAuthentication({
      setupRequired: Boolean(result.setup_required),
      error: result.setup_required
        ? ""
        : "Your session expired. Sign in again to continue.",
    });
  } catch (error) {
    showAuthentication({
      setupRequired: false,
      error: error instanceof Error
        ? error.message
        : "Could not connect to the local Hathes app.",
    });
  }
}

async function submitAuthentication(event) {
  event.preventDefault();
  authError.hidden = true;
  authSubmit.disabled = true;
  const action = authTitle.textContent === "Create your account"
    ? "signup"
    : "login";

  try {
    const response = await fetch(`/api/auth/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: authUsername.value.trim(),
        password: authPassword.value,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not sign in.");
    authPassword.value = "";
    await showAuthenticatedAndLoad(result.username);
  } catch (error) {
    authError.textContent = error instanceof Error
      ? error.message
      : "Could not sign in to the local Hathes app.";
    authError.hidden = false;
  } finally {
    authSubmit.disabled = false;
  }
}

async function signOut() {
  try {
    const response = await fetch("/api/auth/logout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    if (!response.ok && response.status !== 401) {
      const result = await response.json();
      throw new Error(result.error || "Could not sign out.");
    }
    showAuthentication({ setupRequired: false });
    authUsername.value = "";
    authUsername.focus();
  } catch (error) {
    errorBanner.textContent = error instanceof Error
      ? error.message
      : "Could not sign out.";
    errorBanner.hidden = false;
  }
}

function setListening(listening) {
  isListening = listening;
  voiceInputButton.classList.toggle("listening", listening);
  voiceInputButton.setAttribute(
    "aria-label",
    listening ? "Stop voice input" : "Ask by voice",
  );
  voiceInputButton.title = listening ? "Stop listening" : "Ask by voice";
  voiceInputButton.querySelector("span").textContent =
    listening ? "Listening…" : "Speak";
}

function startVoiceInput() {
  const Recognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Recognition) {
    speechStatus.textContent =
      "Voice typing isn't available in this VS Code preview. Open Hathes in Chrome or Edge, allow microphone access, and try Speak again.";
    speechStatus.hidden = false;
    return;
  }

  if (isListening) {
    voiceRecognition?.stop();
    return;
  }
  if (isSending || isUploading) return;

  const recognition = new Recognition();
  voiceRecognition = recognition;
  recognition.lang = navigator.language || "en-US";
  recognition.interimResults = true;
  recognition.continuous = false;
  let transcript = "";

  recognition.onstart = () => {
    setListening(true);
    speechStatus.textContent =
      "Listening… Your browser's speech-recognition service may process your voice.";
    speechStatus.hidden = false;
  };
  recognition.onresult = (event) => {
    transcript = Array.from(event.results)
      .map((result) => result[0].transcript)
      .join("")
      .trim();
    input.value = transcript;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  };
  recognition.onerror = (event) => {
    const messages = {
      "audio-capture": "No microphone was found. Connect a microphone and try again.",
      "no-speech": "I didn't hear anything. Check your microphone and try again.",
      "not-allowed":
        "Microphone access was denied. Allow it in your browser's site settings, then try again.",
      "service-not-allowed":
        "The browser blocked its speech-recognition service. Check browser permissions and try again.",
      network:
        "The browser couldn't connect to its online speech-recognition service. Check your internet connection and try again.",
    };
    speechStatus.textContent =
      messages[event.error] || `Voice input failed (${event.error}). You can type your question instead.`;
    speechStatus.hidden = false;
  };
  recognition.onend = () => {
    setListening(false);
    if (voiceRecognition === recognition) voiceRecognition = null;
    if (transcript) {
      speechStatus.textContent = "Voice captured. Review your question, then press Send.";
      speechStatus.hidden = false;
      input.focus();
    }
  };

  speechStatus.hidden = true;
  try {
    recognition.start();
  } catch {
    setListening(false);
    voiceRecognition = null;
    speechStatus.textContent =
      "Could not start voice input. Check microphone permission and try again.";
    speechStatus.hidden = false;
  }
}

function stopSpeaking() {
  if ("speechSynthesis" in window) {
    speechRequestId += 1;
    window.speechSynthesis.cancel();
  }
}

async function getSpeechVoices(synthesis) {
  const voices = synthesis.getVoices();
  if (voices.length) return voices;

  return new Promise((resolve) => {
    let timeout;
    const finish = (availableVoices) => {
      window.clearTimeout(timeout);
      synthesis.removeEventListener?.("voiceschanged", handleVoicesChanged);
      resolve(availableVoices);
    };
    const handleVoicesChanged = () => {
      const availableVoices = synthesis.getVoices();
      if (availableVoices.length) finish(availableVoices);
    };

    synthesis.addEventListener?.("voiceschanged", handleVoicesChanged);
    timeout = window.setTimeout(() => finish(synthesis.getVoices()), 3000);
  });
}

function chooseSpeechVoice(voices) {
  const preferredLanguage = navigator.language?.toLowerCase();
  const googleVoices = voices.filter((voice) => /google/i.test(voice.name));
  const languageMatches = (voice) =>
    preferredLanguage && voice.lang.toLowerCase().startsWith(preferredLanguage);
  const googleVoice = googleVoices.find(languageMatches) || googleVoices[0];
  if (googleVoice) return { voice: googleVoice, isGoogle: true };

  const fallbackVoice =
    voices.find(languageMatches) || voices.find((voice) => voice.default) || voices[0];
  return { voice: fallbackVoice, isGoogle: false };
}

async function speakAnswer(text) {
  if (
    typeof window.speechSynthesis?.speak !== "function"
    || typeof window.speechSynthesis.getVoices !== "function"
    || typeof window.SpeechSynthesisUtterance !== "function"
  ) {
    speechStatus.textContent =
      "This browser does not support spoken answers. The answer is shown as text.";
    speechStatus.hidden = false;
    return;
  }

  try {
    const requestId = speechRequestId;
    const synthesis = window.speechSynthesis;
    const voices = await getSpeechVoices(synthesis);
    if (requestId !== speechRequestId) return;

    const { voice, isGoogle } = chooseSpeechVoice(voices);
    if (!isGoogle) {
      const fallbackName = voice?.name || "the browser's default voice";
      speechStatus.textContent =
        `A Google voice isn't available in this browser. Using ${fallbackName}.`;
      speechStatus.hidden = false;
    } else {
      speechStatus.textContent = "";
      speechStatus.hidden = true;
    }

    const utterance = new window.SpeechSynthesisUtterance(
      text.replace(/[`*_#]/g, "").replace(/\s+/g, " ").trim(),
    );
    utterance.lang = navigator.language || "en-US";
    if (voice) utterance.voice = voice;
    utterance.onerror = (event) => {
      if (event.error !== "canceled" && event.error !== "interrupted") {
        speechStatus.textContent =
          "Your answer is shown above, but this device could not read it aloud.";
        speechStatus.hidden = false;
      }
    };
    synthesis.speak(utterance);
  } catch {
    speechStatus.textContent =
      "Your answer is shown above, but this device could not read it aloud.";
    speechStatus.hidden = false;
  }
}

function appendMessage(
  role,
  text,
  {
    general = false,
    sources = [],
    wordCode = null,
    wordBreakdown = null,
  } = {},
) {
  const article = document.createElement("article");
  article.className = `chat-message ${role}`;

  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = "H";
    avatar.setAttribute("aria-hidden", "true");
    article.append(avatar);
  }

  const content = document.createElement("div");
  content.className = "message-content";
  const name = document.createElement("div");
  name.className = "message-name";
  name.textContent = role === "assistant" ? "Hathes" : "You";
  content.append(name);

  if (general) {
    const badge = document.createElement("div");
    badge.className = "answer-general";
    badge.textContent = "General answer · no matching sources";
    content.append(badge);
  }

  const message = document.createElement("div");
  message.className = "message-text";
  message.textContent = text;
  content.append(message);

  if (role === "user" && wordCode) {
    const code = document.createElement("div");
    code.className = "word-code";
    code.textContent = `Letter code: ${wordCode}`;
    if (wordBreakdown) code.title = wordBreakdown;
    content.append(code);
  }

  if (sources.length) {
    const section = document.createElement("section");
    section.className = "sources";
    const heading = document.createElement("div");
    heading.className = "sources-heading";
    heading.innerHTML = '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M6.7 9.3a2.2 2.2 0 0 0 3.1 0l2.4-2.4a2.2 2.2 0 0 0-3.1-3.1L7.7 5.2m1.6 1.5a2.2 2.2 0 0 0-3.1 0L3.8 9.1a2.2 2.2 0 1 0 3.1 3.1l1.4-1.4" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg> Sources';
    const list = document.createElement("div");
    list.className = "source-list";
    for (const source of sources) {
      const chip = ["web", "dictionary"].includes(source.kind)
        && isSafeWebUrl(source.url)
        ? document.createElement("a")
        : document.createElement("span");
      chip.className = "source-chip";
      if (chip instanceof HTMLAnchorElement) {
        chip.href = source.url;
        chip.target = "_blank";
        chip.rel = "noopener noreferrer";
      }
      const icon = document.createElement("span");
      icon.setAttribute("aria-hidden", "true");
      icon.textContent = source.kind === "web"
        ? "↗"
        : source.kind === "dictionary" ? "Aa" : "▤";
      const label = document.createElement("span");
      label.textContent = source.label;
      chip.append(icon, label);
      list.append(chip);
    }
    section.append(heading, list);
    content.append(section);
  }

  article.append(content);
  messageList.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
  return article;
}

function createConversation(firstMessage) {
  const conversation = {
    id: crypto.randomUUID(),
    title: firstMessage.slice(0, 52),
    updatedAt: Date.now(),
    messages: [],
  };
  conversations.unshift(conversation);
  activeConversationId = conversation.id;
  rememberActiveConversation(conversation.id);
  saveConversations();
}

function openConversation(conversationId) {
  const conversation = conversations.find((item) => item.id === conversationId);
  if (!conversation || isSending) return false;

  if (isListening) voiceRecognition?.stop();
  stopSpeaking();
  activeConversationId = conversation.id;
  rememberActiveConversation(conversation.id);
  history.length = 0;
  messageList.replaceChildren();
  speechStatus.hidden = true;
  errorBanner.hidden = true;
  welcome.hidden = true;
  input.value = "";
  input.style.height = "auto";
  for (const item of conversation.messages) {
    const sources = Array.isArray(item.sources) ? item.sources : [];
    appendMessage(item.role, item.content, {
      general: item.general,
      sources,
      wordCode: item.wordCode,
      wordBreakdown: item.wordBreakdown,
    });
    if (item.context !== false && ["user", "assistant"].includes(item.role)) {
      history.push({ role: item.role, content: item.content });
    }
  }

  const lastAnswer = [...conversation.messages]
    .reverse()
    .find((item) => item.role === "assistant" && Array.isArray(item.sources));
  uploadStatus.textContent = "";
  if (lastAnswer) updateFileStatus(lastAnswer.sources);
  renderConversationLists();
  return true;
}

function isSafeWebUrl(value) {
  try {
    return new URL(value).protocol === "https:" || new URL(value).protocol === "http:";
  } catch {
    return false;
  }
}

function showTyping() {
  const article = document.createElement("article");
  article.className = "chat-message assistant";
  article.id = "typing-indicator";
  article.innerHTML = '<div class="message-avatar" aria-hidden="true">H</div><div class="message-content"><div class="message-name">Hathes</div><div class="typing-dots" role="status" aria-label="Hathes is thinking"><span></span><span></span><span></span></div></div>';
  messageList.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function setBusy(busy) {
  isSending = busy;
  sendButton.disabled = busy || isUploading;
  voiceInputButton.disabled = busy || isUploading;
  sendButton.querySelector("span").textContent = busy ? "Thinking" : "Send";
  input.disabled = busy;
}

async function encodeFile(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  const chunkSize = 32_768;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return {
    name: file.name,
    content: btoa(binary),
  };
}

async function uploadSelectedFiles(files) {
  if (!files.length || isUploading || isSending) return;

  isUploading = true;
  attachButton.disabled = true;
  sendButton.disabled = true;
  uploadStatus.classList.remove("error");
  uploadStatus.textContent = `Reading ${files.length} file${files.length === 1 ? "" : "s"}…`;
  errorBanner.hidden = true;

  try {
    const encodedFiles = await Promise.all(files.map(encodeFile));
    const response = await authenticatedFetch("/api/files", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ files: encodedFiles }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not add these files.");
    uploadStatus.textContent = `Added ${files.map((file) => file.name).join(", ")}.`;
    fileInput.value = "";
  } catch (error) {
    uploadStatus.classList.add("error");
    uploadStatus.textContent = error instanceof Error
      ? error.message
      : "Could not add these files.";
  } finally {
    isUploading = false;
    attachButton.disabled = false;
    sendButton.disabled = isSending;
  }
}

async function sendMessage(rawMessage) {
  const message = rawMessage.trim();
  if (!message || isSending || isUploading) return;

  if (!activeConversationId) createConversation(message);
  if (isListening) voiceRecognition?.stop();
  stopSpeaking();
  speechStatus.hidden = true;
  errorBanner.hidden = true;
  welcome.hidden = true;
  const userMessage = appendMessage("user", message);
  const userTurn = { role: "user", content: message };
  history.push(userTurn);
  persistMessage(userTurn);
  input.value = "";
  input.style.height = "auto";
  setBusy(true);
  showTyping();

  try {
    const response = await authenticatedFetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        history: history.slice(0, -1).slice(-8),
        web_search: true,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Something went wrong.");

    document.querySelector("#typing-indicator")?.remove();
    appendMessage("assistant", result.answer, {
      general: result.general,
      sources: result.sources,
    });
    const sources = Array.isArray(result.sources) ? result.sources : [];
    updateFileStatus(sources);
    speakAnswer(result.answer);
    if (result.word_code) {
      userTurn.wordCode = result.word_code;
      userTurn.wordBreakdown = result.word_breakdown;
      saveConversations();
      const code = document.createElement("div");
      code.className = "word-code";
      code.textContent = `Letter code: ${result.word_code}`;
      if (result.word_breakdown) code.title = result.word_breakdown;
      userMessage.querySelector(".message-content")?.append(code);
    }
    persistMessage({
      role: "assistant",
      content: result.answer,
      general: result.general,
      sources,
    });
    history.push({ role: "assistant", content: result.answer });
    if (result.warning) {
      errorBanner.textContent = result.warning;
      errorBanner.hidden = false;
    }
  } catch (error) {
    document.querySelector("#typing-indicator")?.remove();
    userTurn.context = false;
    if (history.at(-1) === userTurn) history.pop();
    saveConversations();
    errorBanner.textContent = error instanceof Error
      ? error.message
      : "Could not reach Hathes. Check that the local app is still running.";
    errorBanner.hidden = false;
    const failureMessage = error instanceof Error
      ? error.message
      : "Could not reach Hathes. Check that the local app is still running.";
    appendMessage("assistant", failureMessage);
    persistMessage({
      role: "assistant",
      content: failureMessage,
      sources: [],
      context: false,
    });
  } finally {
    setBusy(false);
    input.focus();
  }
}

function resetChat() {
  if (isSending) return;
  stopSpeaking();
  if (isListening) voiceRecognition?.stop();
  activeConversationId = null;
  rememberActiveConversation(null);
  history.length = 0;
  messageList.replaceChildren();
  uploadStatus.textContent = "";
  speechStatus.hidden = true;
  errorBanner.hidden = true;
  welcome.hidden = false;
  input.value = "";
  input.style.height = "auto";
  renderConversationLists();
  input.focus();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(input.value);
});

authForm.addEventListener("submit", submitAuthentication);
logoutButtons.forEach((button) => button.addEventListener("click", signOut));

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll(".suggestion-card").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt || ""));
});

newChatButtons.forEach((button) => button?.addEventListener("click", resetChat));
mobileHistoryButton.addEventListener("click", () => {
  renderConversationLists();
  historyDialog.showModal();
});
closeHistoryButton.addEventListener("click", () => historyDialog.close());
historyDialog.addEventListener("click", (event) => {
  if (event.target === historyDialog) historyDialog.close();
});
attachButton.addEventListener("click", () => fileInput.click());
voiceInputButton.addEventListener("click", startVoiceInput);
fileInput.addEventListener("change", () => {
  uploadSelectedFiles(Array.from(fileInput.files || []));
});
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    resetChat();
  }
});

renderConversationLists();
checkAuthentication();
