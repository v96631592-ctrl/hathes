const form = document.querySelector("#chat-form");
const appShell = document.querySelector("#app-shell");
const landingPage = document.querySelector("#landing-page");
const landingNotice = document.querySelector("#landing-notice");
const landingAuthButtons = document.querySelectorAll(".landing-page [data-auth-mode]");
const authScreen = document.querySelector("#auth-screen");
const authBackButton = document.querySelector("#auth-back");
const authSwitchButton = document.querySelector("#auth-switch");
const authForm = document.querySelector("#auth-form");
const authLoading = document.querySelector("#auth-loading");
const authTitle = document.querySelector("#auth-title");
const authCopy = document.querySelector("#auth-copy");
const authUsername = document.querySelector("#auth-username");
const authUsernameLabel = document.querySelector("#auth-username-label");
const authInvitationFields = document.querySelector("#auth-invitation-fields");
const authEmail = document.querySelector("#auth-email");
const authInvitationCodeField = document.querySelector("#auth-invitation-code-field");
const authInvitationCode = document.querySelector("#auth-invitation-code");
const authPassword = document.querySelector("#auth-password");
const authPasswordLabel = document.querySelector('label[for="auth-password"]');
const authError = document.querySelector("#auth-error");
const authSubmit = document.querySelector("#auth-submit");
const adminDashboardButton = document.querySelector("#admin-dashboard-button");
const adminDashboard = document.querySelector("#admin-dashboard");
const adminDashboardBack = document.querySelector("#admin-dashboard-back");
const adminDashboardError = document.querySelector("#admin-dashboard-error");
const chatWorkspace = document.querySelector("#chat-workspace");
const adminInviteForm = document.querySelector("#admin-invite-form");
const adminInviteEmail = document.querySelector("#admin-invite-email");
const adminInviteResult = document.querySelector("#admin-invite-result");
const adminInviteError = document.querySelector("#admin-invite-error");
const adminInvitationList = document.querySelector("#admin-invitation-list");
const adminMemberList = document.querySelector("#admin-member-list");
const adminMemberStatus = document.querySelector("#admin-member-status");
const adminMemberError = document.querySelector("#admin-member-error");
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
const stopSpeakingButton = document.querySelector("#stop-speaking");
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
const CODE_FILENAME_BY_LANGUAGE = {
  bash: "script.sh",
  c: "main.c",
  "c#": "Program.cs",
  "c++": "main.cpp",
  css: "styles.css",
  go: "main.go",
  html: "index.html",
  java: "Main.java",
  javascript: "index.js",
  js: "index.js",
  json: "data.json",
  kotlin: "Main.kt",
  php: "index.php",
  python: "main.py",
  py: "main.py",
  ruby: "main.rb",
  rust: "main.rs",
  sh: "script.sh",
  sql: "query.sql",
  swift: "main.swift",
  typescript: "index.ts",
  ts: "index.ts",
};
const history = [];
let conversations = [];
let activeConversationId = null;
let isAuthenticated = false;
let isAdmin = false;
let setupRequired = false;
let invitation = null;
let authMode = "login";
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

function showLanding(error = "") {
  landingPage.hidden = false;
  authScreen.hidden = true;
  appShell.hidden = true;
  adminDashboard.hidden = true;
  chatWorkspace.hidden = false;
  landingNotice.textContent = error;
  landingNotice.hidden = !error;
}

function openAuthentication(requestedMode) {
  const mode = requestedMode === "signup" ? "signup" : "login";
  showAuthentication({ mode });
}

function showAuthentication({ mode = "login", error = "" }) {
  isAuthenticated = false;
  isAdmin = false;
  adminDashboardButton.hidden = true;
  authMode = mode;
  landingPage.hidden = true;
  appShell.hidden = true;
  authScreen.hidden = false;
  authLoading.hidden = true;
  authForm.hidden = false;
  const isSignup = mode === "signup";
  authTitle.textContent = isSignup ? "Create your account" : "Welcome back";
  authCopy.textContent = isSignup
    ? setupRequired
      ? "Set up the site owner account. You can invite people after signing in."
      : "Enter the invited email and one-time code shared by the site admin."
    : "Sign in to continue to your saved conversations.";
  authUsernameLabel.textContent = isSignup ? "Your name" : "Name or email";
  authPasswordLabel.textContent = isSignup ? "Make a password" : "Password";
  authUsername.autocomplete = isSignup ? "name" : "username";
  authInvitationFields.hidden = !isSignup;
  authEmail.required = isSignup;
  authInvitationCodeField.hidden = !isSignup || setupRequired;
  authInvitationCode.required = isSignup && !setupRequired;
  authSubmit.textContent = isSignup ? "Create account" : "Sign in";
  authPassword.autocomplete = isSignup ? "new-password" : "current-password";
  authSwitchButton.textContent = isSignup
    ? "Already have an account? Sign in"
    : "Have an invitation code? Create an account";
  authSwitchButton.dataset.authMode = isSignup ? "login" : "signup";
  authError.textContent = error;
  authError.hidden = !error;
  authEmail.value = isSignup ? invitation?.email || "" : "";
  authInvitationCode.value = isSignup ? invitation?.code || "" : "";
  authPassword.value = "";
  conversations = [];
  activeConversationId = null;
  history.length = 0;
  messageList.replaceChildren();
  renderConversationLists();
}

function showAuthenticatedApp(username, admin = false) {
  isAuthenticated = true;
  isAdmin = admin;
  authMode = "login";
  landingPage.hidden = true;
  authScreen.hidden = true;
  appShell.hidden = false;
  adminDashboard.hidden = true;
  chatWorkspace.hidden = false;
  adminDashboardButton.hidden = !isAdmin;
  adminDashboardButton.textContent = "Admin dashboard";
  accountUsername.textContent = username;
}

async function authenticatedFetch(url, options = {}) {
  const response = await fetch(url, options);
  if (response.status === 401) {
    showAuthentication({
      mode: "login",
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

async function showAuthenticatedAndLoad(username, admin = false) {
  showAuthenticatedApp(username, admin);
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
    setupRequired = Boolean(result.setup_required);
    invitation = null;
    if (result.authenticated && typeof result.username === "string") {
      await showAuthenticatedAndLoad(result.username, result.is_admin === true);
      return;
    }
    let landingError = "";
    if (!setupRequired) {
      const invitationParams = new URLSearchParams(window.location.hash.slice(1));
      const email = invitationParams.get("email");
      const code = invitationParams.get("code");
      if (invitationParams.get("invite") === "1" && email && code) {
        const invitationResponse = await fetch("/api/auth/invitation", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, invitation_code: code }),
        });
        const invitationResult = await invitationResponse.json();
        if (!invitationResponse.ok) {
          throw new Error(invitationResult.error || "Could not verify the invitation.");
        }
        if (invitationResult.valid === true) {
          invitation = { email, code };
        } else {
          landingError = "This invitation link is invalid or has expired. Ask the site admin for a new one.";
        }
      }
    }
    showLanding(landingError);
  } catch (error) {
    showLanding(error instanceof Error
      ? error.message
      : "Could not connect to the local Hathes app.");
  }
}

async function submitAuthentication(event) {
  event.preventDefault();
  authError.hidden = true;
  authSubmit.disabled = true;
  const action = authMode;

  try {
    const body = {
      username: authUsername.value.trim(),
      password: authPassword.value,
    };
    if (action === "signup") {
      body.email = authEmail.value.trim();
      body.invitation_code = authInvitationCode.value.trim();
    }
    const response = await fetch(`/api/auth/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not sign in.");
    authPassword.value = "";
    if (action === "signup") {
      setupRequired = false;
      invitation = null;
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
    }
    await showAuthenticatedAndLoad(result.username, result.is_admin === true);
  } catch (error) {
    authError.textContent = error instanceof Error
      ? error.message
      : "Could not sign in to the local Hathes app.";
    authError.hidden = false;
  } finally {
    authSubmit.disabled = false;
  }
}

function setMetric(id, value) {
  const metric = document.querySelector(id);
  metric.textContent = Number.isFinite(Number(value))
    ? Number(value).toLocaleString()
    : "—";
}

function showAdminError(message) {
  adminDashboardError.textContent = message;
  adminDashboardError.hidden = !message;
}

async function loadAdminDashboard() {
  showAdminError("");
  const response = await authenticatedFetch("/api/admin/dashboard");
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || "Could not load the admin dashboard.");
  }
  setMetric("#metric-visitors", result.visitors);
  setMetric("#metric-visitors-today", result.visitors_today);
  setMetric("#metric-page-views", result.page_views);
  setMetric("#metric-page-views-today", result.page_views_today);
  setMetric("#metric-accounts", result.accounts);
  renderAdminMembers(result.members);
  renderAdminInvitations(result.invitations);
}

function renderAdminMembers(members) {
  adminMemberList.replaceChildren();
  if (!Array.isArray(members) || members.length === 0) {
    const empty = document.createElement("p");
    empty.className = "admin-empty-invitations";
    empty.textContent = "No accounts yet.";
    adminMemberList.append(empty);
    return;
  }

  members.forEach((member) => {
    const row = document.createElement("div");
    row.className = "admin-member";
    const identity = document.createElement("div");
    identity.className = "admin-member-identity";
    identity.textContent = member.email
      ? `${member.username} · ${member.email}`
      : member.username;
    const role = document.createElement("small");
    role.className = "admin-member-role";
    role.textContent = member.is_admin ? "Administrator" : "Member";
    identity.append(role);
    row.append(identity);

    if (!member.is_admin) {
      const grantButton = document.createElement("button");
      grantButton.className = "admin-grant-admin";
      grantButton.type = "button";
      grantButton.textContent = "Grant admin";
      grantButton.addEventListener("click", () => {
        grantAdminAccess(member, grantButton);
      });
      row.append(grantButton);
    }
    adminMemberList.append(row);
  });
}

function renderAdminInvitations(invitations) {
  adminInvitationList.replaceChildren();
  if (!Array.isArray(invitations) || invitations.length === 0) {
    const empty = document.createElement("p");
    empty.className = "admin-empty-invitations";
    empty.textContent = "No pending invitations.";
    adminInvitationList.append(empty);
    return;
  }

  invitations.forEach((invitation) => {
    const row = document.createElement("div");
    row.className = "admin-invitation";
    const identity = document.createElement("div");
    identity.className = "admin-invitation-email";
    identity.append(document.createTextNode(invitation.email));
    const date = document.createElement("small");
    date.className = "admin-invitation-date";
    date.textContent = `Invited ${new Date(
      Number(invitation.created_at) * 1000,
    ).toLocaleString()}`;
    identity.append(date);

    const removeButton = document.createElement("button");
    removeButton.className = "admin-remove-invitation";
    removeButton.type = "button";
    removeButton.textContent = "Remove";
    removeButton.addEventListener("click", () => {
      removeAdminInvitation(invitation.email);
    });
    row.append(identity, removeButton);
    adminInvitationList.append(row);
  });
}

async function grantAdminAccess(member, button) {
  if (!window.confirm(
    `Give ${member.username} admin access? They will be able to manage invitations and view site traffic.`,
  )) return;
  adminMemberError.hidden = true;
  adminMemberStatus.hidden = true;
  button.disabled = true;
  try {
    const response = await authenticatedFetch("/api/admin/members/admin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ account_id: member.id }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Could not grant administrator access.");
    }
    adminMemberStatus.textContent =
      `Admin access granted to ${member.username}. Ask them to refresh the website to see the dashboard.`;
    adminMemberStatus.hidden = false;
    await loadAdminDashboard();
  } catch (error) {
    adminMemberError.textContent = error instanceof Error
      ? error.message
      : "Could not grant administrator access.";
    adminMemberError.hidden = false;
  } finally {
    button.disabled = false;
  }
}

async function openAdminDashboard() {
  if (!isAdmin) return;
  const opening = adminDashboard.hidden;
  adminDashboard.hidden = !opening;
  chatWorkspace.hidden = opening;
  adminDashboardButton.textContent = opening
    ? "Back to chats"
    : "Admin dashboard";
  if (!opening) return;
  try {
    await loadAdminDashboard();
  } catch (error) {
    showAdminError(error instanceof Error
      ? error.message
      : "Could not load the admin dashboard.");
  }
}

async function submitAdminInvitation(event) {
  event.preventDefault();
  adminInviteError.hidden = true;
  adminInviteResult.hidden = true;
  const submitButton = adminInviteForm.querySelector('button[type="submit"]');
  submitButton.disabled = true;
  try {
    const response = await authenticatedFetch("/api/admin/invitations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: adminInviteEmail.value.trim() }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Could not create the invitation.");
    }
    const invitationUrl = new URL("/", window.location.origin);
    invitationUrl.hash = new URLSearchParams({
      invite: "1",
      email: result.email,
      code: result.code,
    }).toString();
    const invitationLink = document.createElement("a");
    invitationLink.href = invitationUrl.toString();
    invitationLink.textContent = invitationUrl.toString();
    adminInviteResult.replaceChildren(
      document.createTextNode(
        `Invitation created for ${result.email}. Share this private link with them: `,
      ),
      invitationLink,
    );
    adminInviteResult.hidden = false;
    adminInviteForm.reset();
    await loadAdminDashboard();
  } catch (error) {
    adminInviteError.textContent = error instanceof Error
      ? error.message
      : "Could not create the invitation.";
    adminInviteError.hidden = false;
  } finally {
    submitButton.disabled = false;
  }
}

async function removeAdminInvitation(email) {
  adminInviteError.hidden = true;
  try {
    const response = await authenticatedFetch("/api/admin/invitations", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Could not remove the invitation.");
    }
    await loadAdminDashboard();
  } catch (error) {
    adminInviteError.textContent = error instanceof Error
      ? error.message
      : "Could not remove the invitation.";
    adminInviteError.hidden = false;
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
    showLanding();
    authUsername.value = "";
    document.querySelector('[data-auth-mode="login"]')?.focus();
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
  stopSpeakingButton.hidden = true;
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

function getSpokenAnswer(text) {
  return text
    .replace(/^[ \t]*\d+[.)][ \t]+/gm, "")
    .replace(/[`*_#]/g, "")
    .replace(/\s+/g, " ")
    .trim();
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

    const utterance = new window.SpeechSynthesisUtterance(getSpokenAnswer(text));
    utterance.lang = navigator.language || "en-US";
    if (voice) utterance.voice = voice;
    utterance.onstart = () => {
      if (requestId === speechRequestId) stopSpeakingButton.hidden = false;
    };
    utterance.onend = () => {
      if (requestId === speechRequestId) stopSpeakingButton.hidden = true;
    };
    utterance.onerror = (event) => {
      if (requestId === speechRequestId) stopSpeakingButton.hidden = true;
      if (event.error !== "canceled" && event.error !== "interrupted") {
        speechStatus.textContent =
          "Your answer is shown above, but this device could not read it aloud.";
        speechStatus.hidden = false;
      }
    };
    synthesis.speak(utterance);
  } catch {
    stopSpeakingButton.hidden = true;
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
    imageSvg = null,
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
  appendFormattedMessageText(message, text);
  content.append(message);

  if (
    role === "assistant"
    && typeof imageSvg === "string"
    && imageSvg.trimStart().startsWith("<svg")
    && imageSvg.length <= 60_000
  ) {
    const imageUrl = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(imageSvg)}`;
    const figure = document.createElement("figure");
    figure.className = "generated-image";
    const image = document.createElement("img");
    image.src = imageUrl;
    image.alt = "AI-generated illustration";
    const download = document.createElement("a");
    download.href = imageUrl;
    download.download = "hathes-image.svg";
    download.textContent = "Download image";
    figure.append(image, download);
    content.append(figure);
  }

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
      imageSvg: item.image_svg,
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

function appendFormattedMessageText(message, text) {
  const fencedCode = /```([^\n`]*)\r?\n([\s\S]*?)(?:```|$)/g;
  let offset = 0;
  let match;

  while ((match = fencedCode.exec(text))) {
    if (match.index > offset) {
      message.append(document.createTextNode(text.slice(offset, match.index)));
    }

    const source = match[2].replace(/\r?\n$/, "");
    const [languageName, ...metadata] = match[1].trim().split(/\s+/).filter(Boolean);
    const languageLabel = languageName || "Code";
    const filenameMetadata = metadata.find((item) =>
      /(?:\.[A-Za-z0-9]+$)|(?:^(?:filename|title)=)/i.test(item),
    );
    const filename = filenameMetadata
      ? filenameMetadata
        .replace(/^(?:filename|title)=/i, "")
        .replace(/^["']|["']$/g, "")
      : CODE_FILENAME_BY_LANGUAGE[languageLabel.toLowerCase()] || "code.txt";
    const block = document.createElement("section");
    block.className = "code-block";
    const header = document.createElement("div");
    header.className = "code-block-header";
    const language = document.createElement("span");
    language.className = "code-block-language";
    language.textContent = languageLabel;
    const filenameLabel = document.createElement("span");
    filenameLabel.className = "code-block-filename";
    filenameLabel.textContent = filename;
    const copyButton = document.createElement("button");
    copyButton.className = "copy-code";
    copyButton.type = "button";
    copyButton.textContent = "Copy";
    const copyStatus = document.createElement("span");
    copyStatus.className = "copy-code-status";
    copyStatus.setAttribute("role", "status");
    copyStatus.setAttribute("aria-live", "polite");
    copyButton.addEventListener("click", async () => {
      if (!navigator.clipboard?.writeText) {
        copyStatus.textContent = "Clipboard access is unavailable in this browser.";
        return;
      }

      copyButton.disabled = true;
      try {
        await navigator.clipboard.writeText(source);
        copyButton.textContent = "Copied";
        copyStatus.textContent = "Code copied to clipboard.";
      } catch (error) {
        copyStatus.textContent = error instanceof Error
          ? `Could not copy code: ${error.message}`
          : "Could not copy code.";
      } finally {
        copyButton.disabled = false;
      }
    });

    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = source;
    pre.append(code);
    header.append(language, filenameLabel, copyButton, copyStatus);
    block.append(header, pre);
    message.append(block);
    offset = fencedCode.lastIndex;
  }

  if (offset < text.length) {
    message.append(document.createTextNode(text.slice(offset)));
  }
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
      imageSvg: result.image_svg,
    });
    const sources = Array.isArray(result.sources) ? result.sources : [];
    updateFileStatus(sources);
    if (!result.answer.includes("```")) speakAnswer(result.answer);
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
    const assistantMessage = {
      role: "assistant",
      content: result.answer,
      general: result.general,
      sources,
    };
    if (typeof result.image_svg === "string") {
      assistantMessage.image_svg = result.image_svg;
    }
    persistMessage(assistantMessage);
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

stopSpeakingButton.addEventListener("click", stopSpeaking);
authForm.addEventListener("submit", submitAuthentication);
adminDashboardButton.addEventListener("click", openAdminDashboard);
adminDashboardBack.addEventListener("click", () => {
  if (!adminDashboard.hidden) openAdminDashboard();
});
adminInviteForm.addEventListener("submit", submitAdminInvitation);
authSwitchButton.addEventListener("click", () => {
  openAuthentication(authSwitchButton.dataset.authMode || "login");
});
landingAuthButtons.forEach((button) => {
  button.addEventListener("click", () => {
    openAuthentication(button.dataset.authMode || "login");
  });
});
authBackButton.addEventListener("click", () => showLanding());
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
