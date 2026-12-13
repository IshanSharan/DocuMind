
import React, { useMemo, useRef, useState } from "react";
import {
  BrainCircuit,
  Plus,
  MessageSquare,
  Trash2,
  Send,
  PanelLeftClose,
  PanelLeft,
  FileText,
  Sparkles,
  Menu,
  X,
  Upload,
  Search
} from "lucide-react";

import "./App.css";

// Sample conversations for UI preview
const starterChats = [
  {
    id: "sample-1",
    title: "AI vs Machine Learning",
    messages: [
      {
        role: "user",
        content: "What is the difference between AI and machine learning?"
      },
      {
        role: "assistant",
        content:
          "Artificial intelligence is the broader field of building systems that perform tasks associated with intelligence. Machine learning is a subset of AI that learns patterns from data."
      }
    ]
  },
  {
    id: "sample-2",
    title: "Understanding RAG",
    messages: [
      {
        role: "user",
        content: "What is Retrieval-Augmented Generation?"
      },
      {
        role: "assistant",
        content:
          "RAG combines information retrieval with generation. It retrieves relevant information from a knowledge source and gives that context to an LLM when generating an answer."
      }
    ]
  }
];

export default function App() {
  // Chat states
  const [chats, setChats] = useState(starterChats);
  const [activeId, setActiveId] = useState(null);
  const [input, setInput] = useState("");

  // Sidebar states
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [search, setSearch] = useState("");

  // PDF upload states
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);

  const activeChat = chats.find(
    (chat) => chat.id === activeId
  );

  // Search conversations
  const filteredChats = useMemo(
    () =>
      chats.filter((chat) =>
        chat.title.toLowerCase().includes(search.toLowerCase())
      ),
    [chats, search]
  );

  // Create new conversation
  function createChat() {
    const chat = {
      id: crypto.randomUUID(),
      title: "New conversation",
      messages: []
    };

    setChats((current) => [chat, ...current]);
    setActiveId(chat.id);
    setInput("");
    setMobileOpen(false);
    setSelectedFile(null);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  // Delete conversation
  function deleteChat(event, id) {
    event.stopPropagation();

    setChats((current) =>
      current.filter((chat) => chat.id !== id)
    );

    if (activeId === id) {
      setActiveId(null);
    }
  }

  // Select PDF file
  function handleFileChange(event) {
    const file = event.target.files?.[0];

    if (!file) return;

    // Validate PDF format
    if (
      file.type !== "application/pdf" &&
      !file.name.toLowerCase().endsWith(".pdf")
    ) {
      alert("Please select a valid PDF file.");
      event.target.value = "";
      return;
    }

    // Maximum PDF size: 100 MB
    if (file.size > 100 * 1024 * 1024) {
      alert("PDF size should be less than 100 MB.");
      event.target.value = "";
      return;
    }

    setSelectedFile(file);
  }

  // Remove selected PDF
  function removeSelectedFile() {
    setSelectedFile(null);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  // Send chat message (local preview only)
  function sendMessage(event) {
    event.preventDefault();

    const text = input.trim();

    if (!text) return;

    let targetId = activeId;

    if (!targetId) {
      targetId = crypto.randomUUID();
      setActiveId(targetId);
    }

    setChats((current) => {
      const exists = current.some(
        (chat) => chat.id === targetId
      );

      if (exists) {
        return current.map((chat) =>
          chat.id === targetId
            ? {
                ...chat,
                title:
                  chat.messages.length === 0
                    ? text.slice(0, 48)
                    : chat.title,
                messages: [
                  ...chat.messages,
                  { role: "user", content: text }
                ]
              }
            : chat
        );
      }

      return [
        {
          id: targetId,
          title: text.slice(0, 48),
          messages: [
            { role: "user", content: text }
          ]
        },
        ...current
      ];
    });

    setInput("");
  }

  return (
    <div className="app-shell">

      {/* Mobile sidebar background */}
      {mobileOpen && (
        <button
          className="mobile-scrim"
          aria-label="Close menu"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`sidebar ${
          sidebarOpen ? "" : "sidebar-collapsed"
        } ${mobileOpen ? "mobile-open" : ""}`}
      >
        <div className="brand-row">

          <div className="brand-mark">
            <BrainCircuit size={22} />
          </div>

          <span className="brand-name">
            DocuMind <b>AI</b>
          </span>

          <button
            className="icon-btn sidebar-toggle"
            onClick={() => setSidebarOpen(false)}
            aria-label="Collapse sidebar"
          >
            <PanelLeftClose size={18} />
          </button>

          <button
            className="icon-btn mobile-close"
            onClick={() => setMobileOpen(false)}
            aria-label="Close menu"
          >
            <X size={19} />
          </button>

        </div>

        {/* New Chat */}
        <button
          className="new-chat-btn"
          onClick={createChat}
        >
          <Plus size={18} />
          <span>New chat</span>
        </button>

        {/* Search */}
        <label className="search-box">
          <Search size={15} />

          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search conversations"
          />
        </label>

        <div className="section-label">
          <span>RECENT CONVERSATIONS</span>
          <span className="chat-count">{chats.length}</span>
        </div>

        {/* Chat History */}
        <div className="chat-list">

          {filteredChats.length === 0 ? (
            <p className="empty-list">
              No conversations found.
            </p>
          ) : (
            filteredChats.map((chat) => (
              <button
                className={`chat-list-item ${
                  activeId === chat.id ? "active" : ""
                }`}
                key={chat.id}
                onClick={() => {
                  setActiveId(chat.id);
                  setMobileOpen(false);
                  setSelectedFile(null);
                }}
                title={chat.title}
              >
                <MessageSquare size={16} />

                <span className="chat-title">
                  {chat.title}
                </span>

                <span
                  className="delete-wrap"
                  onClick={(event) =>
                    deleteChat(event, chat.id)
                  }
                  role="button"
                  tabIndex={0}
                  aria-label={`Delete ${chat.title}`}
                  onKeyDown={(event) => {
                    if (
                      event.key === "Enter" ||
                      event.key === " "
                    ) {
                      event.preventDefault();
                      deleteChat(event, chat.id);
                    }
                  }}
                >
                  <Trash2 size={14} />
                </span>
              </button>
            ))
          )}

        </div>

        <div className="sidebar-bottom">
          <div className="powered">
            <Sparkles size={15} />
            Powered by RAG
          </div>

          <span>DocuMind AI · Workspace</span>
        </div>
      </aside>

      {/* Main Panel */}
      <main className="main-panel">

        {/* Topbar */}
        <header className="topbar">

          <div className="topbar-left">

            {!sidebarOpen && (
              <button
                className="icon-btn desktop-menu"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
              >
                <PanelLeft size={19} />
              </button>
            )}

            <button
              className="icon-btn mobile-menu"
              onClick={() => setMobileOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={20} />
            </button>

            <div className="breadcrumb">
              <span>Workspace</span>
              <i>/</i>
              <b>
                {activeChat?.title || "New conversation"}
              </b>
            </div>

          </div>

          <div className="topbar-right">
            <span className="online-dot" />
            Local preview
          </div>

        </header>

        {/* Conversation Area */}
        <section className="conversation-area">

          {!activeChat ||
          activeChat.messages.length === 0 ? (

            <div className="welcome">

              <div className="welcome-logo">
                <BrainCircuit size={34} />
              </div>

              <div className="eyebrow">
                <Sparkles size={13} />
                YOUR AI DOCUMENT ASSISTANT
              </div>

              <h1>
                Understand your documents.
                <br />
                <span>Get answers with context.</span>
              </h1>

              <p className="welcome-copy">
                Upload your PDFs, ask questions and
                explore information with an intelligent
                document assistant.
              </p>

              <div className="feature-grid">

                <div className="feature-card">
                  <div className="feature-icon">
                    <FileText size={19} />
                  </div>

                  <b>Document-grounded answers</b>

                  <p>
                    Find information in your uploaded documents.
                  </p>
                </div>

                <div className="feature-card">
                  <div className="feature-icon">
                    <Sparkles size={19} />
                  </div>

                  <b>Context-aware retrieval</b>

                  <p>
                    Explore answers with conversational context.
                  </p>
                </div>

              </div>

              <div className="welcome-note">
                Upload a PDF below to get started.
              </div>

            </div>

          ) : (

            <div className="messages">

              {activeChat.messages.map(
                (message, index) => (
                  <article
                    className={`message-row ${message.role}`}
                    key={`${activeChat.id}-${index}`}
                  >
                    <div
                      className={`avatar ${
                        message.role === "assistant"
                          ? "assistant-avatar"
                          : "user-avatar"
                      }`}
                    >
                      {message.role === "assistant" ? (
                        <BrainCircuit size={18} />
                      ) : (
                        "You"
                      )}
                    </div>

                    <div className="message-main">
                      <b>
                        {message.role === "assistant"
                          ? "DocuMind"
                          : "You"}
                      </b>

                      <p>{message.content}</p>
                    </div>
                  </article>
                )
              )}

              <div className="preview-notice">
                Frontend preview: connect the FastAPI
                backend to receive live AI responses.
              </div>

            </div>

          )}

        </section>

        {/* Chat Composer and PDF Upload */}
        <footer className="composer-area">

          <form
            className="composer"
            onSubmit={sendMessage}
          >

            {/* Hidden PDF input */}
            <input
              type="file"
              accept=".pdf,application/pdf"
              ref={fileInputRef}
              onChange={handleFileChange}
              style={{ display: "none" }}
            />

            {/* Selected PDF display */}
            {selectedFile && (
              <div className="selected-file">

                <FileText size={18} />

                <div className="selected-file-info">
                  <span>{selectedFile.name}</span>
                  <small>
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                  </small>
                </div>

                <button
                  type="button"
                  onClick={removeSelectedFile}
                  aria-label="Remove selected PDF"
                >
                  <X size={16} />
                </button>

              </div>
            )}

            {/* Question input */}
            <textarea
              rows="1"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey
                ) {
                  e.preventDefault();
                  sendMessage(e);
                }
              }}
              placeholder="Ask anything about your documents..."
            />

            <div className="composer-bottom">

              {/* Upload PDF button */}
              <button
                type="button"
                className="composer-hint upload-btn"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={16} />
                Upload PDF
              </button>

              {/* Send button */}
              <button
                className="send-btn"
                type="submit"
                disabled={!input.trim()}
                aria-label="Send message"
              >
                <Send size={17} />
              </button>

            </div>

          </form>

          <p className="disclaimer">
            DocuMind AI can make mistakes. Verify
            important information against your source documents.
          </p>

        </footer>

      </main>
    </div>
  );
}
