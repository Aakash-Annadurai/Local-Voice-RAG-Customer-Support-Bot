/* ═══════════════════════════════════════════════════════════
   Aether AI — Application Logic
   ═══════════════════════════════════════════════════════════ */

(() => {
    "use strict";

    // ── State ──
    const state = {
        conversation: [],
        isRecording: false,
        isProcessing: false,
        mediaRecorder: null,
        audioChunks: [],
        currentAbortController: null,
        isTtsEnabled: true,
        activeAudio: null,
    };

    // ── DOM ──
    const $ = (sel) => document.querySelector(sel);
    const els = {
        chatArea: $("#chat-area"),
        conversation: $("#conversation"),
        welcomeCard: $("#welcome-card"),
        queryForm: $("#query-form"),
        queryInput: $("#query-input"),
        sendBtn: $("#send-btn"),
        recordBtn: $("#record-btn"),
        mobileMicBtn: $("#mobile-mic-btn"),
        stopBtn: $("#stop-btn"),
        ttsBtn: $("#tts-btn"),
        ttsIcon: $("#tts-icon"),
        statusChip: $("#status-chip"),
        statusText: $("#status-text"),
        latencyStrip: $("#latency-strip"),
        latRetrieve: $("#lat-retrieve"),
        latGenerate: $("#lat-generate"),
        latTotal: $("#lat-total"),
        loadingOverlay: $("#loading-overlay"),
        loadingText: $("#loading-text"),
    };

    // ── Utility ──
    function setStatus(text, type = "ready") {
        els.statusText.textContent = text;
        els.statusChip.className =
            "flex items-center gap-2 px-3 py-1.5 rounded-full bg-surface-elevated border border-glass-border" +
            (type !== "ready" ? ` ${type}` : "");
    }

    function scrollToBottom() {
        requestAnimationFrame(() => {
            els.chatArea.scrollTop = els.chatArea.scrollHeight;
        });
    }

    function hideWelcome() {
        if (els.welcomeCard) {
            els.welcomeCard.style.display = "none";
        }
    }

    function formatMs(ms) {
        if (ms == null || ms === 0) return "—";
        if (ms < 1000) return `${Math.round(ms)}ms`;
        return `${(ms / 1000).toFixed(1)}s`;
    }

    function updateLatency(timings) {
        if (!timings) return;
        els.latRetrieve.textContent = formatMs(timings.retrieve);
        els.latGenerate.textContent = formatMs(timings.generate);
        els.latTotal.textContent = formatMs(timings.total);
        els.latencyStrip.classList.add("visible");
    }

    // ── Message Rendering ──
    function addMessage(role, text, meta = {}) {
        hideWelcome();

        const bubble = document.createElement("div");
        bubble.className = `msg-bubble ${role}`;

        let html = `<div class="msg-content">${escapeHtml(text)}</div>`;

        // Source chips for assistant messages
        if (role === "assistant" && meta.chunks && meta.chunks.length > 0) {
            const uniqueSources = [...new Set(meta.chunks.map(c => c.source_file).filter(Boolean))];
            if (uniqueSources.length > 0) {
                html += `<div class="source-chips">`;
                uniqueSources.forEach(src => {
                    html += `<span class="source-chip">📄 ${escapeHtml(src)}</span>`;
                });
                html += `</div>`;
            }
        }

        // Latency meta
        if (role === "assistant" && meta.latency) {
            html += `<div class="msg-meta">
                <span>${formatMs(meta.latency.total)}</span>
            </div>`;
        }

        bubble.innerHTML = html;
        els.conversation.appendChild(bubble);
        state.conversation.push({ role, text, meta });
        scrollToBottom();
    }

    function addTypingIndicator() {
        const el = document.createElement("div");
        el.className = "msg-bubble assistant";
        el.id = "typing-indicator";
        el.innerHTML = `<div class="typing-indicator">
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        </div>`;
        els.conversation.appendChild(el);
        scrollToBottom();
    }

    function removeTypingIndicator() {
        const el = document.getElementById("typing-indicator");
        if (el) el.remove();
    }

    function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    // ── Query Pipeline ──
    async function sendQuery(queryText) {
        if (!queryText.trim() || state.isProcessing) return;

        state.isProcessing = true;
        setStatus("Thinking…", "busy");
        addMessage("user", queryText);
        addTypingIndicator();
        els.queryInput.value = "";
        els.stopBtn.classList.add("visible");
        els.stopBtn.classList.remove("hidden");

        state.currentAbortController = new AbortController();

        try {
            const res = await fetch("/api/query", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query: queryText }),
                signal: state.currentAbortController.signal,
            });

            const data = await res.json();
            removeTypingIndicator();

            if (data.error) {
                addMessage("assistant", `Error: ${data.error}`);
            } else {
                addMessage("assistant", data.answer, {
                    chunks: data.chunks || [],
                    latency: data.latency || {},
                    tokens: data.tokens || {},
                });
                updateLatency(data.latency);

                // TTS
                if (state.isTtsEnabled && data.answer) {
                    playTts(data.answer);
                }
            }
        } catch (err) {
            removeTypingIndicator();
            if (err.name !== "AbortError") {
                addMessage("assistant", `Connection error: ${err.message}`);
            }
        } finally {
            state.isProcessing = false;
            state.currentAbortController = null;
            els.stopBtn.classList.remove("visible");
            els.stopBtn.classList.add("hidden");
            setStatus("Ready");
        }
    }

    // ── Stop ──
    function stopGeneration() {
        if (state.currentAbortController) {
            state.currentAbortController.abort();
        }
        if (state.activeAudio) {
            state.activeAudio.pause();
            state.activeAudio = null;
        }
    }

    // ── TTS ──
    async function playTts(text) {
        try {
            const res = await fetch("/api/tts", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text }),
            });

            if (!res.ok) return;

            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            const audio = new Audio(url);
            state.activeAudio = audio;
            audio.addEventListener("ended", () => {
                URL.revokeObjectURL(url);
                state.activeAudio = null;
            });
            audio.play().catch(() => {});
        } catch (err) {
            console.warn("TTS error:", err);
        }
    }

    function toggleTts() {
        state.isTtsEnabled = !state.isTtsEnabled;
        els.ttsIcon.textContent = state.isTtsEnabled ? "volume_up" : "volume_off";
        els.ttsBtn.classList.toggle("active", state.isTtsEnabled);

        if (!state.isTtsEnabled && state.activeAudio) {
            state.activeAudio.pause();
            state.activeAudio = null;
        }
    }

    // ── Voice Recording ──
    async function startRecording() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            state.audioChunks = [];
            state.mediaRecorder = new MediaRecorder(stream, { mimeType: "audio/webm" });

            state.mediaRecorder.ondataavailable = (e) => {
                if (e.data.size > 0) state.audioChunks.push(e.data);
            };

            state.mediaRecorder.onstop = async () => {
                stream.getTracks().forEach((t) => t.stop());

                if (state.audioChunks.length === 0) return;

                const blob = new Blob(state.audioChunks, { type: "audio/webm" });
                setStatus("Transcribing…", "busy");

                try {
                    const form = new FormData();
                    form.append("audio", blob, "recording.webm");

                    const res = await fetch("/api/transcribe", { method: "POST", body: form });
                    const data = await res.json();

                    if (data.text && data.text.trim()) {
                        sendQuery(data.text.trim());
                    } else {
                        setStatus("No speech detected");
                        setTimeout(() => setStatus("Ready"), 2000);
                    }
                } catch (err) {
                    setStatus("ASR error");
                    setTimeout(() => setStatus("Ready"), 2000);
                }
            };

            state.mediaRecorder.start();
            state.isRecording = true;
            els.recordBtn.classList.add("recording");
            setStatus("Listening…", "busy");
        } catch (err) {
            console.error("Mic error:", err);
            setStatus("Microphone access denied", "error");
            setTimeout(() => setStatus("Ready"), 3000);
        }
    }

    function stopRecording() {
        if (state.mediaRecorder && state.isRecording) {
            state.mediaRecorder.stop();
            state.isRecording = false;
            els.recordBtn.classList.remove("recording");
        }
    }

    // ── Event Listeners ──
    function init() {
        // Text query
        els.queryForm.addEventListener("submit", (e) => {
            e.preventDefault();
            sendQuery(els.queryInput.value);
        });

        // Stop
        els.stopBtn.addEventListener("click", stopGeneration);

        // TTS toggle
        els.ttsBtn.addEventListener("click", (e) => {
            e.preventDefault();
            toggleTts();
        });

        // Mic — hold to record (desktop button)
        els.recordBtn.addEventListener("mousedown", (e) => {
            e.preventDefault();
            startRecording();
        });
        els.recordBtn.addEventListener("mouseup", stopRecording);
        els.recordBtn.addEventListener("mouseleave", () => {
            if (state.isRecording) stopRecording();
        });

        // Touch support (desktop mic button)
        els.recordBtn.addEventListener("touchstart", (e) => {
            e.preventDefault();
            startRecording();
        });
        els.recordBtn.addEventListener("touchend", stopRecording);

        // Mobile mic button — same behavior
        if (els.mobileMicBtn) {
            els.mobileMicBtn.addEventListener("mousedown", (e) => {
                e.preventDefault();
                startRecording();
            });
            els.mobileMicBtn.addEventListener("mouseup", stopRecording);
            els.mobileMicBtn.addEventListener("touchstart", (e) => {
                e.preventDefault();
                startRecording();
            });
            els.mobileMicBtn.addEventListener("touchend", stopRecording);
        }

        // Suggestion chips
        document.querySelectorAll(".suggestion-chip").forEach((chip) => {
            chip.addEventListener("click", () => {
                sendQuery(chip.dataset.query);
            });
        });

        // Keyboard shortcut: Escape to stop
        document.addEventListener("keydown", (e) => {
            if (e.key === "Escape") stopGeneration();
        });
    }

    init();
})();
