
/* =========================================================
   RAGAsur — Frontend Application
   Hybrid RAG Engine

   API endpoints:
   GET  /api/status
   POST /api/query
   POST /api/upload
   ========================================================= */

const byId = (id) => document.getElementById(id);

// DOM Elements
const providerSelect = byId("provider-select");
const topkSlider = byId("topk-slider");
const topkVal = byId("topk-val");
const gateSlider = byId("gate-slider");
const gateVal = byId("gate-val");

const docList = byId("doc-list");
const docSummary = byId("doc-summary");

const kpiDocs = byId("kpi-docs");
const kpiChunks = byId("kpi-chunks");
const kpiChain = byId("kpi-chain");

const chatFeed = byId("chat-feed");
const emptyState = byId("empty-state");

const queryForm = byId("query-form");
const queryInput = byId("query-input");
const sendBtn = byId("send-btn");

const pdfUpload = byId("pdf-upload");
const uploadLabel = byId("upload-label");
const uploadBox = byId("upload-box");

const clearBtn = byId("clear-btn");

const DEFAULT_UPLOAD_LABEL = "Upload PDF to index";

let isQueryRunning = false;
let isUploadRunning = false;


/* =========================================================
   UTILITIES
   ========================================================= */

function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => {
        const entities = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return entities[char];
    });
}


function asNumber(value, fallback = 0) {
    const number = Number(value);

    return Number.isFinite(number)
        ? number
        : fallback;
}


function formatAnswer(text) {
    return escapeHtml(text)
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(
            /\[([^\]]+\.pdf[^\]]*)\]/gi,
            '<span class="cite-pill">$1</span>'
        );
}


function scoreClass(score) {
    const value = asNumber(score, -Infinity);

    if (value >= 0) return "badge-green";
    if (value >= -6.5) return "badge-blue";
    if (value >= -9.5) return "badge-amber";

    return "badge-red";
}


function formatScore(score) {
    const value = asNumber(score, 0);

    return `${value >= 0 ? "+" : ""}${value.toFixed(2)}`;
}


function scrollChatToBottom() {
    chatFeed.scrollTop = chatFeed.scrollHeight;
}


function showChatMessages() {
    if (emptyState) {
        emptyState.style.display = "none";
    }
}


function setUploadLabel(message, state = "") {
    uploadLabel.textContent = message;

    uploadBox.classList.toggle(
        "is-uploading",
        state === "uploading"
    );

    uploadBox.classList.toggle(
        "is-success",
        state === "success"
    );

    uploadBox.classList.toggle(
        "is-error",
        state === "error"
    );
}


async function readJsonResponse(response) {
    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error(
            `Server returned an unreadable response (${response.status}).`
        );
    }

    if (!response.ok) {
        let message =
            data?.detail ||
            data?.message ||
            `Request failed (${response.status})`;

        if (Array.isArray(message)) {
            message = message
                .map((item) => item.msg || JSON.stringify(item))
                .join("; ");
        }

        throw new Error(String(message));
    }

    return data;
}


/* =========================================================
   STATUS AND KNOWLEDGE BASE
   ========================================================= */

function renderStatus(data) {
    const documents = Array.isArray(data?.documents)
        ? data.documents
        : [];

    const providers = Array.isArray(data?.providers)
        ? data.providers
        : [];

    const totalChunks = asNumber(data?.total_chunks, 0);

    const selectedProvider = providerSelect.value;

    // Dashboard statistics

    kpiDocs.textContent = documents.length.toLocaleString();

    kpiChunks.textContent = totalChunks.toLocaleString();

    kpiChain.textContent = providers.length
        ? providers.join(" → ")
        : "Not configured";

    docSummary.textContent =
        `${documents.length} PDF${documents.length === 1 ? "" : "s"}`;


    // Provider selection

    const options = providers.map((provider) => {
        const option = document.createElement("option");

        option.value = provider;
        option.textContent = provider;

        return option;
    });

    providerSelect.replaceChildren(...options);

    if (selectedProvider && providers.includes(selectedProvider)) {
        providerSelect.value = selectedProvider;
    }


    // Document list

    if (!documents.length) {
        docList.innerHTML = `
            <div class="docs-empty">
                No PDFs indexed yet.
                Upload a PDF to get started.
            </div>
        `;

        return;
    }

    docList.innerHTML = documents.map((documentInfo) => {
        const name = escapeHtml(
            documentInfo?.name || "Untitled PDF"
        );

        const chunks = asNumber(
            documentInfo?.chunks,
            0
        ).toLocaleString();

        return `
            <div class="doc-item" title="${name}">

                <span class="doc-name">
                    <span class="doc-file-icon">PDF</span>
                    <span>${name}</span>
                </span>

                <span class="count">${chunks}</span>

            </div>
        `;
    }).join("");
}


async function loadStatus() {
    try {
        const response = await fetch("/api/status");

        const data = await readJsonResponse(response);

        renderStatus(data);

    } catch (error) {
        docSummary.textContent = "Unavailable";

        docList.innerHTML = `
            <div class="docs-empty error-message">
                Could not load knowledge base:
                ${escapeHtml(error.message)}
            </div>
        `;

        console.error("RAGAsur status error:", error);
    }
}


/* =========================================================
   CHAT UI
   ========================================================= */

function appendUserMessage(text) {
    showChatMessages();

    const message = document.createElement("div");

    message.className = "msg msg-user";

    message.textContent = text;

    message.setAttribute(
        "aria-label",
        "Your message"
    );

    chatFeed.appendChild(message);

    scrollChatToBottom();
}


function appendAssistantLoading() {
    const message = document.createElement("div");

    message.className = "msg msg-assistant is-loading";

    message.setAttribute(
        "aria-label",
        "RAGAsur is preparing an answer"
    );

    message.innerHTML = `
        <div class="loading-line">

            <span
                class="loading-orb"
                aria-hidden="true">
            </span>

            <span>
                Running hybrid search and cross-encoder reranking
            </span>

            <span class="loading-dots" aria-hidden="true">
                <i></i>
                <i></i>
                <i></i>
            </span>

        </div>
    `;

    chatFeed.appendChild(message);

    scrollChatToBottom();

    return message;
}


/* =========================================================
   ASSISTANT RESPONSE
   ========================================================= */

function renderAssistantResponse(container, data) {

    const hits = Array.isArray(data?.hits)
        ? data.hits
        : [];

    const answer = data?.answer ?? "No answer was returned.";

    const provider = data?.provider || "Unknown provider";

    const llmCalled = Boolean(data?.llm_called);


    // Provider status

    const statusText = llmCalled
        ? `Provider: ${provider}`
        : provider === "Confidence Gate"
            ? "Confidence gate blocked · 0 ms API"
            : `Failed: ${provider}`;

    const statusClass = llmCalled
        ? "badge-green"
        : provider === "Confidence Gate"
            ? "badge-amber"
            : "badge-red";


    // Retrieval source cards

    const sourcesHtml = hits.map((hit, index) => {

        const source = escapeHtml(
            hit?.source || "Unknown source"
        );

        const pages = Array.isArray(hit?.pages)
            ? hit.pages.join(", ")
            : "—";

        const chunkId = escapeHtml(
            hit?.chunk_id ?? "—"
        );

        const rerankScore = asNumber(
            hit?.rerank_score,
            0
        );

        const rrfRank = escapeHtml(
            hit?.rrf_rank ?? "—"
        );

        const denseRank = escapeHtml(
            hit?.dense_rank ?? "—"
        );

        const sparseRank = escapeHtml(
            hit?.sparse_rank ?? "—"
        );

        const sourceText = escapeHtml(
            hit?.text || ""
        );

        return `
            <article class="source-card">

                <div class="source-head">

                    <strong>
                        #${index + 1} ${source}
                    </strong>

                    <span class="badge ${scoreClass(rerankScore)}">
                        Rerank ${formatScore(rerankScore)}
                    </span>

                </div>

                <div class="source-meta">

                    Pages [${escapeHtml(pages)}]
                    · Chunk ${chunkId}
                    · RRF #${rrfRank}
                    · Dense #${denseRank}
                    · BM25 #${sparseRank}

                </div>

                <div class="source-text">
                    ${sourceText}${sourceText ? "…" : ""}
                </div>

            </article>
        `;

    }).join("");


    // Performance metrics

    const retrieveMs = asNumber(
        data?.retrieve_ms,
        0
    ).toFixed(0);

    const generateMs = asNumber(
        data?.generate_ms,
        0
    ).toFixed(0);


    // Render final answer

    container.classList.remove("is-loading");

    container.removeAttribute("aria-label");

    container.innerHTML = `

        <div class="answer-text">
            ${formatAnswer(answer)}
        </div>


        <div class="telemetry" aria-label="Response telemetry">

            <span class="badge">
                ⌕ Retrieve: ${retrieveMs} ms
            </span>

            <span class="badge">
                ✧ Generate: ${generateMs} ms
            </span>

            <span class="badge ${statusClass}">
                ${escapeHtml(statusText)}
            </span>

        </div>


        ${hits.length ? `

            <details class="inspector">

                <summary>
                    Retrieval inspector ·
                    ${hits.length} reranked source${hits.length === 1 ? "" : "s"}
                </summary>

                <div class="source-list">
                    ${sourcesHtml}
                </div>

            </details>

        ` : ""}

    `;

    scrollChatToBottom();
}


/* =========================================================
   QUERY PROCESSING
   ========================================================= */

async function submitQuery(rawQuery) {

    const query = String(rawQuery || "").trim();

    if (!query || isQueryRunning) return;

    isQueryRunning = true;

    appendUserMessage(query);

    const assistantBox = appendAssistantLoading();

    sendBtn.disabled = true;

    sendBtn.classList.add("is-loading");


    try {

        const response = await fetch("/api/query", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                query: query,

                top_k: Number(topkSlider.value),

                min_rerank_score: Number(gateSlider.value),

                preferred_provider:
                    providerSelect.value || null

            })

        });


        const data = await readJsonResponse(response);

        renderAssistantResponse(assistantBox, data);


    } catch (error) {

        assistantBox.classList.remove("is-loading");

        assistantBox.innerHTML = `

            <div class="error-message">

                <strong>
                    Something went wrong.
                </strong>

                <div>
                    ${escapeHtml(error.message)}
                </div>

            </div>

        `;

        console.error("RAGAsur query error:", error);


    } finally {

        isQueryRunning = false;

        sendBtn.disabled = false;

        sendBtn.classList.remove("is-loading");

        queryInput.focus();

    }
}


/* =========================================================
   PDF UPLOAD
   ========================================================= */

async function uploadPdf(file) {

    if (!file || isUploadRunning) return;

    const isPdf =
        file.type === "application/pdf" ||
        file.name.toLowerCase().endsWith(".pdf");


    if (!isPdf) {

        setUploadLabel(
            "Please select a PDF file",
            "error"
        );

        window.setTimeout(() => {
            setUploadLabel(DEFAULT_UPLOAD_LABEL);
        }, 2600);

        return;
    }


    isUploadRunning = true;

    setUploadLabel(
        `Indexing ${file.name}…`,
        "uploading"
    );


    const formData = new FormData();

    formData.append("file", file);


    try {

        const response = await fetch("/api/upload", {

            method: "POST",

            body: formData

        });


        const data = await readJsonResponse(response);


        if (data?.status) {

            renderStatus(data.status);

        } else {

            renderStatus(data);

        }


        setUploadLabel(
            "PDF indexed successfully",
            "success"
        );


    } catch (error) {

        setUploadLabel(
            `Upload failed: ${error.message}`,
            "error"
        );

        console.error("RAGAsur upload error:", error);


    } finally {

        isUploadRunning = false;

        pdfUpload.value = "";

        window.setTimeout(() => {

            if (!isUploadRunning) {
                setUploadLabel(DEFAULT_UPLOAD_LABEL);
            }

        }, 3000);

    }
}


/* =========================================================
   EVENT LISTENERS
   ========================================================= */

// Top-K slider

topkSlider.addEventListener("input", () => {

    topkVal.textContent = topkSlider.value;

});


// Confidence gate slider

gateSlider.addEventListener("input", () => {

    gateVal.textContent = gateSlider.value;

});


// Submit query

queryForm.addEventListener("submit", (event) => {

    event.preventDefault();

    const query = queryInput.value;

    if (!query.trim()) return;

    queryInput.value = "";

    submitQuery(query);

});


// Starter questions

// Event delegation ensures the prompts continue working.

chatFeed.addEventListener("click", (event) => {

    const starter = event.target.closest(".starter-card");

    if (starter?.dataset.q) {

        submitQuery(starter.dataset.q);

    }

});


// PDF upload

pdfUpload.addEventListener("change", () => {

    const file = pdfUpload.files?.[0];

    if (file) {

        uploadPdf(file);

    }

});


// Drag and drop support

["dragenter", "dragover"].forEach((eventName) => {

    uploadBox.addEventListener(eventName, (event) => {

        event.preventDefault();

        event.stopPropagation();

        uploadBox.classList.add("is-dragover");

    });

});


["dragleave", "dragend"].forEach((eventName) => {

    uploadBox.addEventListener(eventName, (event) => {

        event.preventDefault();

        event.stopPropagation();

        uploadBox.classList.remove("is-dragover");

    });

});


uploadBox.addEventListener("drop", (event) => {

    event.preventDefault();

    event.stopPropagation();

    uploadBox.classList.remove("is-dragover");

    const file = event.dataTransfer?.files?.[0];

    if (file) {

        uploadPdf(file);

    }

});


// Clear chat

clearBtn.addEventListener("click", () => {

    chatFeed.querySelectorAll(".msg").forEach((message) => {

        message.remove();

    });

    if (emptyState) {

        emptyState.style.display = "";

    }

    queryInput.focus();

});


/* =========================================================
   INITIALIZATION
   ========================================================= */

// Keep slider values synchronized.

topkVal.textContent = topkSlider.value;

gateVal.textContent = gateSlider.value;


// Load backend status and indexed documents.

loadStatus();
