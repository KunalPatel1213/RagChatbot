"""Bilingual Streamlit chat UI with local conversation memory and voice input."""

from __future__ import annotations

import html
import os
import re
from typing import Any

import streamlit as st
import streamlit.components.v1 as components
from groq import APIConnectionError, APIStatusError, APITimeoutError
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from rag_app.assistant import RAGAssistant
from rag_app.config import Settings
from rag_app.documents import discover_files
from rag_app.indexing import create_vector_store, sync_index
from rag_app.memory import ChatMemory, ChatSummary, StoredMessage
from rag_app.voice import transcribe_audio

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --rag-accent: #6d5dfc;
        --rag-ink: #e8eaff;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(109, 93, 252, .18), transparent 34%),
            radial-gradient(ellipse at 90% 12%, rgba(50, 190, 168, .10), transparent 28%);
    }
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    .rag-hero {
        padding: 1.7rem 2rem;
        margin-bottom: 1.4rem;
        border: 1px solid rgba(145, 137, 255, .27);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(109, 93, 252, .18), rgba(38, 48, 71, .45));
    }
    .rag-hero h1 {
        margin: 0 0 .45rem 0;
        letter-spacing: -.04em;
    }
    .rag-hero p {
        margin: 0;
        opacity: .78;
        font-size: 1.02rem;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(145, 155, 190, .12);
        border-radius: 16px;
        padding: .8rem 1rem;
        margin-bottom: .75rem;
    }
    [data-testid="stChatInput"] {
        border-radius: 16px;
    }
    [data-testid="stMetric"] {
        padding: .8rem 1rem;
        border: 1px solid rgba(145, 155, 190, .16);
        border-radius: 14px;
        background: rgba(32, 38, 58, .34);
    }
    @media (max-width: 768px) {
        .block-container {
            padding: 1rem .75rem 5rem;
        }
        .rag-hero {
            padding: 1.15rem 1rem;
            margin-bottom: 1rem;
            border-radius: 16px;
        }
        .rag-hero h1 {
            font-size: clamp(1.65rem, 7vw, 2.2rem);
            line-height: 1.15;
        }
        .rag-hero p {
            font-size: .95rem;
        }
        [data-testid="stChatMessage"] {
            padding: .65rem .75rem;
            border-radius: 14px;
        }
        [data-testid="stChatInput"] textarea {
            font-size: 16px !important;
        }
        [data-testid="stButton"] button {
            min-height: 44px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _load_rag_resources(
    settings: Settings,
    rebuild_generation: int,
) -> tuple[RAGAssistant, int, int]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the project .env file.")
    store = create_vector_store(settings, rebuild=rebuild_generation > 0)
    indexed, removed = sync_index(store, settings)
    llm = ChatGroq(model=settings.groq_model, temperature=0, api_key=api_key)
    return RAGAssistant(store=store, llm=llm, settings=settings), indexed, removed


@st.cache_resource(show_spinner=False)
def _load_whisper_model(model_name: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device="cpu", compute_type="int8")


def _source_metadata(sources: list[Document]) -> list[dict[str, Any]]:
    fields = ("source", "page", "sheet", "row")
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for document in sources:
        metadata = {field: document.metadata[field] for field in fields if field in document.metadata}
        key = tuple(str(metadata.get(field, "")) for field in fields)
        if key not in seen:
            seen.add(key)
            result.append(metadata)
    return result


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})"):
        for source in sources:
            location = ", ".join(
                f"{field} {source[field]}"
                for field in ("page", "sheet", "row")
                if field in source
            )
            st.text(f"{source.get('source', 'unknown')}" + (f" — {location}" if location else ""))


def _render_speech_button(text: str, language_choice: str) -> None:
    speech_text = re.sub(r"```(?:[\w+-]+)?\s*([\s\S]*?)```", r"\1", text)
    speech_text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", speech_text)
    speech_text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", speech_text)
    speech_text = re.sub(r"[*_`#>~]", "", speech_text)
    escaped_text = html.escape(re.sub(r"\s+", " ", speech_text).strip())
    locales = {
        "Auto": "auto",
        "Hindi": "hi-IN",
        "English": "en-IN",
    }
    locale = locales[language_choice]
    component_html = f"""
    <div id="rag-speech-text" hidden>{escaped_text}</div>
    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px">
        <select id="rag-voice-select" aria-label="Speech voice"
            style="max-width:260px;min-height:40px;border-radius:10px;padding:6px 10px">
            <option value="">Best available voice</option>
        </select>
        <button id="rag-speak-button" type="button" aria-label="Speak answer aloud"
            style="border:1px solid #777;border-radius:10px;padding:7px 12px;
                   min-height:40px;background:transparent;color:inherit;cursor:pointer;font-size:14px">
            🔊 Speak
        </button>
        <button id="rag-stop-button" type="button" aria-label="Stop speaking"
            style="border:1px solid #777;border-radius:10px;padding:7px 12px;
                   min-height:40px;background:transparent;color:inherit;cursor:pointer;font-size:14px"
            disabled>
            ■ Stop
        </button>
        <span id="rag-speech-status" role="status" aria-live="polite"></span>
    </div>
    <script>
    const text = document.getElementById("rag-speech-text").textContent;
    const button = document.getElementById("rag-speak-button");
    const stopButton = document.getElementById("rag-stop-button");
    const voiceSelect = document.getElementById("rag-voice-select");
    const status = document.getElementById("rag-speech-status");
    const choice = "{locale}";
    const synth = window.speechSynthesis;
    const hindiScript = /[\\u0900-\\u097F]/.test(text);
    const romanHindi = /\\b(?:aap|batao|bataiye|hai|hain|ka|kab|kaise|kahan|kaun|ke|ki|kitna|kya|kyon|kyun|mera|meri|mujhe|nahi|samjhao|ye)\\b/i.test(text);
    const language = choice === "auto"
        ? (hindiScript || romanHindi ? "hi-IN" : "en-IN")
        : choice;
    const languagePrefix = language.slice(0, 2).toLowerCase();

    function matchingVoices() {{
        return synth.getVoices()
            .filter(voice => voice.lang.toLowerCase().startsWith(languagePrefix))
            .sort((left, right) => scoreVoice(right) - scoreVoice(left));
    }}

    function scoreVoice(voice) {{
        let score = voice.lang.toLowerCase() === language.toLowerCase() ? 100 : 0;
        if (/natural|neural|premium/i.test(voice.name)) score += 30;
        if (voice.localService) score += 5;
        return score;
    }}

    function refreshVoiceOptions() {{
        const previousValue = voiceSelect.value;
        const voices = matchingVoices();
        voiceSelect.replaceChildren(new Option("Best available voice", ""));
        voices.forEach((voice, index) => {{
            voiceSelect.add(new Option(`${{voice.name}} (${{voice.lang}})`, String(index)));
        }});
        if (previousValue && Number(previousValue) < voices.length) {{
            voiceSelect.value = previousValue;
        }}
        if (voices.length === 0) {{
            voiceSelect.add(new Option(`No ${{languagePrefix}} voice found; use browser default`, ""));
        }}
    }}

    if ("speechSynthesis" in window) {{
        refreshVoiceOptions();
        synth.addEventListener("voiceschanged", refreshVoiceOptions);
    }}

    button.addEventListener("click", () => {{
        if (!("speechSynthesis" in window)) {{
            status.textContent = "Speech playback is not available in this browser.";
            return;
        }}
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = language;
        utterance.rate = languagePrefix === "hi" ? 0.94 : 0.98;
        const voices = matchingVoices();
        const selectedIndex = voiceSelect.value;
        const voice = selectedIndex === "" ? voices[0] : voices[Number(selectedIndex)];
        if (voice) utterance.voice = voice;
        synth.cancel();
        stopButton.disabled = false;
        utterance.onstart = () => {{
            status.textContent = voice ? `Speaking with ${{voice.name}}...` : "Speaking with browser default voice...";
        }};
        utterance.onend = () => {{
            stopButton.disabled = true;
            status.textContent = "";
        }};
        utterance.onerror = (event) => {{
            stopButton.disabled = true;
            status.textContent = ["canceled", "interrupted"].includes(event.error)
                ? ""
                : `Speech playback failed: ${{event.error}}`;
        }};
        synth.speak(utterance);
    }});

    stopButton.addEventListener("click", () => {{
        synth.cancel();
        stopButton.disabled = true;
        status.textContent = "Speech stopped.";
    }});
    </script>
    """
    components.html(component_html, height=104, scrolling=False)


def _render_message(message: StoredMessage, speech_language: str) -> None:
    with st.chat_message(message.role):
        st.markdown(message.content)
        if message.role == "assistant":
            _render_sources(message.sources)
            _render_speech_button(message.content, speech_language)


def _chat_label(chat: ChatSummary) -> str:
    updated = chat.updated_at.replace("T", " ")[:16]
    return f"{chat.title} · {updated}"


def _answer_question(
    question: str,
    chat_id: str,
    memory: ChatMemory,
    assistant: RAGAssistant,
    settings: Settings,
    speech_language: str,
) -> None:
    history = memory.get_recent_history(chat_id, turns=settings.history_turns)
    memory.add_message(chat_id, "user", question)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents and preparing an answer..."):
                answer = assistant.answer(question, history=history)
        except APIStatusError as error:
            if error.status_code == 404:
                st.error(
                    f"Groq model `{settings.groq_model}` is unavailable to this API key. "
                    "Set `GROQ_MODEL=openai/gpt-oss-20b` in `.env` or choose a model enabled for your account."
                )
            else:
                st.error(f"Groq returned HTTP {error.status_code}. Check the model and API account settings.")
            return
        except (APIConnectionError, APITimeoutError):
            st.error("Could not reach Groq. Check your internet connection and try again.")
            return

        source_data = _source_metadata(answer.sources)
        memory.add_message(chat_id, "assistant", answer.text, sources=source_data)
        st.markdown(answer.text)
        _render_sources(source_data)
        _render_speech_button(answer.text, speech_language)


def main() -> None:
    settings = Settings.from_env()
    memory = ChatMemory(settings.memory_db_path)
    if "rebuild_generation" not in st.session_state:
        st.session_state.rebuild_generation = 0

    st.markdown(
        """
        <div class="rag-hero">
            <h1>📚 Your document assistant</h1>
            <p>Ask in English, हिन्दी, or a mix. Search your files, chat with memory, or use your microphone.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## 💬 Conversations")
        if st.button("＋ New chat", use_container_width=True):
            st.session_state.active_chat_id = memory.create_chat()
            st.rerun()

        chats = memory.list_chats()
        if not chats:
            st.session_state.active_chat_id = memory.create_chat()
            chats = memory.list_chats()

        chat_ids = [chat.id for chat in chats]
        if st.session_state.get("active_chat_id") not in chat_ids:
            st.session_state.active_chat_id = chat_ids[0]
        labels = {chat.id: _chat_label(chat) for chat in chats}
        active_chat_id = st.selectbox(
            "Saved chats",
            options=chat_ids,
            index=chat_ids.index(st.session_state.active_chat_id),
            format_func=lambda chat_id: labels[chat_id],
            label_visibility="collapsed",
        )
        st.session_state.active_chat_id = active_chat_id

        speech_language = st.selectbox(
            "Spoken answer language",
            options=["Auto", "Hindi", "English"],
            help="Auto chooses Hindi for Devanagari answers and English otherwise.",
        )
        voice_language = st.selectbox(
            "Microphone language",
            options=["Auto-detect (Hindi + English)", "Hindi", "English"],
            help="Auto-detect works well for Hindi, English, and mixed speech.",
        )
        st.caption("Pick a natural Hindi or English voice under an answer. Browser/device voices are used.")

        st.divider()
        st.markdown("### ⚙️ Your RAG setup")
        st.caption(f"Groq: `{settings.groq_model}`")
        st.caption(f"Documents: `{settings.documents_dir}`")
        st.caption(f"Chunk size: {settings.chunk_size} characters")
        if st.button("Rebuild document index", use_container_width=True):
            st.session_state.rebuild_generation += 1
            st.rerun()

        st.divider()
        if st.button("Clear saved memory", use_container_width=True):
            st.session_state.confirm_clear_memory = True
        if st.session_state.get("confirm_clear_memory"):
            st.warning("This permanently deletes every saved chat on this device.")
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button("Delete all", type="primary"):
                memory.clear_all()
                st.session_state.pop("active_chat_id", None)
                st.session_state.pop("confirm_clear_memory", None)
                st.rerun()
            if cancel_col.button("Cancel"):
                st.session_state.pop("confirm_clear_memory", None)
                st.rerun()

    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY is missing. Add your key to `.env`, then restart Streamlit.")
        st.stop()

    with st.spinner("Preparing your local document index..."):
        assistant, indexed_count, removed_count = _load_rag_resources(
            settings,
            st.session_state.rebuild_generation,
        )
    document_files = discover_files(settings.documents_dir, settings.chroma_dir)
    pdf_count = sum(path.suffix.lower() == ".pdf" for path in document_files)
    excel_count = sum(path.suffix.lower() in {".xlsx", ".xlsm"} for path in document_files)
    word_count = sum(path.suffix.lower() == ".docx" for path in document_files)
    csv_count = sum(path.suffix.lower() == ".csv" for path in document_files)

    st.caption(
        f"Search index ready · {len(document_files)} documents searchable · "
        f"{indexed_count} updated this launch · {removed_count} removed · "
        f"recent {settings.history_turns} turns are remembered"
    )
    st.markdown("### 📚 Your document library")
    first_row_left, first_row_right = st.columns(2)
    first_row_left.metric("PDF files", pdf_count)
    first_row_right.metric("Excel files", excel_count)
    second_row_left, second_row_right = st.columns(2)
    second_row_left.metric("Word files", word_count)
    second_row_right.metric("CSV files", csv_count)
    if document_files:
        with st.expander(f"View searchable files ({len(document_files)})"):
            for path in document_files:
                st.markdown(f"- `{path.name}`")
    else:
        st.info("No supported documents found. Add PDF, Word, Excel, or CSV files to the documents folder.")

    for message in memory.get_messages(active_chat_id):
        _render_message(message, speech_language)

    submission = st.chat_input(
        "Ask in English, हिन्दी, or both...",
        accept_audio=True,
        audio_sample_rate=16000,
        key=f"chat_input_{active_chat_id}",
    )
    if submission is not None:
        if isinstance(submission, str):
            typed_question = submission.strip()
            voice_audio = None
        else:
            typed_question = submission.text.strip()
            voice_audio = submission.audio

        question_parts = [typed_question] if typed_question else []
        if voice_audio is not None:
            language_codes = {
                "Auto-detect (Hindi + English)": None,
                "Hindi": "hi",
                "English": "en",
            }
            with st.spinner(f"Transcribing locally with Whisper ({settings.whisper_model})..."):
                whisper_model = _load_whisper_model(settings.whisper_model)
                transcribed = transcribe_audio(
                    whisper_model,
                    voice_audio.getvalue(),
                    language=language_codes[voice_language],
                )
            if transcribed:
                question_parts.append(transcribed)

        question = "\n".join(question_parts)
        if not question:
            st.warning("No speech or text was detected. Try again.")
        else:
            st.session_state.pending_question = {
                "chat_id": active_chat_id,
                "text": question,
            }
            st.rerun()

    pending = st.session_state.pop("pending_question", None)
    if pending and pending["chat_id"] == active_chat_id:
        _answer_question(
            question=pending["text"],
            chat_id=active_chat_id,
            memory=memory,
            assistant=assistant,
            settings=settings,
            speech_language=speech_language,
        )


if __name__ == "__main__":
    main()
