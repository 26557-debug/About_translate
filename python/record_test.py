import streamlit as st
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = 'TRUE'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from datetime import datetime
from pathlib import Path
from faster_whisper import WhisperModel
import subprocess
import ctranslate2
import sentencepiece as spm
import streamlit.components.v1 as components
from audio_recorder_streamlit import audio_recorder

# --------------------------- Icons ----------------------------------
ICON_BARS     = "\uf0c9"
ICON_SUN      = "\uf185"
ICON_MOON     = "\uf186"
ICON_USER     = "\uf007"
ICON_COG      = "\uf013"
ICON_COPY     = "\uf0c5"
ICON_TIMES    = "\uf00d"
ICON_EXCHANGE = "\uf362"

# --------------------------- Setup & Session State ----------------------------------
st.set_page_config(layout="wide", page_title="ABOUT Translate")

st.markdown(
    '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">',
    unsafe_allow_html=True
)

SAVE_FOLDER = Path("recordings")
SAVE_FOLDER.mkdir(exist_ok=True)

defaults = {
    'theme': 'dark',
    'target_lang': 'English',
    'source_lang': 'Detect language',
    'source_lang_select': 'Detect language',
    'original_text': '',
    'translated_text': '',
    'original_audio_path': None,
    'translated_audio_path': None,
    'last_target_lang': None,
    'last_audio_hash': None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

LANGUAGES = ["English", "Spanish", "French", "German", "Italian", "Chinese", "Russian", "Japanese", "Korean"]
SOURCE_LANGUAGES = ["Detect language"] + LANGUAGES

VOICE_NAMES = {
    "English": "Samantha", "Spanish": "Monica", "French": "Amelie",
    "German": "Anna", "Italian": "Alice", "Chinese": "Ting-Ting",
    "Russian": "Milena", "Japanese": "Kyoko", "Korean": "Yuna",
}

WHISPER_LANG_MAP = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "zh": "Chinese", "ru": "Russian", "ja": "Japanese", "ko": "Korean"
}

# --------------------------- Load Models ----------------------------------
@st.cache_resource(show_spinner=False)
def load_whisper_model():
    return WhisperModel("base", device="cpu", compute_type="int8")

@st.cache_resource(show_spinner=False)
def load_translation_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "models")
    if not os.path.exists(model_path):
        st.error(f"❌ Model folder not found at: {model_path}")
        st.stop()
    try:
        translator = ctranslate2.Translator(model_path, device="cpu", compute_type="int8")
        sp = spm.SentencePieceProcessor()
        sp.load(os.path.join(model_path, "sentencepiece.bpe.model"))
        return translator, sp
    except Exception as e:
        st.error(f"❌ Failed to load translation model: {e}")
        st.stop()

whisper_model = load_whisper_model()
translation_model, sp = load_translation_model()

# --------------------------- Backend ----------------------------------
def transcribe_audio(filename):
    segments, info = whisper_model.transcribe(str(filename), beam_size=5)
    text = " ".join(segment.text for segment in segments)
    return text, info.language

def translate_text(text, source_lang, target_lang):
    # Strip "Detected: " if it exists so NLLB gets the correct code
    source_lang = source_lang.replace("Detected: ", "")
    
    language_codes = {
        "English": "eng_Latn", "Spanish": "spa_Latn", "French": "fra_Latn",
        "German": "deu_Latn", "Italian": "ita_Latn", "Chinese": "zho_Hans",
        "Russian": "rus_Cyrl", "Japanese": "jpn_Jpan", "Korean": "kor_Hang",
        "Detect language": "eng_Latn"
    }
    source_code = language_codes.get(source_lang, "eng_Latn")
    target_code = language_codes.get(target_lang, "eng_Latn")
    
    tokens = sp.encode(text, out_type=str)
    source_tokens = [source_code] + tokens + ["</s>"]
    
    results = translation_model.translate_batch(
        [source_tokens],
        target_prefix=[[target_code]],
        beam_size=4)
    translated_tokens = results[0].hypotheses[0]
    if translated_tokens and translated_tokens[0] == target_code:
        translated_tokens = translated_tokens[1:]
    return sp.decode(translated_tokens)

def generate_ai_voice(text, language):
    if not text or text.startswith("Translation error"):
        return None
        
    output_file = SAVE_FOLDER / datetime.now().strftime(f"translated_{language}_%Y%m%d_%H%M%S.wav")
    voice = VOICE_NAMES.get(language, "Samantha")

    # Try with the specific voice
    result = subprocess.run(
        ["say", "-v", voice, "--data-format=LEF32@22050", "-o", str(output_file), text],
        capture_output=True, text=True,
    )
    
    # Fallback to default voice if the specific one isn't installed
    if result.returncode != 0:
        result = subprocess.run(
            ["say", "--data-format=LEF32@22050", "-o", str(output_file), text],
            capture_output=True, text=True,
        )
        
    if result.returncode != 0:
        st.warning(f"⚠️ Could not generate audio: {result.stderr.strip()}")
        return None
        
    return str(output_file)

def process_recording(audio_bytes, target_lang):
    filename = SAVE_FOLDER / datetime.now().strftime("recording_%Y%m%d_%H%M%S.wav")
    with open(filename, "wb") as f:
        f.write(audio_bytes)
        
    st.session_state.original_audio_path = str(filename)
    
    text, detected_code = transcribe_audio(filename)
    st.session_state.original_text = text
    
    detected_name = WHISPER_LANG_MAP.get(detected_code, "English")
    
    st.session_state.pending_source_lang = f"Detected: {detected_name}"
    
    st.session_state.translated_text = translate_text(
        st.session_state.original_text, detected_name, target_lang
    )
    
    audio_path = generate_ai_voice(st.session_state.translated_text, target_lang)
    st.session_state.translated_audio_path = audio_path
    st.session_state.last_target_lang = target_lang

def retranslate_for_new_lang(target_lang):
    if not st.session_state.original_text:
        return
    if st.session_state.last_target_lang == target_lang:
        return
        
    source_lang = st.session_state.get('source_lang', 'Detect language')
    with st.spinner(f"Re-translating into {target_lang}..."):
        st.session_state.translated_text = translate_text(
            st.session_state.original_text, source_lang, target_lang
        )
        audio_path = generate_ai_voice(st.session_state.translated_text, target_lang)
        st.session_state.translated_audio_path = audio_path
        st.session_state.last_target_lang = target_lang

# --------------------------- Theme ----------------------------------
def apply_theme():
    if st.session_state.theme == 'dark':
        colors = {'bg_color': "#0e1117", 'text_color': "#fafafa",
                  'input_bg': "#262730", 'border_color': "#4a4a4a",
                  'btn_bg': "#262730", 'btn_text': "#fafafa"}
    else:
        colors = {'bg_color': "#ffffff", 'text_color': "#262730",
                  'input_bg': "#f0f2f6", 'border_color': "#d1d5db",
                  'btn_bg': "#f0f2f6", 'btn_text': "#262730"}
    current_dir = os.path.dirname(os.path.abspath(__file__))
    css_path = os.path.join(current_dir, "style.css")
    try:
        with open(css_path, "r") as f:
            css = f.read()
    except FileNotFoundError:
        return
    for key, value in colors.items():
        css = css.replace(f"${key}", value)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

apply_theme()

# --------------------------- Header ----------------------------------
header_col1, header_col2, header_col3 = st.columns([1, 2, 1])

with header_col1:
    st.button(ICON_BARS, key="history_btn", help="History")

with header_col2:
    st.markdown("<h1 style='text-align: center;'>ABOUT Translate</h1>", unsafe_allow_html=True)

with header_col3:
    icon_col1, icon_col2 = st.columns([1, 1])
    with icon_col1:
        if st.session_state.theme == 'dark':
            btn_icon, next_theme, tip = ICON_SUN, 'light', "Switch to Light Mode"
        else:
            btn_icon, next_theme, tip = ICON_MOON, 'dark', "Switch to Dark Mode"
        if st.button(btn_icon, key="theme_toggle", help=tip):
            st.session_state.theme = next_theme
            st.rerun()
    with icon_col2:
        st.button(ICON_USER, key="user_btn", help="Account")

st.divider()

# --------------------------- Main Content ----------------------------------
main_col1, swap_col, main_col2 = st.columns([1, 0.15, 1])

# --- LEFT BOX ---
with main_col1:
    left_box = st.container(key="left_col")
    with left_box:
        if 'pending_source_lang' in st.session_state:
            st.session_state.source_lang_select = st.session_state.pending_source_lang
            st.session_state.source_lang = st.session_state.pending_source_lang
            del st.session_state.pending_source_lang

        def _source_changed():
            st.session_state.source_lang = st.session_state.source_lang_select

        _src_lang = st.session_state.get('source_lang', 'Detect language')
        _options = ["Detect language"] + LANGUAGES
        
        # If a detected language (e.g. "Detected: Chinese") isn't in the standard list, add it so it renders
        if _src_lang not in _options:
            _options.append(_src_lang)
            
        _safe_src_index = _options.index(_src_lang) if _src_lang in _options else 0
        
        st.selectbox(
            "Source Language", _options, index=_safe_src_index,
            key="source_lang_select", on_change=_source_changed, label_visibility="collapsed"
        )

        if st.button(ICON_TIMES, key="clear_input", help="Clear"):
            st.session_state.original_text = ""
            st.session_state.translated_text = ""
            st.session_state.original_audio_path = None
            st.session_state.translated_audio_path = None
            st.session_state.last_target_lang = None
            st.session_state.last_audio_hash = None
            st.session_state.source_lang = 'Detect language'
            st.session_state.source_lang_select = 'Detect language'
            if 'pending_source_lang' in st.session_state:
                del st.session_state.pending_source_lang
            st.rerun()

        st.text_area("Original Text", value=st.session_state.original_text,
                     placeholder="(Original Text)", height=250,
                     label_visibility="collapsed", disabled=True)

        if st.session_state.original_audio_path:
            st.audio(str(st.session_state.original_audio_path), format="audio/wav")

# --- SWAP ARROW ---
with swap_col:
    st.markdown(f'<div class="swap-icon">{ICON_EXCHANGE}</div>', unsafe_allow_html=True)

# --- RIGHT BOX ---
with main_col2:
    def _lang_changed():
        new_lang = st.session_state.target_lang_select
        st.session_state.target_lang = new_lang
        retranslate_for_new_lang(new_lang)

    _current_lang = st.session_state.get('target_lang', 'English')
    _safe_index = LANGUAGES.index(_current_lang) if _current_lang in LANGUAGES else 0

    st.selectbox(
        "Target Language", LANGUAGES, index=_safe_index,
        key="target_lang_select", on_change=_lang_changed, label_visibility="collapsed"
    )

    st.text_area("Translated Text", value=st.session_state.translated_text,
                 placeholder="(Translated Text)", height=250,
                 label_visibility="collapsed", disabled=True)

    if st.session_state.translated_audio_path:
        st.audio(str(st.session_state.translated_audio_path), format="audio/wav")
        
    if st.session_state.translated_text:
        # Escape quotes and newlines safely for JS
        safe_text = st.session_state.translated_text.replace("\\", "\\\\").replace("`", "\\`").replace("'", "\\'").replace('"', '\\"').replace("\n", "\\n")
        copy_html = f"""
        <div style="display: flex; justify-content: flex-start; margin-top: 10px;">
            <button onclick="navigator.clipboard.writeText('{safe_text}'); this.innerHTML='✅ Copied!'; setTimeout(() => this.innerHTML='📄 Duplicate', 2000);" 
                    style="background: transparent; border: none; color: inherit; cursor: pointer; font-size: 16px; padding: 0; display: flex; align-items: center; gap: 6px;">
                📄 Duplicate
            </button>
        </div>
        """
        components.html(copy_html, height=40)

# --------------------------- Bottom: Big Mic ----------------------------------
st.write("")

_, mid, _ = st.columns([2, 1, 2])
with mid:
    audio_bytes = audio_recorder(
        text="", recording_color="#d62828", neutral_color="#4a4a4a",
        icon_name="microphone", icon_size="4x", pause_threshold=2.0, key="big_recorder",
    )

if audio_bytes and len(audio_bytes) > 0:
    current_hash = hash(audio_bytes)
    if current_hash != st.session_state.get('last_audio_hash'):
        st.session_state.last_audio_hash = current_hash
        with st.spinner("Transcribing and translating..."):
            process_recording(
                audio_bytes,
                st.session_state.get('target_lang', 'English')
            )
        st.rerun()

st.button(ICON_COG, key="settings_btn", help="Settings")