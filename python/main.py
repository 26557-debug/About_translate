import streamlit as st
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = 'TRUE'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sqlite3
import hashlib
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

# --------------------------- Database Setup ----------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(current_dir, "app_data.db")

def init_db():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS users
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                      username TEXT UNIQUE, 
                      password_hash TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS history
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                      user_id INTEGER, 
                      timestamp TEXT, 
                      original TEXT, 
                      translated TEXT, 
                      orig_audio TEXT, 
                      trans_audio TEXT, 
                      source_lang TEXT, 
                      target_lang TEXT,
                      FOREIGN KEY(user_id) REFERENCES users(id))''')
        conn.commit()
        conn.close()
    except Exception as e:
        st.error(f"Database Error: {e}")

init_db()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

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
    'target_lang_select': 'English',
    'source_lang': 'Detect language',
    'source_lang_select': 'Detect language',
    'original_text': '',
    'translated_text': '',
    'original_audio_path': None,
    'translated_audio_path': None,
    'last_target_lang': None,
    'last_audio_hash': None,
    'recorder_key_counter': 0,
    'history': [],
    'show_history': False,
    'show_settings': False,
    'settings_view': 'menu',
    'show_auth': False,
    'user_id': None,
    'username': None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if 'pending_source_lang' in st.session_state:
    st.session_state['source_lang_select'] = st.session_state['pending_source_lang']
    st.session_state['source_lang'] = st.session_state['pending_source_lang']
    del st.session_state['pending_source_lang']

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
    return WhisperModel("small", device="cpu", compute_type="int8")

@st.cache_resource(show_spinner=False)
def load_translation_model():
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
def transcribe_audio(filename, source_lang_name):
    lang_map = {
        "English": "en", "Spanish": "es", "French": "fr", "German": "de",
        "Italian": "it", "Chinese": "zh", "Russian": "ru", "Japanese": "ja", "Korean": "ko"
    }
    if not source_lang_name:
        source_lang_name = "Detect language"
        
    forced_lang = lang_map.get(source_lang_name, None) if source_lang_name != "Detect language" else None

    segments, info = whisper_model.transcribe(
        str(filename), 
        beam_size=5,
        language=forced_lang
    )
    text = " ".join(segment.text for segment in segments)
    return text, info.language

def translate_text(text, source_lang, target_lang):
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

    result = subprocess.run(
        ["say", "-v", voice, "--data-format=LEF32@22050", "-o", str(output_file), text],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        result = subprocess.run(
            ["say", "--data-format=LEF32@22050", "-o", str(output_file), text],
            capture_output=True, text=True,
        )
    if result.returncode != 0:
        st.warning(f"⚠️ Could not generate audio: {result.stderr.strip()}")
        return None
    return str(output_file)

def save_to_db(item):
    if not st.session_state.user_id:
        return
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        # Insert new item
        c.execute('''INSERT INTO history (user_id, timestamp, original, translated, orig_audio, trans_audio, source_lang, target_lang)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?)''', 
                  (st.session_state.user_id, item['timestamp'], item['original'], 
                   item['translated'], item['orig_audio'], item['trans_audio'], 
                   item['source_lang'], item['target_lang']))
        
        c.execute('''DELETE FROM history 
                     WHERE user_id = ? 
                     AND id NOT IN (
                         SELECT id FROM history 
                         WHERE user_id = ? 
                         ORDER BY id DESC 
                         LIMIT 8
                     )''', (st.session_state.user_id, st.session_state.user_id))
        
        conn.commit()
        conn.close()
    except Exception as e:
        st.error(f"Failed to save to DB: {e}")

def load_from_db():
    if not st.session_state.user_id:
        return []
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''SELECT timestamp, original, translated, orig_audio, trans_audio, source_lang, target_lang 
                     FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 8''', (st.session_state.user_id,))
        rows = c.fetchall()
        conn.close()
        
        history = []
        for r in rows:
            history.append({
                'timestamp': r[0], 'original': r[1], 'translated': r[2],
                'orig_audio': r[3], 'trans_audio': r[4],
                'source_lang': r[5], 'target_lang': r[6]
            })
        return history
    except Exception as e:
        st.error(f"Failed to load from DB: {e}")
        return []

def process_recording(audio_bytes, target_lang):
    filename = SAVE_FOLDER / datetime.now().strftime("recording_%Y%m%d_%H%M%S.webm")
    with open(filename, "wb") as f:
        f.write(audio_bytes)
        
    st.session_state.original_audio_path = str(filename)
    
    current_src_lang = st.session_state.get('source_lang', 'Detect language')
    
    text, detected_code = transcribe_audio(filename, current_src_lang)
    st.session_state.original_text = text
    
    detected_name = WHISPER_LANG_MAP.get(detected_code, "English")
    st.session_state.pending_source_lang = f"Detected: {detected_name}"
    
    st.session_state.translated_text = translate_text(
        st.session_state.original_text, detected_name, target_lang
    )
    
    audio_path = generate_ai_voice(st.session_state.translated_text, target_lang)
    st.session_state.translated_audio_path = audio_path
    st.session_state.last_target_lang = target_lang
    
    new_item = {
        'timestamp' : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'original' : st.session_state.original_text,
        'translated' : st.session_state.translated_text,
        'orig_audio' : st.session_state.original_audio_path,
        'trans_audio' : audio_path,
        'source_lang' : f"Detected: {detected_name}",
        'target_lang' : target_lang
    }
    
    st.session_state.history.insert(0, new_item)
    
    if len(st.session_state.history) > 8:
        st.session_state.history = st.session_state.history[:8]
        
    save_to_db(new_item)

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
                  'btn_bg': "#262730", 'btn_text': "#fafafa",
                  'color_scheme': "dark"} 
    else:
        colors = {'bg_color': "#ffffff", 'text_color': "#262730",
                  'input_bg': "#f0f2f6", 'border_color': "#d1d5db",
                  'btn_bg': "#f0f2f6", 'btn_text': "#262730",
                  'color_scheme': "light"} 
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
    if st.button(ICON_BARS, key="history_btn", help="Open History"):
        st.session_state.show_history = True
        st.rerun()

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
        if st.button(ICON_USER, key="user_btn", help="Account"):
            st.session_state.show_auth = True
            st.rerun()

st.divider()

# --------------------------- Main Content ----------------------------------
main_col1, swap_col, main_col2 = st.columns([1, 0.15, 1])

with main_col1:
    left_box = st.container(key="left_col")
    with left_box:
        def _source_changed():
            st.session_state.source_lang = st.session_state.source_lang_select

        _src_lang = st.session_state.get('source_lang', 'Detect language')
        _options = ["Detect language"] + LANGUAGES
        if _src_lang not in _options:
            _options.append(_src_lang)
        
        st.selectbox(
            "Source Language", _options,
            key="source_lang_select", on_change=_source_changed, label_visibility="collapsed"
        )

        def _clear_all():
            st.session_state.original_text = ""
            st.session_state.translated_text = ""
            st.session_state.original_audio_path = None
            st.session_state.translated_audio_path = None
            st.session_state.last_target_lang = None
            st.session_state.last_audio_hash = None
            st.session_state.source_lang = 'Detect language'
            st.session_state.target_lang = 'English'
            st.session_state.recorder_key_counter += 1
            if 'pending_source_lang' in st.session_state:
                del st.session_state['pending_source_lang']
            if 'source_lang_select' in st.session_state:
                del st.session_state['source_lang_select']
            if 'target_lang_select' in st.session_state:
                del st.session_state['target_lang_select']

        st.button(ICON_TIMES, key="clear_input", on_click=_clear_all)

        st.text_area("Original Text", value=st.session_state.original_text,
                     placeholder="(Original Text)", height=250,
                     label_visibility="collapsed", disabled=True)

        if st.session_state.original_audio_path:
            st.audio(str(st.session_state.original_audio_path), format="audio/webm")

with swap_col:
    st.markdown(f'<div class="swap-icon">{ICON_EXCHANGE}</div>', unsafe_allow_html=True)

with main_col2:
    def _lang_changed():
        st.session_state.target_lang = st.session_state.target_lang_select
        retranslate_for_new_lang(st.session_state.target_lang)

    st.selectbox(
        "Target Language", LANGUAGES,
        key="target_lang_select", on_change=_lang_changed, label_visibility="collapsed"
    )

    st.text_area("Translated Text", value=st.session_state.translated_text,
                 placeholder="(Translated Text)", height=250,
                 label_visibility="collapsed", disabled=True)

    if st.session_state.translated_audio_path:
        st.audio(str(st.session_state.translated_audio_path), format="audio/wav")
        
    if st.session_state.translated_text:
        safe_text = st.session_state.translated_text.replace("\\", "\\\\").replace("`", "\\`").replace("'", "\\'").replace('"', '\\"').replace("\n", "\\n")
        text_color = "#fafafa" if st.session_state.theme == 'dark' else "#262730"
        
        copy_html = f"""
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
        <div style="display: flex; justify-content: flex-start; margin-top: 10px;">
            <button onclick="navigator.clipboard.writeText('{safe_text}'); this.innerHTML='<i class=\\'fa-solid fa-check\\'></i> Copied!'; setTimeout(() => this.innerHTML='<i class=\\'fa-solid fa-copy\\'></i> Duplicate', 2000);" 
                    style="background: transparent; border: none; color: {text_color}; cursor: pointer; font-size: 16px; padding: 0; display: flex; align-items: center; gap: 6px;">
                <i class="fa-solid fa-copy"></i> Duplicate
            </button>
        </div>
        """
        components.html(copy_html, height=40)

# --------------------------- Bottom: Big Mic ----------------------------------
st.write("")

_, mid, _ = st.columns([1, 1, 1])
with mid:
    audio_bytes = audio_recorder(
        text="", 
        recording_color="#d62828", 
        icon_name="microphone", 
        icon_size="4x", 
        pause_threshold=2.0,
        key=f"big_recorder_{st.session_state.recorder_key_counter}",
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

if st.button(ICON_COG, key="settings_btn", help="Settings"):
    if st.session_state.show_settings:
        st.session_state.show_settings = False
    else:
        st.session_state.show_settings = True
        st.session_state.settings_view = 'menu'
    st.rerun()

# --------------------------- History Overlay ----------------------------------
if st.session_state.show_history:
    if st.button("Close History", key="bg_close_history"):
        st.session_state.show_history = False
        st.rerun()
        
    with st.container(key="history_panel"):
        col_title, col_close = st.columns([4, 1])
        with col_title:
            st.markdown("<h2 style='text-align: left;'>History</h2>", unsafe_allow_html=True)
        with col_close:
            if st.button(ICON_TIMES, key="close_history_btn", help="Close"):
                st.session_state.show_history = False
                st.rerun()
                
        if not st.session_state.user_id:
            st.info("👤 Please log in using the account icon (top right) to save and view your history.")
        elif not st.session_state.history:
            st.info("No history yet. Record something!")
        else:
            for i, item in enumerate(st.session_state.history):
                words = item['original'].split()
                if len(words) > 20:
                    display_text = " ".join(words[:20]) + "..."
                else:
                    display_text = item['original']
                    
                if len(display_text) > 50:
                    display_text = display_text[:50] + "..."

                def load_hist(idx=i):
                    h_item = st.session_state.history[idx]
                    st.session_state.original_text = h_item['original']
                    st.session_state.translated_text = h_item['translated']
                    st.session_state.original_audio_path = h_item['orig_audio']
                    st.session_state.translated_audio_path = h_item['trans_audio']
                    
                    st.session_state.pending_source_lang = h_item.get('source_lang', 'Detect language')
                    st.session_state.target_lang = h_item.get('target_lang', 'English')
                    st.session_state.target_lang_select = h_item.get('target_lang', 'English')
                    
                    st.session_state.show_history = False
                    
                st.button(f"📄 {display_text}", key=f"hist_{i}", on_click=load_hist, use_container_width=True)
                st.caption(f"{item['timestamp']} | Translated to: {item.get('target_lang', 'English')}")
                st.divider()

# --------------------------- Settings Overlay ----------------------------------
if st.session_state.show_settings:
    if st.button("Close Settings", key="bg_close_settings"):
        st.session_state.show_settings = False
        st.rerun()

    with st.container(key="settings_panel"):
        if st.session_state.settings_view == 'menu':
            st.markdown("<h2 style='text-align: center;'>ABOUT Translate</h2>", unsafe_allow_html=True)
            st.write("")
            if st.button("Privacy & Terms", use_container_width=True, key="btn_privacy"):
                st.session_state.settings_view = 'privacy'
                st.rerun()
            if st.button("About ABOUT Translate", use_container_width=True, key="btn_about"):
                st.session_state.settings_view = 'about'
                st.rerun()
            if st.button("Send feedback", use_container_width=True, key="btn_feedback"):
                st.session_state.settings_view = 'feedback'
                st.rerun()
            st.write("")
            st.markdown("<p style='text-align: right; font-size: 12px; opacity: 0.6;'>ABOUT Translate</p>", unsafe_allow_html=True)

        elif st.session_state.settings_view == 'privacy':
            col_title, col_close = st.columns([4, 1])
            with col_title: st.markdown("<h2 style='text-align: left;'>Privacy & Terms</h2>", unsafe_allow_html=True)
            with col_close:
                if st.button(ICON_TIMES, key="close_privacy_btn"):
                    st.session_state.settings_view = 'menu'
                    st.rerun()
            st.markdown("""**Privacy Policy**\n\nWe value your privacy. This application processes all audio and text locally on your device. No data is sent to external servers.\n\n**Terms of Service**\n\nThis tool is provided "as is". We are not responsible for any translation inaccuracies.""")
            st.markdown("<p style='text-align: right; font-size: 14px; font-weight: bold; margin-top: 30px;'>ABOUT Translate</p>", unsafe_allow_html=True)

        elif st.session_state.settings_view == 'about':
            col_title, col_close = st.columns([4, 1])
            with col_title: st.markdown("<h2 style='text-align: left;'>About</h2>", unsafe_allow_html=True)
            with col_close:
                if st.button(ICON_TIMES, key="close_about_btn"):
                    st.session_state.settings_view = 'menu'
                    st.rerun()
            st.markdown("""**ABOUT Translate**\n\nVersion 1.0.0\n\n- **Faster-Whisper**\n- **CTranslate2 (NLLB-200)**\n- **macOS `say`**""")
            st.markdown("<p style='text-align: right; font-size: 14px; font-weight: bold; margin-top: 30px;'>ABOUT Translate</p>", unsafe_allow_html=True)

        elif st.session_state.settings_view == 'feedback':
            col_title, col_close = st.columns([4, 1])
            with col_title: st.markdown("<h2 style='text-align: left;'>Send Feedback</h2>", unsafe_allow_html=True)
            with col_close:
                if st.button(ICON_TIMES, key="close_feedback_btn"):
                    st.session_state.settings_view = 'menu'
                    st.rerun()
            st.markdown(f"""
            <form action="https://formsubmit.co/mm13269325239@gmail.com" method="POST" style="display: flex; flex-direction: column; gap: 10px; margin-top: 15px;">
                <input type="text" name="name" placeholder="Your Name (Optional)" style="padding: 10px; border-radius: 8px; border: 1px solid {'#4a4a4a' if st.session_state.theme == 'dark' else '#d1d5db'}; background-color: {'#262730' if st.session_state.theme == 'dark' else '#f0f2f6'}; color: {'#fafafa' if st.session_state.theme == 'dark' else '#262730'};">
                <textarea name="message" placeholder="What can we improve?" required style="padding: 10px; border-radius: 8px; border: 1px solid {'#4a4a4a' if st.session_state.theme == 'dark' else '#d1d5db'}; background-color: {'#262730' if st.session_state.theme == 'dark' else '#f0f2f6'}; color: {'#fafafa' if st.session_state.theme == 'dark' else '#262730'}; height: 100px;"></textarea>
                <input type="hidden" name="_captcha" value="false">
                <button type="submit" style="padding: 10px; border-radius: 8px; border: none; background-color: {'#262730' if st.session_state.theme == 'dark' else '#f0f2f6'}; color: {'#fafafa' if st.session_state.theme == 'dark' else '#262730'}; cursor: pointer; font-weight: bold; border: 1px solid {'#4a4a4a' if st.session_state.theme == 'dark' else '#d1d5db'};">Send Feedback</button>
            </form>
            """, unsafe_allow_html=True)
            st.markdown("<p style='text-align: right; font-size: 14px; font-weight: bold; margin-top: 30px;'>ABOUT Translate</p>", unsafe_allow_html=True)

# --------------------------- Auth Overlay ----------------------------------
if st.session_state.show_auth:
    if st.button("Close Auth", key="bg_close_auth"):
        st.session_state.show_auth = False
        st.rerun()

    with st.container(key="auth_panel"):
        col_title, col_close = st.columns([4, 1])
        with col_title:
            st.markdown("<h2 style='text-align: left;'>Account</h2>", unsafe_allow_html=True)
        with col_close:
            if st.button(ICON_TIMES, key="close_auth_btn"):
                st.session_state.show_auth = False
                st.rerun()

        if st.session_state.user_id:
            st.success(f"Logged in as: **{st.session_state.username}**")
            if st.button("Logout", use_container_width=True, key="btn_logout"):
                st.session_state.user_id = None
                st.session_state.username = None
                st.session_state.history = []
                st.session_state.show_auth = False
                st.rerun()
        else:
            tab1, tab2 = st.tabs(["Login", "Register"])
            
            with tab1:
                with st.form("login_form"):
                    login_user = st.text_input("Username")
                    login_pw = st.text_input("Password", type="password")
                    submit_login = st.form_submit_button("Login", use_container_width=True)

                    if submit_login:
                        conn = sqlite3.connect(DB_PATH)
                        c = conn.cursor()
                        c.execute("SELECT id, username, password_hash FROM users WHERE username = ?", (login_user,))
                        user = c.fetchone()
                        conn.close()
                        
                        if user and user[2] == hash_password(login_pw):
                            st.session_state.user_id = user[0]
                            st.session_state.username = user[1]
                            st.session_state.history = load_from_db()
                            st.session_state.show_auth = False
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")
                        
            with tab2:
                with st.form("register_form"):
                    reg_user = st.text_input("New Username")
                    reg_pw = st.text_input("New Password", type="password")
                    submit_reg = st.form_submit_button("Register", use_container_width=True)

                    if submit_reg:
                        if not reg_user or not reg_pw:
                            st.warning("Please fill in all fields.")
                        else:
                            try:
                                conn = sqlite3.connect(DB_PATH)
                                c = conn.cursor()
                                c.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", (reg_user, hash_password(reg_pw)))
                                conn.commit()
                                conn.close()
                                st.success("Account created! You can now log in.")
                            except sqlite3.IntegrityError:
                                st.error("Username already exists.")