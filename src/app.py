import streamlit as st
from langdetect import detect, LangDetectException
from spellchecker import SpellChecker
from nltk.tokenize import wordpunct_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer
from deep_translator import GoogleTranslator
import langcodes

# ── Constants ──────────────────────────────────────────────────────────────────
SPELL_LANGS = {"en", "es", "fr", "pt", "de", "ru", "ar", "eu", "lv", "nl"}

TARGET_LANGS = {
    "English": "en",
    "Vietnamese": "vi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese (Simplified)": "zh-CN",
    "Portuguese": "pt",
    "Russian": "ru",
}

MIN_INPUT_LENGTH = 3

EXAMPLES_T = [
    "Hôm nay trời rất đẹp.",
    "L'intelligence artificielle transforme notre monde.",
    "The quick brown fox jumps over the lazy dog.",
]

EXAMPLES_S = [
    "I havv a speling mistaek.",
    "Thiss sentennce haz severall erors.",
    "She goed to the store and buyed some appls.",
]

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="NLP Pipeline Demo", layout="centered")


# ── Helper functions ───────────────────────────────────────────────────────────
@st.cache_resource
def get_spellchecker(code: str) -> SpellChecker:
    return SpellChecker(language=code)


def language_name(code: str) -> str:
    try:
        return langcodes.Language.get(code).display_name()
    except Exception:
        return code


def detect_language(raw: str):
    try:
        return detect(raw)
    except LangDetectException:
        return None


# ── Pipeline functions ─────────────────────────────────────────────────────────
def fix_typos(text: str, code: str) -> tuple[str, bool]:
    checker = get_spellchecker(code)
    tokens = wordpunct_tokenize(text)
    corrected = []
    changed = False
    for tok in tokens:
        # Only attempt correction on alphabetic tokens longer than 1 char
        if tok.isalpha() and len(tok) > 1:
            fixed = checker.correction(tok)
            if fixed and fixed != tok:
                corrected.append(fixed)
                changed = True
            else:
                corrected.append(tok)
        else:
            corrected.append(tok)
    detok = TreebankWordDetokenizer().detokenize(corrected)
    return detok, changed


def run_translation(text: str, target_code: str) -> dict:
    src = detect_language(text)
    if src is None:
        return {"ok": False, "error": "Could not detect source language."}
    if src == target_code:
        return {"ok": True, "translated": text, "src": src, "skipped": True}
    try:
        translated = GoogleTranslator(source=src, target=target_code).translate(text)
        return {"ok": True, "translated": translated, "src": src, "skipped": False}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def run_spellcheck(text: str) -> dict:
    code = detect_language(text)
    if code is None:
        return {"ok": False, "error": "Could not detect language."}
    if code not in SPELL_LANGS:
        return {
            "ok": False,
            "error": f"Spell-check not supported for: {language_name(code)} ({code}).",
        }
    fixed, changed = fix_typos(text, code)
    return {"ok": True, "fixed": fixed, "changed": changed, "lang": code}


# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("NLP Pipeline Demo")

tab_t, tab_s = st.tabs(["Dịch văn bản", "Sửa lỗi chính tả"])

# ── Tab 1: Translation ─────────────────────────────────────────────────────────
with tab_t:
    st.header("Dịch văn bản")

    with st.expander("Xem ví dụ"):
        for ex in EXAMPLES_T:
            st.write(f"• {ex}")

    with st.form("form_t"):
        text_t = st.text_area("Nhập văn bản cần dịch:", height=150, key="input_t")
        target_name = st.selectbox("Ngôn ngữ đích:", list(TARGET_LANGS.keys()))
        submitted_t = st.form_submit_button("Dịch")

    if submitted_t:
        if len(text_t.strip()) < MIN_INPUT_LENGTH:
            st.warning(f"Vui lòng nhập ít nhất {MIN_INPUT_LENGTH} ký tự.")
        else:
            # ── Placeholder 1 ──────────────────────────────────────────────────
            # Call run_translation and persist the result dict so the display
            # block below survives Streamlit reruns without re-running the API.
            st.session_state.res_t = run_translation(
                text_t.strip(), TARGET_LANGS[target_name]
            )

    # Render result from session state (survives reruns)
    if "res_t" in st.session_state:
        res = st.session_state.res_t
        if not res["ok"]:
            st.error(res["error"])
        elif res["skipped"]:
            st.info(
                f"Văn bản đã ở ngôn ngữ đích "
                f"({language_name(res['src'])}) — không cần dịch."
            )
            st.write(res["translated"])
        else:
            st.success(
                f"Dịch từ **{language_name(res['src'])}** sang **{target_name}**"
            )
            st.write(res["translated"])

# ── Tab 2: Spellcheck ──────────────────────────────────────────────────────────
with tab_s:
    st.header("Sửa lỗi chính tả")

    with st.expander("Xem ví dụ"):
        for ex in EXAMPLES_S:
            st.write(f"• {ex}")

    with st.form("form_s"):
        text_s = st.text_area("Nhập văn bản cần kiểm tra:", height=150, key="input_s")
        submitted_s = st.form_submit_button("Kiểm tra")

    if submitted_s:
        if len(text_s.strip()) < MIN_INPUT_LENGTH:
            st.warning(f"Vui lòng nhập ít nhất {MIN_INPUT_LENGTH} ký tự.")
        else:
            # ── Placeholder 2 ──────────────────────────────────────────────────
            # Call run_spellcheck and persist so display survives reruns.
            st.session_state.res_s = run_spellcheck(text_s.strip())

    # Render result from session state
    if "res_s" in st.session_state:
        res = st.session_state.res_s
        if not res["ok"]:
            st.error(res["error"])
        else:
            # Show detected language so the user knows which dictionary was used
            st.write(
                f"**Ngôn ngữ phát hiện:** "
                f"{language_name(res['lang'])} ({res['lang']})"
            )
            if res["changed"]:
                st.success("Đã sửa lỗi chính tả:")
                st.write(res["fixed"])
            else:
                st.info("Không phát hiện lỗi chính tả.")
                st.write(res["fixed"])
