"""
앱 전체 공통 스타일 (app.py에서 한 번 호출 → 시작 화면 · ALD · CVD · PVD 모두 적용)

- 글꼴: IBM Plex Sans KR (본문) · IBM Plex Mono (숫자)  — Google Fonts에서 불러옴
- 색 · 모서리 둥글기는 .streamlit/config.toml 테마에서 정함
- 아이콘 글꼴(Material Symbols)이 깨지지 않도록 span 전체가 아니라 글자가 들어가는 요소에만 글꼴을 지정함
"""
import streamlit as st

FONT_URL = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600"
            "&family=IBM+Plex+Sans+KR:wght@400;500;600;700&display=swap")
SANS = "'IBM Plex Sans KR', 'Source Sans Pro', sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, Menlo, monospace"

_CSS = """
<style>
@import url('__FONT_URL__');

/* 본문 글꼴 */
html, body, .stApp,
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp th, .stApp td, .stApp summary,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"],
.stApp [data-baseweb="select"] div {
  font-family: __SANS__;
}
.stApp h1 { font-weight: 700; letter-spacing: -0.02em; }
.stApp h2, .stApp h3, .stApp h4, .stApp h5 { font-weight: 600; letter-spacing: -0.01em; }

/* 숫자는 고정폭 */
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] *,
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid^="stSliderTickBar"] {
  font-family: __MONO__;
}

/* KPI 카드 */
.stApp [data-testid="stMetric"] {
  background: #FFFFFF;
  border: 1px solid #E2E6EA;
  border-radius: 12px;
  padding: 12px 14px;
}
.stApp [data-testid="stMetricLabel"] p { color: #5B6470; font-size: 0.82rem; }

/* 버튼 글자 */
.stApp .stButton button p, .stApp .stFormSubmitButton button p { font-weight: 600; }

/* 위쪽 Streamlit 헤더 바를 투명하게 */
header[data-testid="stHeader"] { background: transparent; }
</style>
"""


def apply_theme():
    css = _CSS.replace("__FONT_URL__", FONT_URL).replace("__SANS__", SANS).replace("__MONO__", MONO)
    st.markdown(css, unsafe_allow_html=True)
