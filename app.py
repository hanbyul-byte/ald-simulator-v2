"""
박막 공정 시뮬레이터 — 시작 화면 (공정 선택)

실행:  streamlit run app.py

화면 구성
- 공정 선택 화면: ALD / CVD / PVD 중 하나를 고름
- ALD → ald_sim.py  (TDMA-Hf · Langmuir 포화 + 전구체 소모 모델, 논문 데이터 보정)
- CVD → cvd_sim.py  (중심 두께: 경계층 물질 전달 + 아레니우스 표면 반응 · 반경 분포: 논문 보정 프로파일)
- PVD → pvd_sim.py  (평면 타깃 스퍼터링 · 코사인 방출 + 거리 감소 + Ar 충돌 감쇠 → 중심 기준 상대 두께)
주소 뒤에 ?process=ald · ?process=cvd · ?process=pvd 를 붙이면 해당 시뮬레이터로 바로 열림

디자인
- 앱 전체 색 · 모서리: .streamlit/config.toml  /  글꼴 · KPI 카드: ui.py
- 시작 화면 카드 · 그림: 이 파일 (HTML은 한 줄로 합쳐서 st.markdown에 넣음 — 줄바꿈 · 들여쓰기가 있으면
  Markdown이 코드 블록으로 바꿔 버릴 수 있어서)
"""
import inspect
import runpy
from pathlib import Path

import streamlit as st

import ui
from nav import PROCESSES, go

HERE = Path(__file__).parent
PAGES = {"ald": HERE / "ald_sim.py", "cvd": HERE / "cvd_sim.py", "pvd": HERE / "pvd_sim.py"}
REPO_URL = "https://github.com/hanbyul-byte/ald-simulator-v2"

st.set_page_config(page_title="박막 공정 시뮬레이터", page_icon="🧪", layout="wide")
ui.apply_theme()

ss = st.session_state
if "process" not in ss:
    q = st.query_params.get("process")
    ss.process = q if q in PROCESSES else None

# ---------------------------------------------------------------------------
# 각 시뮬레이터 화면
# ---------------------------------------------------------------------------
if ss.process in PAGES:
    runpy.run_path(str(PAGES[ss.process]), run_name="__main__")
    st.stop()


# ---------------------------------------------------------------------------
# 공정 선택 화면
# ---------------------------------------------------------------------------
def one_line(html):
    """줄바꿈 · 들여쓰기를 없애서 Markdown이 HTML을 그대로 두게 함"""
    return " ".join(html.split())


# 카드 위쪽 그림 (장식용 SVG)
ART_ALD = """
<svg width="300" height="130" viewBox="0 0 300 130" aria-hidden="true">
<rect x="20" y="104" width="260" height="20" rx="3" fill="#C5D0D5"/>
<g fill="#0D7F74">
<circle cx="30" cy="96" r="7"/><circle cx="46" cy="96" r="7"/><circle cx="62" cy="96" r="7"/><circle cx="78" cy="96" r="7"/>
<circle cx="94" cy="96" r="7"/><circle cx="110" cy="96" r="7"/><circle cx="126" cy="96" r="7"/><circle cx="142" cy="96" r="7"/>
<circle cx="158" cy="96" r="7"/><circle cx="174" cy="96" r="7"/><circle cx="190" cy="96" r="7"/><circle cx="206" cy="96" r="7"/>
<circle cx="222" cy="96" r="7"/><circle cx="238" cy="96" r="7"/><circle cx="254" cy="96" r="7"/><circle cx="270" cy="96" r="7"/>
</g>
<g fill="#6FBDB2">
<circle cx="30" cy="82" r="7"/><circle cx="46" cy="82" r="7"/><circle cx="62" cy="82" r="7"/><circle cx="78" cy="82" r="7"/>
<circle cx="94" cy="82" r="7"/><circle cx="110" cy="82" r="7"/><circle cx="126" cy="82" r="7"/><circle cx="142" cy="82" r="7"/>
<circle cx="174" cy="82" r="7"/><circle cx="206" cy="82" r="7"/>
</g>
<g fill="none" stroke="#6E8F8B" stroke-width="1.6">
<path d="M158 30v32M152 56l6 7 6-7"/><path d="M222 22v40M216 56l6 7 6-7"/><path d="M258 34v28M252 56l6 7 6-7"/>
</g>
<g fill="#EB6834"><circle cx="158" cy="22" r="6"/><circle cx="222" cy="14" r="6"/><circle cx="258" cy="26" r="6"/></g>
</svg>
"""

ART_CVD = """
<svg width="300" height="130" viewBox="0 0 300 130" aria-hidden="true">
<g fill="none" stroke="#6E8F8B" stroke-width="1.6" stroke-linecap="round">
<path d="M18 26h236M246 20l8 6-8 6"/><path d="M18 44h236M246 38l8 6-8 6"/><path d="M18 62h236M246 56l8 6-8 6"/>
</g>
<path d="M50 84 Q150 64 262 60" fill="none" stroke="#EB6834" stroke-width="1.6" stroke-dasharray="5 4"/>
<ellipse cx="150" cy="104" rx="118" ry="18" fill="#C5D0D5"/>
<ellipse cx="150" cy="99" rx="86" ry="12" fill="#0D7F74"/>
<ellipse cx="150" cy="99" rx="54" ry="7.5" fill="none" stroke="#FFFFFF" stroke-opacity="0.45"/>
<path d="M112 124 Q150 132 188 124M182 120l7 4-7 4" fill="none" stroke="#6E8F8B" stroke-width="1.6"/>
</svg>
"""

ART_PVD = """
<svg width="300" height="130" viewBox="0 0 300 130" aria-hidden="true">
<rect x="80" y="10" width="140" height="16" rx="3" fill="#3A4450"/>
<g stroke="#6E8F8B" stroke-width="1.3" stroke-dasharray="4 4" fill="none">
<path d="M110 28 L80 108"/><path d="M130 28 L118 108"/><path d="M150 28 L150 108"/><path d="M170 28 L182 108"/><path d="M190 28 L220 108"/>
</g>
<g fill="#EB6834">
<circle cx="96" cy="66" r="4"/><circle cx="124" cy="52" r="4"/><circle cx="150" cy="78" r="4"/><circle cx="178" cy="58" r="4"/><circle cx="206" cy="72" r="4"/>
</g>
<ellipse cx="150" cy="114" rx="92" ry="10" fill="#0D7F74"/>
</svg>
"""

LOGO = """
<svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
<circle cx="14" cy="14" r="12" fill="#0D7F74"/>
<circle cx="14" cy="14" r="7.5" fill="none" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="1.2"/>
<circle cx="14" cy="14" r="3.5" fill="none" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="1.2"/>
<rect x="11" y="1" width="6" height="2.4" rx="1" fill="#FFFFFF"/>
</svg>
"""

CARDS = [
    dict(key="ald", name="ALD", en="Atomic Layer Deposition", ko="원자층 증착", art=ART_ALD),
    dict(key="cvd", name="CVD", en="Chemical Vapor Deposition", ko="화학 기상 증착", art=ART_CVD),
    dict(key="pvd", name="PVD", en="Physical Vapor Deposition", ko="물리 기상 증착", art=ART_PVD),
]

LANDING_CSS = """
<style>
/* 시작 화면만: 너무 넓게 퍼지지 않도록 가운데 1200px */
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1200px; padding-top: 2.5rem; padding-left: 2rem; padding-right: 2rem;
}
.pl-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 2.6rem; }
.pl-brand { display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 600; letter-spacing: -0.01em; color: #14181F; }
.stApp a.pl-gh { display: inline-flex; align-items: center; gap: 6px; padding: 9px 14px; border: 1px solid #D9DEE3;
  border-radius: 10px; background: #FFFFFF; color: #3D4552; font-size: 14px; font-weight: 500; text-decoration: none; }
.stApp a.pl-gh:hover { border-color: #0D7F74; color: #0D7F74; }
.pl-eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; font-weight: 500; letter-spacing: 0.12em; color: #0D7F74; }
.pl-h1 { font-size: 40px; line-height: 1.25; font-weight: 700; letter-spacing: -0.02em; color: #14181F; margin: 14px 0; }
.pl-sub { font-size: 16.5px; line-height: 1.7; color: #4C5563; max-width: 760px; margin-bottom: 2.4rem; }
/* 공정 카드 (A안): 그림 · 공정 이름 크게 · 테두리 버튼 */
.pc-art { height: 150px; border-radius: 12px; background: #F3F6F7; display: flex; align-items: center; justify-content: center;
  overflow: hidden; margin-bottom: 16px; transition: background 0.15s; }
.pc-art svg { max-width: 92%; height: auto; }
.pc-name { padding: 0 4px; font-size: 26px; line-height: 1.3; font-weight: 700; letter-spacing: -0.01em; color: #14181F; }
.pc-sub { padding: 0 4px; font-size: 14.5px; color: #5B6470; margin-bottom: 1.4rem; }  /* 버튼과 한 줄 띄움 */
.stApp .stButton button { min-height: 44px; background: #FFFFFF; border: 1px solid #D5DBE0; color: #14181F;
  transition: background 0.15s, border-color 0.15s, color 0.15s; }
/* 마우스를 올리면: 버튼 청록으로 채움 · 그림 배경 살짝 청록 · 카드 테두리 청록 */
.stApp .stButton button:hover,
.stApp [class*="st-key-pcard_"]:hover .stButton button { background: #0D7F74; border-color: #0D7F74; color: #FFFFFF; }
.stApp .stButton button:hover p,
.stApp [class*="st-key-pcard_"]:hover .stButton button p { color: #FFFFFF; }
.stApp [class*="st-key-pcard_"]:hover .pc-art { background: #E6F2F0; }
.stApp [class*="st-key-pcard_"]:hover,
.stApp [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-pcard_"]:hover),
.stApp [data-testid="stVerticalBlockBorderWrapper"]:has(> [class*="st-key-pcard_"]:hover) { border-color: #0D7F74; }
.pl-foot { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 13px; color: #5B6470;
  margin-top: 2.4rem; padding-top: 20px; border-top: 1px solid #E2E6EA; }
.stApp .pl-foot code { font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; background: #F5F7F8; border: 1px solid #E2E6EA;
  border-radius: 6px; padding: 3px 7px; color: #3D4552; }
@media (max-width: 640px) { .pl-h1 { font-size: 30px; } }
</style>
"""

st.markdown(LANDING_CSS, unsafe_allow_html=True)

# 머리말
st.markdown(one_line(f"""
<div class="pl-top">
  <div class="pl-brand">{LOGO}<span>박막 공정 시뮬레이터</span></div>
  <a class="pl-gh" href="{REPO_URL}" target="_blank" rel="noopener">GitHub 저장소
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
    <path d="M7 17L17 7M9 7h8v8"/></svg></a>
</div>
<div class="pl-eyebrow">THIN FILM PROCESS SIMULATOR · ALD / CVD / PVD</div>
<div class="pl-h1" role="heading" aria-level="1">공정 조건을 바꾸면,<br>웨이퍼 두께 분포가 바로 계산됩니다</div>
<div class="pl-sub">세 가지 증착 공정을 물리 모델로 계산하고, 모델 상수는 논문 실측 데이터로 보정했습니다.
시뮬레이터를 하나 골라 시작하세요.</div>
"""), unsafe_allow_html=True)

# 공정 카드
# key를 주면 카드에 'st-key-pcard_ald' 같은 CSS 이름이 붙어서, 카드에 마우스를 올렸을 때 효과를 줄 수 있음
# (container의 key는 Streamlit 1.39부터 — 옛 버전이면 key 없이 그림. 그때는 버튼에 올렸을 때만 효과)
CARD_KEY_OK = "key" in inspect.signature(st.container).parameters

cols = st.columns(len(CARDS), gap="medium")
for col, card in zip(cols, CARDS):
    with col:
        box = st.container(border=True, key=f"pcard_{card['key']}") if CARD_KEY_OK else st.container(border=True)
        with box:
            st.markdown(one_line(f"""
<div class="pc-art">{card['art']}</div>
<div class="pc-name" role="heading" aria-level="2">{card['name']}</div>
<div class="pc-sub">{card['ko']} · {card['en']}</div>
"""), unsafe_allow_html=True)
            st.button(
                "시뮬레이터 열기  →",
                key=f"open_{card['key']}",
                help=f"{card['name']} 시뮬레이터 열기",
                on_click=go,
                args=(card["key"],),
                use_container_width=True,
            )

# 바닥글
st.markdown(one_line("""
<div class="pl-foot"><span>바로 열기:</span>
<code>?process=ald</code><code>?process=cvd</code><code>?process=pvd</code>
<span>주소 뒤에 붙이면 해당 시뮬레이터가 바로 열립니다</span></div>
"""), unsafe_allow_html=True)
