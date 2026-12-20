"""Small, responsive visual layer; all actions stay native Streamlit widgets."""
import streamlit as st

_THEME = """
<style>
[data-testid="stMainBlockContainer"] {max-width:1240px; padding-top:2.8rem;}
.crop-hero {display:grid;grid-template-columns:minmax(0,1fr) minmax(210px,.46fr);
 align-items:center;gap:1.2rem;position:relative;overflow:hidden;
 padding:clamp(1.4rem,4vw,3.6rem);border-radius:26px;min-height:260px;
 background:radial-gradient(ellipse at 90% 15%,#315841 0%,transparent 48%),#102c23;
 border:1px solid #44765b;color:#f1faee;}
.crop-hero h1 {font-size:clamp(2.2rem,5.8vw,4.55rem);line-height:.99;
 letter-spacing:-.055em;font-weight:800;margin:.45rem 0 1rem;color:#f1faee;padding:0;}
.crop-hero p {font-size:clamp(.97rem,2vw,1.18rem);line-height:1.55;
 color:#d1e4d2;max-width:38ch;margin:.7rem 0 1.25rem;}
.crop-kicker {font:700 .72rem/1.4 ui-monospace,monospace;color:#b6dcac;letter-spacing:.13em;}
.crop-tags {display:flex;flex-wrap:wrap;gap:.38rem;}
.crop-tags span {border:1px solid #60846b;border-radius:999px;padding:.20rem .60rem;color:#e5f3df;font-size:.78rem;}
.crop-hero svg {width:100%;max-height:250px;opacity:.93;}
[class*="st-key-field_tool_"] [data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;}
@media(max-width:680px){.crop-hero{grid-template-columns:1fr;min-height:0;}
 .crop-hero svg{display:none;} [data-testid="stMainBlockContainer"]{padding-top:1.7rem;}}
</style>
"""


def install_theme() -> None:
    st.html(_THEME)


def render_field_hero() -> None:
    st.html("""
    <div class="crop-hero">
      <div>
        <div class="crop-kicker">CROPHEALTH AI / FIELD DESK</div>
        <h1>Inspect leaves.<br>Explore field conditions.</h1>
        <p>Scan a leaf for signs of disease or pests, then check local weather and compare field scenarios.</p>
        <div class="crop-tags"><span>Cashew</span><span>Cassava</span><span>Maize</span><span>Tomato</span></div>
      </div>
      <svg aria-hidden="true" viewBox="0 0 310 250" fill="none" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="cropLeaf" x1="83" y1="164" x2="232" y2="52" gradientUnits="userSpaceOnUse">
            <stop stop-color="#4a8051"/><stop offset="1" stop-color="#bddd91"/>
          </linearGradient>
          <pattern id="cropGrid" width="20" height="20" patternUnits="userSpaceOnUse">
            <path d="M20 0H0v20" stroke="#63866e" stroke-opacity=".32"/>
          </pattern>
        </defs>
        <rect x="27" y="14" width="256" height="213" rx="20" fill="#172e24" stroke="#709a73"/>
        <rect x="42" y="29" width="226" height="183" rx="12" fill="url(#cropGrid)"/>
        <path d="M76 168C80 95 134 56 234 47C228 119 191 174 124 180C104 182 87 177 76 168Z"
              fill="url(#cropLeaf)" stroke="#e4f4bc" stroke-width="1.5"/>
        <path d="M63 196 209 69M100 165l-4-30m29 9-3-43m24 24 4-44m-6 46 45-1m-66 19 43 2"
              stroke="#244e36" stroke-width="2" stroke-linecap="round"/>
        <circle cx="158" cy="114" r="17" stroke="#e9fabb" stroke-dasharray="3 4"/>
        <path d="M42 59V29h30m166 0h30v30M42 182v30h30m166 0h30v-30"
              stroke="#d8eca4" stroke-width="2"/>
        <path d="M43 114h224" stroke="#e8facd" stroke-opacity=".68" stroke-dasharray="5 5"/>
      </svg>
    </div>
    """)
