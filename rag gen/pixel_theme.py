"""16-bit fantasy skin for BUBU PIXBOT. All art is generated in code."""
import base64, math, random

import streamlit as st

PALETTE = {
    "scheme": "light", "bg": "#6fb7ee", "sidebar": "#8a5a2b", "surface": "#fbf1d6", "surface2": "#fff8e6",
    "sunken": "#ecd9a8", "rule": "#c9a76a", "ink": "#3a2414", "slate": "#6b4a2e",
    "accent": "#8a5a2b", "accent-fg": "#fff3d6", "accent-ink": "#5a3519",
    "accent-soft": "#f3dfae", "accent-line": "#c98b45", "user-bg": "#cde7fb",
    "danger": "#9b2c2c", "danger-soft": "#fbe3dc", "danger-line": "#d99a8c",
    "warn": "#6b4300", "warn-soft": "#fbeab8", "warn-line": "#d9b45c",
    "ok": "#2f8a3a", "ok-glow": "rgba(47,138,58,.3)", "code-bg": "#efe0b6", "code-ink": "#5a2f12",
    "mark": "#ffe28a", "shadow": "none",
}


def _uri(w, h, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" shape-rendering="crispEdges" '
           f'preserveAspectRatio="xMidYMax slice">{body}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def _r(x, y, w, h, c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'


def _sprite(rows, pal):
    body = "".join(_r(x, y, 1, 1, pal[ch]) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch in pal)
    return _uri(len(rows[0]), len(rows), body)


CAT = ["kk........kk", "kOk......kOk", "kOOkkkkkkOOk", "kOOOOOOOOOOk", "kOKOOOOOOKOk", "kOOOOnnOOOOk",
       "kWOOOOOOOOWk", ".kWWOOOOWWk.", ".kOOOWWOOOk.", ".kOOOWWOOOk.", ".kOOOOOOOOk.", ".kWWk..kWWk.", "..kk....kk.."]
HEART = [".kk.kk.", "kRWkRRk", "kRRRRRk", ".kRRRk.", "..kRk..", "...k..."]
USER = ["...kkkk...", "..kSSSSk..", "..kSKSKk..", "..kSSSSk..", "...kkkk...", ".kBBBBBBk.", "kBBBBBBBBk"]


def _scene():
    W, H, rnd = 384, 216, random.Random(5)
    b = [_r(0, i * 30, W, 36, c) for i, c in enumerate(("#4698e2", "#5aaaea", "#70baf0", "#8acaf5", "#a8daf9", "#a8daf9"))]
    for x, y in ((46, 26), (170, 14), (262, 42), (340, 18)):
        b += [_r(x + 6, y - 3, 11, 3, "#fff"), _r(x, y, 28, 4, "#fff"), _r(x + 3, y + 4, 22, 2, "#cde2f6")]

    def ridge(base, amp, f, ph, col, snow=None):
        for x in range(0, W, 2):
            top = int(base - amp * abs(math.sin(x / f + ph)))
            b.append(_r(x, top, 2, 165 - top, col))
            if snow and base - top > amp * .55:
                b.append(_r(x, top, 2, 7, snow))

    ridge(150, 64, 26, .9, "#6886b0", "#f4faff")
    ridge(156, 34, 15, 2.2, "#468060")
    b.append(_r(0, 152, W, 30, "#3686d6"))
    b += [_r(rnd.randrange(W), rnd.randrange(155, 176), 5, 1, "#96cdf6") for _ in range(60)]
    b += [_r(190, 148, 64, 5, "#8a5a30")] + [_r(x, 153, 5, 18, "#60401f") for x in (196, 220, 244)]
    b += [_r(318, 140, 56, 40, "#50963c"), _r(326, 108, 40, 34, "#cec4b8"), _r(334, 90, 24, 20, "#d6ccc0")]
    for x, top, half in ((325, 80, 9), (367, 80, 9), (346, 70, 14)):
        b.append(_r(x - 7, top + 16, 14, 46, "#beb4aa"))
        b += [_r(x - half * i // 8, top + i * 2, 2 * (half * i // 8) + 1, 2, "#ce3e3e") for i in range(9)]
        b += [_r(x - 1, top + 24, 3, 6, "#46384a"), _r(x, top - 7, 1, 8, "#3c281e"), _r(x + 1, top - 7, 6, 3, "#f05050")]
    for x in range(0, W, 4):
        top = 174 + int(2 * math.sin(x / 18))
        b += [_r(x, top, 4, H - top, "#56a034"), _r(x, top, 4, 2, "#7ec44a")]
    b += [_r(0, 202, W, 14, "#6e4a2a")]
    b += [_r(x, 204 + (x % 3) * 2, 8, 5, "#92683e") for x in range(3, W, 13)]
    for x in (94, 134, 286):
        b += [_r(x - 1, 168, 3, 10, "#644022")]
        b += [_r(x - i, 142 + i * 2, 2 * i + 1, 2, "#2e8042") for i in range(14)]
    b += [_r(0, 40, 18, 170, "#6e4624"), _r(11, 40, 3, 170, "#8c5c30")]
    for x, y, w in ((-10, 0, 60), (30, 8, 28), (-6, 34, 52), (-12, 60, 38)):
        b += [_r(x, y + 6, w, 22, "#2e6e34"), _r(x + 6, y, w - 12, 34, "#2e6e34"), _r(x + 10, y + 4, w - 24, 12, "#4c963c")]
    for _ in range(55):
        x, y = rnd.randrange(24, W - 6), rnd.randrange(182, 199)
        b += [_r(x, y, 3, 1, "#fffaeb"), _r(x + 1, y - 1, 1, 3, "#fffaeb"), _r(x + 1, y, 1, 1, "#fac83c")]
    return _uri(W, H, "".join(b))


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400;600;700&family=Silkscreen:wght@400;700&display=swap');
:root{--bd:#3b2312;--notch:0 -4px 0 var(--bd),0 4px 0 var(--bd),-4px 0 0 var(--bd),4px 0 0 var(--bd),0 10px 0 rgba(40,20,5,.28)}
.stApp{background:#6fb7ee url(@SCENE@) center bottom/cover fixed!important}
[data-testid="stAppViewContainer"],[data-testid="stMain"],header[data-testid="stHeader"],[data-testid="stBottom"],[data-testid="stBottom"]>div{background:transparent!important}
[data-testid="stBottom"]::before{display:none}
.stApp :is(p,li,label,input,textarea,td,th,summary,small){font-family:'Pixelify Sans',sans-serif}
.stApp :is(h1,h2,h3,.brand,.side-title,.section-h,.meta-k,.cite){font-family:'Silkscreen',monospace!important}
.stApp button p{font-family:'Pixelify Sans',sans-serif;font-weight:700}
[data-testid="stMainBlockContainer"],[data-testid="stBottomBlockContainer"]{max-width:960px}
.stApp :is(.hdr,.strip,.empty,[data-testid="stChatMessage"],[data-testid="stChatInput"]){background:var(--surface)!important;border:0!important;border-radius:0!important;box-shadow:var(--notch)!important;margin-left:4px;margin-right:4px}
.stApp .hdr{padding:1rem 1.4rem;text-align:center;margin-bottom:1.4rem}
.stApp .hdr-row{justify-content:center}
.stApp .hdr h1{text-transform:uppercase;font-size:2.1rem;text-shadow:3px 3px 0 #e2a455}
.stApp .hdr p{margin:.3rem auto 0}
.stApp .mark{-webkit-mask:none!important;mask:none!important;background:url(@CAT@) center/contain no-repeat!important;width:34px!important;height:36px!important}
.stApp .strip{margin-bottom:1.4rem}
[data-testid="stSidebar"]{background:repeating-linear-gradient(90deg,#8a5a2b 0 30px,#744820 30px 34px)!important;border-right:6px solid var(--bd)}
[data-testid="stSidebarUserContent"]{background:var(--surface);margin:0 12px 20px;padding:1rem .9rem;box-shadow:var(--notch)}
.stApp .brand{background:#e2a455;box-shadow:var(--notch);padding:.6rem;color:#3b1f0b;margin:0 4px .7rem}
.stApp .side-title{background:#e2a455!important;color:#3b1f0b;border:0!important;box-shadow:var(--notch);padding:.45rem .7rem!important;margin:1.4rem 4px .9rem!important}
.stApp :is([data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="select"]>div,[data-testid="stFileUploaderDropzone"],[data-testid="stExpander"] details,[data-testid="stStatus"]){background:#fffaf0!important;color:var(--ink)!important;border:3px solid var(--bd)!important;border-radius:0!important}
.stApp [data-testid="stFileUploaderDropzone"]{border-style:dashed!important}
.stApp :is([data-testid^="stBaseButton"],[data-testid="stDownloadButton"] button){background:#f6c445!important;color:var(--bd)!important;border:3px solid var(--bd)!important;border-radius:0!important;box-shadow:0 4px 0 #8a5a2b}
.stApp :is([data-testid^="stBaseButton"]):active{transform:translateY(3px);box-shadow:none}
.stApp [data-testid="stBaseButton-segmented_controlActive"]{background:#8a5a2b!important;color:#fff3d6!important}
.stApp button:focus-visible{outline:3px solid #1d5fb0!important;outline-offset:2px}
.stApp [data-testid="stChatMessage"]{padding:1rem 1.2rem;margin-bottom:1.2rem;color:var(--ink)}
.stApp [data-testid="stChatMessage"]:has(.role-user){background:#cde7fb!important}
.stApp [data-testid^="stChatMessageAvatar"]{width:44px!important;height:44px!important;border:3px solid var(--bd);border-radius:0!important;background:#fff8e6 url(@CAT@) center/75% no-repeat!important}
.stApp [data-testid="stChatMessage"]:has(.role-bot) [data-testid^="stChatMessageAvatar"]{background:#fff8e6 url(@CAT@) center/75% no-repeat!important}
.stApp [data-testid="stChatMessage"]:has(.role-user) [data-testid^="stChatMessageAvatar"]{background:#fff8e6 url(@USER@) center/75% no-repeat!important}
[data-testid^="stChatMessageAvatar"] *{display:none!important}
.stApp [data-testid="stChatInput"] :is(div,textarea){background:transparent;border-color:transparent}
.stApp :is(.src,.callout,.tbl,pre,.cite){border-radius:0!important}
.stApp :is(.src,pre){border:3px solid var(--bd)!important}
.stApp .tbl th{background:#f3dfae}
.typing i{display:inline-block;width:10px;height:10px;background:var(--bd);margin:4px;animation:hop .9s steps(2) infinite}
.typing i:nth-child(2){animation-delay:.15s}.typing i:nth-child(3){animation-delay:.3s}
.deco{position:fixed;pointer-events:none;z-index:2;font:700 .75rem/1.7 'Silkscreen',monospace;color:var(--bd)}
.walker{left:330px;bottom:8px;width:72px;height:78px;background:url(@CAT@) bottom/contain no-repeat;animation:hop 1.2s steps(2) infinite}
.hearts{right:24px;top:64px;text-shadow:1px 1px #fff8e6}
.hearts i{display:inline-block;width:36px;height:32px;margin-right:4px;background:url(@HEART@) center/contain no-repeat}
.signs{right:22px;top:46%}
.signs b{display:block;width:140px;margin-bottom:16px;padding:.5rem .8rem;background:#e2a455;box-shadow:var(--notch)}
@keyframes hop{50%{transform:translateY(-5px)}}
@media(max-width:1500px){.hearts,.signs,.walker{display:none}}
@media(prefers-reduced-motion:reduce){.walker,.typing i{animation:none}}
"""

TYPING = '<span class="typing" aria-label="Writing answer"><i></i><i></i><i></i></span>'


@st.cache_resource(show_spinner=False)
def _css():
    cat_pal = {"k": "#3b2312", "O": "#e89a4a", "W": "#fff3dc", "K": "#2a1a10", "n": "#f08a9a"}
    assets = {
        "SCENE": _scene(), "CAT": _sprite(CAT, cat_pal),
        "HEART": _sprite(HEART, {"k": "#5a1a1a", "R": "#e8433f", "W": "#ff9a94"}),
        "USER": _sprite(USER, {"k": "#3b2312", "S": "#f6c99a", "K": "#2a1a10", "B": "#3b78c4"}),
    }
    css = CSS
    for key, uri in assets.items():
        css = css.replace(f"@{key}@", uri)
    return css


def apply_pixel_skin():
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)
    st.markdown(
        '<div class="deco hearts"><i></i><i></i><i></i><br>Plan<br>Focus<br>Progress</div>'
        '<div class="deco signs"><b>Plan</b><b>Analyze</b><b>Retrieve</b><b>Answer</b></div>'
        '<div class="deco walker"></div>',
        unsafe_allow_html=True,
    )
