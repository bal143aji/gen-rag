"""Chat input bar with a (+) attachment menu."""
import streamlit as st

CSS = """<style>
.st-key-bar{position:relative}
.st-key-bar [data-testid="stChatInput"]{padding-left:48px}
.st-key-bar>*:has([data-testid="stPopover"]){position:absolute!important;left:10px;top:calc(50% - 18px);width:36px!important;height:36px;margin:0;z-index:5}
.stApp .st-key-bar [data-testid="stPopover"] button{width:36px;height:36px;min-height:36px;padding:0;border-radius:50%!important;border:3px solid var(--bd,var(--rule))!important;background:var(--surface2)!important;color:var(--ink)!important;box-shadow:none;justify-content:center}
.stApp .st-key-bar [data-testid="stPopover"] button>div{margin:0}
.stApp .st-key-bar [data-testid="stPopover"] button :is(svg,[data-testid="stIconMaterial"]){display:none!important}
.stApp .st-key-bar [data-testid="stPopover"] button p{font-size:1.5rem;line-height:1}
body div[data-testid="stPopoverBody"]:has(.st-key-attach_menu){background:#2f2f2f!important;border:1px solid #454545!important;border-radius:18px!important;padding:8px;min-width:240px;width:260px;max-width:calc(100vw - 24px);animation:menu-in .16s ease-out}
body div[data-testid="stPopoverBody"] .st-key-attach_menu{gap:2px}
body div[data-testid="stPopoverBody"] .st-key-attach_menu [data-testid="stFileUploaderDropzone"]{background:transparent!important;border:0!important;padding:0;min-height:0}
body div[data-testid="stPopoverBody"] .st-key-attach_menu :is([data-testid="stFileUploaderDropzoneInstructions"],[data-testid="stWidgetLabel"]){display:none}
body div[data-testid="stPopoverBody"] .st-key-attach_menu [data-testid="stFileUploaderDropzone"]>span{width:100%;margin:0}
body div[data-testid="stPopoverBody"] .st-key-attach_menu button{width:100%;height:42px;display:flex;justify-content:flex-start;gap:10px;padding:0 12px;border:0!important;border-radius:10px!important;background:transparent!important;color:#ececec!important;box-shadow:none;font:400 15px/1 system-ui,sans-serif;transition:background .15s}
body div[data-testid="stPopoverBody"] .st-key-attach_menu button p{font:400 15px/1 system-ui,sans-serif;color:#ececec}
body div[data-testid="stPopoverBody"] .st-key-attach_menu button:hover{background:#424242!important}
body div[data-testid="stPopoverBody"] .st-key-attach_menu [data-testid="stFileUploaderDropzone"] button{font-size:0}
body div[data-testid="stPopoverBody"] .st-key-attach_menu [data-testid="stFileUploaderDropzone"] button>*{display:none}
body div[data-testid="stPopoverBody"] .st-key-attach_menu [data-testid="stFileUploaderDropzone"] button::before{content:"attach_file";font:20px "Material Symbols Rounded"}
body div[data-testid="stPopoverBody"] .st-key-attach_menu [data-testid="stFileUploaderDropzone"] button::after{content:"Add files";font:400 15px system-ui,sans-serif}
.st-key-chips{flex-direction:row!important;flex-wrap:wrap;gap:8px}
.st-key-chips>div{width:auto!important}
@keyframes menu-in{from{opacity:0;transform:translateY(8px) scale(.97)}}
@media(prefers-reduced-motion:reduce){div[data-testid="stPopoverBody"]{animation:none!important}}
</style>"""


def _store() -> dict:
    return st.session_state.setdefault("attachments", {})


def _add(key: str) -> None:
    for f in st.session_state.get(key) or []:
        _store()[f.name] = f.getvalue()
    st.session_state.upload_round = st.session_state.get("upload_round", 0) + 1


def _remove(name: str) -> None:
    _store().pop(name, None)


def _open_library() -> None:
    st.session_state.view = "Library"


def with_attachments(files: tuple) -> tuple:
    """Sidebar files plus (+) menu files, without exact duplicates."""
    return files + tuple(item for item in _store().items() if item not in files)


def chat_bar(placeholder: str, ready: bool, types: list[str]):
    st.markdown(CSS, unsafe_allow_html=True)
    with st._bottom:
        if _store():
            with st.container(key="chips"):
                for name in list(_store()):
                    st.button(f"{name}  ✕", key=f"chip_{name}", on_click=_remove, args=(name,), help="Remove file")
        with st.container(key="bar"):
            with st.popover("＋", help="Add files"):
                with st.container(key="attach_menu"):
                    key = f"attach_{st.session_state.get('upload_round', 0)}"
                    st.file_uploader("Add files", type=types, accept_multiple_files=True,
                                     key=key, on_change=_add, args=(key,), label_visibility="collapsed")
                    st.button("Add from Library", icon=":material/folder_open:", on_click=_open_library)
            return st.chat_input(placeholder, disabled=not ready)


def library_upload(types: list[str]) -> None:
    """Uploader for the empty Library view; shares the (+) menu's file store."""
    key = f"library_{st.session_state.get('upload_round', 0)}"
    st.file_uploader("Add documents", type=types, accept_multiple_files=True,
                     key=key, on_change=_add, args=(key,))
