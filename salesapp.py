# salesapp.py — optional probe, memory policy, compare/add with flexible language, natural numeric picks, free-form fallback

import os, re, json
from typing import List, Literal, Optional, Tuple
import streamlit as st
from langchain.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
import salesagent

FAVICON = os.path.join("assets","favicon.png")
st.set_page_config(
    page_title="Sales Agent",
    page_icon=(FAVICON if os.path.exists(FAVICON) else "🛒"),
    layout="wide"
)

# ---------- helpers ----------
def _is_human(m): return isinstance(m, HumanMessage)
def _is_ai(m):    return isinstance(m, AIMessage)
def _is_sys(m):   return isinstance(m, SystemMessage)
def _is_tool(m):  return isinstance(m, ToolMessage)

OS_OPTIONS = ["Android","iOS","Windows","MacOS","iPadOS"]

def _apply_memory_policy(messages: List, policy: Literal["Full history","Last N turns","Stateless"], n:int):
    if policy=="Full history": return messages
    sys=[m for m in messages if _is_sys(m)]
    rest=[m for m in messages if not _is_sys(m) and not _is_tool(m)]
    if policy=="Last N turns": return [*sys, *rest[-max(2,int(n)):]]
    if policy=="Stateless":
        last_user=next((m for m in reversed(rest) if _is_human(m)), None)
        return [*sys, last_user] if last_user else sys
    return messages

def _render_history(msgs: List):
    for m in msgs:
        if _is_tool(m): continue
        role="assistant" if _is_ai(m) else ("user" if _is_human(m) else "system")
        with st.chat_message(role): st.markdown(m.content)

def _invoke_agent_and_render():
    """Invoke the LangGraph agent and render the last AI message.
       Also caches the last recommendation list for index-based actions."""
    sys = SystemMessage(content=(
        f"Confirmed preferences → Type: {st.session_state.slot_type or 'phone'}; "
        f"OS: {st.session_state.slot_os or 'any'}; "
        f"Budget: {st.session_state.slot_pmin or 'NA'}–{st.session_state.slot_pmax or 'NA'}; "
        f"Min rating: {st.session_state.slot_rating if st.session_state.slot_rating is not None else 'none'}."
    ))
    msgs = _apply_memory_policy([sys]+st.session_state.messages, st.session_state.memory_policy, st.session_state.memory_last_n)

    with st.chat_message("assistant"):
        with st.spinner("Working..."):
            try:
                result = st.session_state.agent.invoke({"messages": msgs, "llm_calls": 0})

                # capture tool results (filter_recommendations) for compare/add by index
                last_products = None
                if isinstance(result, dict) and isinstance(result.get("messages"), list):
                    for m in result["messages"]:
                        if _is_tool(m):
                            try:
                                payload = json.loads(m.content)
                                if isinstance(payload, dict) and "products" in payload:
                                    last_products = payload["products"]
                            except Exception:
                                pass
                if last_products is not None:
                    st.session_state.last_results = last_products

                # print last AI text
                last_ai=None
                if isinstance(result,dict) and isinstance(result.get("messages"),list):
                    for m in reversed(result["messages"]):
                        if _is_ai(m): last_ai=m; break
                if last_ai is None: last_ai = AIMessage(content="[No response]")
                st.session_state.messages.append(last_ai)
                st.markdown(last_ai.content)

                # quick reference (no buttons)
                if st.session_state.last_results:
                    st.markdown("**Latest options (for quick reference):**")
                    for idx, p in enumerate(st.session_state.last_results, start=1):
                        st.markdown(
                            f"{idx}. `{p['product_id']}` • **{p['name']}** — ${p['price']:.0f} • {p['rating']:.1f}★ • {p.get('operating_system','')}"
                        )
                    st.caption("Reply freely. Shortcuts: `1` (or `option 1`), `compare 2 and 3`, `add 2nd`, `add <product_id>`, `checkout`.")
            except Exception as e:
                st.error(f"Agent error: {e}")

def _confirm_line():
    parts=[]
    if st.session_state.slot_type: parts.append(st.session_state.slot_type.title())
    if st.session_state.slot_os:   parts.append(st.session_state.slot_os)
    if st.session_state.slot_pmin or st.session_state.slot_pmax:
        if st.session_state.slot_pmin and st.session_state.slot_pmax:
            parts.append(f"${int(st.session_state.slot_pmin)}–{int(st.session_state.slot_pmax)}")
        elif st.session_state.slot_pmax:
            parts.append(f"under ${int(st.session_state.slot_pmax)}")
        elif st.session_state.slot_pmin:
            parts.append(f"from ${int(st.session_state.slot_pmin)}")
    if st.session_state.slot_rating is not None:
        parts.append(f"{float(st.session_state.slot_rating):.1f}★+")
    return " • ".join(parts) or "any"

def _open_probe(): st.session_state.probe_open=True
def _close_probe():
    st.session_state.probe_open=False
    st.session_state.await_confirm=False

# ------- flexible command parsers -------

_ORDINALS = {
    "first":1, "second":2, "third":3, "fourth":4, "fifth":5,
    "sixth":6, "seventh":7, "eighth":8, "ninth":9, "tenth":10
}

def _parse_ordinal(s: str) -> Optional[int]:
    s = s.strip().lower()
    if s in _ORDINALS: return _ORDINALS[s]
    m = re.search(r"\b(\d+)(?:st|nd|rd|th)?\b", s)
    if m: 
        try: return int(m.group(1))
        except: return None
    return None

def _have_results() -> bool:
    return bool(st.session_state.last_results) and isinstance(st.session_state.last_results, list)

def _as_index(i: int) -> Optional[int]:
    if not _have_results(): return None
    idx = i - 1
    if 0 <= idx < len(st.session_state.last_results): return idx
    return None

def _parse_compare(text: str) -> Optional[Tuple[int,int]]:
    """
    Accepts:
      - compare 2 and 3
      - comparison between 2 & 3
      - compare option 2 vs 3
      - detailed comparison 2,3  etc.
    """
    if not _have_results(): return None
    t = text.lower()
    if not any(k in t for k in ["compare","comparison","vs","between"]):
        return None
    # extract two indices (ordinals or numbers) in order
    tokens = re.findall(r"(?:\d+(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)", t)
    nums=[]
    for tok in tokens:
        v=_parse_ordinal(tok)
        if v: nums.append(v)
        if len(nums)==2: break
    if len(nums)<2: 
        # try pattern '(\d+)\D+(\d+)'
        m = re.search(r"(\d+)\D+(\d+)", t)
        if m: nums=[int(m.group(1)), int(m.group(2))]
    if len(nums)<2: return None
    i1=_as_index(nums[0]); i2=_as_index(nums[1])
    if i1 is None or i2 is None: return None
    return (i1,i2)

def _add_by_any(text: str) -> Optional[str]:
    """
    Accepts:
      - add 2 / add option 2 / add #2
      - add 2nd one / add second
      - add <product_id>
    """
    t = text.strip().lower()

    # explicit product_id
    m = re.search(r"\badd\s+([A-Za-z0-9_-]{3,})\b", t)
    if m and (not m.group(1).isdigit()):
        return m.group(1)

    # add <ordinal/number>
    m = re.search(r"\badd(?:\s+(?:option|#)?)?\s+(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th)?|\d+)(?:\b|[^a-z0-9])", t)
    if m and _have_results():
        val = _parse_ordinal(m.group(1))
        if val:
            idx=_as_index(val)
            if idx is not None:
                return st.session_state.last_results[idx]["product_id"]
    return None

def _pick_index(text: str) -> Optional[int]:
    """Interpret a bare numeric choice (e.g., '1') or 'option 1', 'pick 3', etc., as select/add that option."""
    if not _have_results(): return None
    t = text.strip().lower()
    m = re.fullmatch(r'(?:option|pick|choose|select|i like|i want|#)?\s*(\d+)(?:st|nd|rd|th)?', t)
    if not m: return None
    try:
        i=int(m.group(1))
    except:
        return None
    return _as_index(i)

def _compare_and_show(i1:int, i2:int):
    a = st.session_state.last_results[i1]
    b = st.session_state.last_results[i2]
    adv=[]
    if a["rating"] > b["rating"]: adv.append(f"**{a['name']}** has higher rating ({a['rating']:.1f}★ vs {b['rating']:.1f}★).")
    elif b["rating"] > a["rating"]: adv.append(f"**{b['name']}** has higher rating ({b['rating']:.1f}★ vs {a['rating']:.1f}★).")
    if a["price"] < b["price"]: adv.append(f"**{a['name']}** is cheaper (${a['price']:.0f} vs ${b['price']:.0f}).")
    elif b["price"] < a["price"]: adv.append(f"**{b['name']}** is cheaper (${b['price']:.0f} vs ${a['price']:.0f}).")

    with st.chat_message("assistant"):
        st.markdown("**Detailed comparison**")
        st.markdown(f"- **A ({i1+1})**: `{a['product_id']}` • **{a['name']}** — ${a['price']:.0f} • {a['rating']:.1f}★ • {a.get('operating_system','')}")
        st.markdown(f"- **B ({i2+1})**: `{b['product_id']}` • **{b['name']}** — ${b['price']:.0f} • {b['rating']:.1f}★ • {b.get('operating_system','')}")
        if adv:
            st.markdown("**Highlights:**\n" + "\n".join([f"- {x}" for x in adv]))
        st.caption("Reply with a number to add that option, `add <product_id>`, or `checkout`.")

# ---------- state ----------
if "messages" not in st.session_state: st.session_state.messages=[]
st.session_state.setdefault("memory_policy","Full history")
st.session_state.setdefault("memory_last_n",24)

# authoritative slots (OPTIONAL)
st.session_state.setdefault("slot_type","phone")
st.session_state.setdefault("slot_os",None)
st.session_state.setdefault("slot_pmin",None)
st.session_state.setdefault("slot_pmax",None)
st.session_state.setdefault("slot_rating",None)

# interactive probe state
st.session_state.setdefault("form_os","(choose)")
st.session_state.setdefault("form_pmin",0)
st.session_state.setdefault("form_pmax",0)
st.session_state.setdefault("form_rating",4.0)
st.session_state.setdefault("probe_open",False)
st.session_state.setdefault("await_confirm",False)
st.session_state.setdefault("quick_submit", False)

# last recommendations cache
st.session_state.setdefault("last_results", None)

if "agent" not in st.session_state: st.session_state.agent = salesagent.agent

# ---------- header / sidebar ----------
cols = st.columns([0.1,0.9])
with cols[0]:
    if os.path.exists(FAVICON): st.image(FAVICON, width=46)
with cols[1]:
    st.title("🛒 Sales Agent (Guarded, Tool-Using)")
st.caption("Groq Llama-3.3-70B · LangGraph Agent · CSV catalog")

with st.sidebar:
    st.header("🧠 Chat Memory")
    st.radio("Context window", ["Full history","Last N turns","Stateless"], key="memory_policy")
    if st.session_state.memory_policy=="Last N turns":
        st.slider("N (messages)", 2, 200, key="memory_last_n", step=2)
    if st.button("🧹 Clear chat"): st.session_state.update(messages=[], last_results=None)
    st.divider()
    st.header("🛍️ Cart")
    try:
        count=len(salesagent._cart_load())
        st.write(f"Items: **{count}**")
        if count>0 and st.button("Checkout now"):
            r=json.loads(salesagent.checkout.invoke(""))
            st.success(f"Checked out {len(r['items'])} item(s) • Total ${r['total']:.2f}")
            st.json(r)
    except Exception as e:
        st.error(f"Cart error: {e}")

# ---------- catalog preview ----------
with st.expander("📦 Preview Product Catalog", expanded=False):
    try:
        df=salesagent._load_catalog()
        st.dataframe(
            df[["product_id","name","type","operating_system","model_year","price","rating","inventory","features","description"]],
            use_container_width=True, height=280
        )
    except Exception as e:
        st.error(f"Catalog load failed: {e}")

# ---------- render history ----------
_render_history(st.session_state.messages)

# ---------- probe UI ----------
if st.session_state.probe_open:
    with st.chat_message("assistant"):
        st.markdown("To get precise picks, fill these quick preferences (**all optional**):")
        with st.form("probe_form"):
            c1,c2,c3 = st.columns([1,1,1])
            with c1:
                st.selectbox("OS (optional)", ["(choose)"]+OS_OPTIONS, key="form_os")
            with c2:
                c21,c22 = st.columns(2)
                with c21: st.number_input("Budget min ($, optional)", 0, 10000, key="form_pmin", step=50)
                with c22: st.number_input("Budget max ($, optional)", 0, 10000, key="form_pmax", step=50)
            with c3:
                st.slider("Min rating ★ (optional)", 0.0, 5.0, key="form_rating", step=0.1)
            submitted = st.form_submit_button("Use these")

        # quick presets (fire-and-use)
        ch1,ch2,ch3,ch4,ch5 = st.columns(5)
        if ch1.button("Android"): st.session_state.form_os="Android"; st.session_state.quick_submit=True; st.rerun()
        if ch2.button("iOS"):     st.session_state.form_os="iOS";     st.session_state.quick_submit=True; st.rerun()
        if ch3.button("$200–400"): st.session_state.form_pmin, st.session_state.form_pmax = 200, 400; st.session_state.quick_submit=True; st.rerun()
        if ch4.button("$400–700"): st.session_state.form_pmin, st.session_state.form_pmax = 400, 700; st.session_state.quick_submit=True; st.rerun()
        if ch5.button("4.3★+"):   st.session_state.form_rating = 4.3; st.session_state.quick_submit=True; st.rerun()

    if st.session_state.quick_submit:
        submitted = True
        st.session_state.quick_submit = False

    if submitted:
        # copy form -> slots (OPTIONAL)
        st.session_state.slot_os = (st.session_state.form_os if st.session_state.form_os != "(choose)" else None)
        st.session_state.slot_pmin = (st.session_state.form_pmin if st.session_state.form_pmin > 0 else None)
        st.session_state.slot_pmax = (st.session_state.form_pmax if st.session_state.form_pmax > 0 else None)
        st.session_state.slot_rating = (float(st.session_state.form_rating) if st.session_state.form_rating is not None else None)

        # concise human summary (helps transcript clarity)
        summary = _confirm_line()
        st.session_state.messages.append(HumanMessage(content=f"{summary}"))
        with st.chat_message("user"): st.markdown(summary)

        _close_probe()
        _invoke_agent_and_render()
        st.rerun()  # ensure input is available immediately

# ---------- chat input ----------
user = st.chat_input(
    "Reply anything (e.g., refine requirements) • Shortcuts: number (e.g., 1), 'compare 2 and 3', 'add 2nd', 'add <product_id>', 'checkout'…",
    key="main_chat_input"
)
if user:
    st.session_state.messages.append(HumanMessage(content=user))
    with st.chat_message("user"): st.markdown(user)

    t = user.strip()

    # A) Compare — flexible
    cmp_pair = _parse_compare(t)
    if cmp_pair:
        _compare_and_show(*cmp_pair)
        st.rerun()

    # B) Add by flexible phrase or product_id
    pid = _add_by_any(t)
    if pid:
        res = json.loads(salesagent.add_to_cart.invoke({"product_id": pid}))
        with st.chat_message("assistant"):
            if res.get("added"):
                st.success(f"Added `{pid}` to cart. Reply `checkout` or keep shopping.")
            else:
                st.error(f"Could not add `{pid}`: {res.get('reason','unknown')}.")
        st.rerun()

    # C) Bare numeric choice → add that option
    chosen_idx = _pick_index(t)
    if isinstance(chosen_idx, int):
        pid2 = st.session_state.last_results[chosen_idx]["product_id"]
        res2 = json.loads(salesagent.add_to_cart.invoke({"product_id": pid2}))
        with st.chat_message("assistant"):
            if res2.get("added"):
                st.success(f"Added option {chosen_idx+1} (`{pid2}`) to cart. Reply `checkout` or keep shopping.")
            else:
                st.error(f"Could not add option {chosen_idx+1}: {res2.get('reason','unknown')}.")
        st.rerun()

    # D) Checkout
    tlow = t.lower().strip()
    if tlow in {"checkout","proceed to payment","pay","payment"}:
        r = json.loads(salesagent.checkout.invoke(""))
        with st.chat_message("assistant"):
            st.success(f"Checked out {len(r['items'])} item(s) • Total ${r['total']:.2f}")
            st.json(r)
        st.rerun()

    # E) Open probe if shopping/refine intent
    if any(k in tlow for k in ["buy","phone","laptop","tablet","headphone","recommend","suggest","android","ios","windows","macos","ipad","options","refine","change"]):
        _open_probe()
        st.rerun()

    # F) Free-form fallback → agent
    _invoke_agent_and_render()
    st.rerun()
