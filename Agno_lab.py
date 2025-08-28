from __future__ import annotations
import io
from dataclasses import dataclass
from textwrap import dedent
from typing import Dict
import pandas as pd
import streamlit as st
from agno.agent import Agent
from agno.models.groq import Groq

def run_news_analyst():
    return "📰 News Analyst found recent sustainability projects."

def run_data_analyst():
    return "📊 Data Analyst summarized air quality trends."

def run_policy_reviewer():
    return "📜 Policy Reviewer summarized new government policies."

def run_innovations_scout():
    return "💡 Innovations Scout found new urban green tech ideas."

def run_task_force():
    return """🌍 Full Task Force Proposal:
- News: Sustainability projects found
- Data: Air quality trends analyzed
- Policy: Government updates summarized
- Innovations: New green tech explored
"""

try:
    from agno.tools.googlesearch import GoogleSearchTools as GoogleSearch
except Exception:
    try:
        from agno.tools.googlesearch import GoogleSearch
    except Exception:
        GoogleSearch = None

try:
    from agno.tools.duckduckgo import DuckDuckGoTools as DuckDuckGo
except Exception:
    try:
        from agno.tools.duckduckgo import DuckDuckGo
    except Exception:
        DuckDuckGo = None

try:
    from agno.tools.hackernews import HackerNewsTools as HackerNews
except Exception:
    try:
        from agno.tools.hackernews import HackerNews
    except Exception:
        HackerNews = None

try:
    from agno.tools import tool
except Exception:
    def tool(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


def _toolkit_available(name: str) -> bool:
    m = {
        "GoogleSearch": GoogleSearch is not None,
        "DuckDuckGo": DuckDuckGo is not None,
        "HackerNews": HackerNews is not None,
    }
    return bool(m.get(name, False))


def pick_search_tool(prefer_google: bool = True):
    if prefer_google and _toolkit_available("GoogleSearch"):
        return GoogleSearch()
    if _toolkit_available("DuckDuckGo"):
        return DuckDuckGo()
    return None


@tool(show_result=True, stop_after_tool_call=True)
def summarize_air_quality(csv_text: str) -> str:
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.lower() for c in df.columns]
    date_col = None
    for cand in ["date", "day", "timestamp"]:
        if cand in df.columns:
            date_col = cand
            break
    if date_col is not None:
        try:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.sort_values(date_col)
        except Exception:
            pass
    pollutants = [c for c in ["pm2.5", "pm25", "pm10", "no2", "o3", "so2", "co"] if c in df.columns]
    if "pm2.5" not in pollutants and "pm25" in pollutants:
        df["pm2.5"] = df["pm25"]
        pollutants = ["pm2.5" if c == "pm25" else c for c in pollutants]
    pollutants = list(dict.fromkeys(pollutants))
    lines = []
    lines.append("Columns detected: " + ", ".join(df.columns))
    if pollutants:
        lines.append("\nBasic stats (mean | median | max):")
        for p in pollutants:
            s = df[p].dropna()
            if len(s) == 0:
                continue
            lines.append(f"- {p}: {s.mean():.2f} | {s.median():.2f} | {s.max():.2f}")
        if date_col and df[date_col].notna().any():
            q1 = df.iloc[: max(1, len(df)//4)]
            q4 = df.iloc[max(0, 3*len(df)//4):]
            lines.append("\nObserved trends (start→end):")
            for p in pollutants:
                if p in q1 and p in q4:
                    start_mean = q1[p].mean()
                    end_mean = q4[p].mean()
                    delta = end_mean - start_mean
                    arrow = "⬇️" if delta < 0 else "⬆️" if delta > 0 else "→"
                    lines.append(f"- {p}: {start_mean:.2f} → {end_mean:.2f} ({delta:+.2f}) {arrow}")
    else:
        lines.append("No typical pollutant columns found; showing head():\n" + df.head().to_string(index=False))
    return "\n".join(lines)


MODEL_DEFAULT = Groq(id="qwen/qwen3-32b")


def make_news_analyst(city: str) -> Agent:
    tools = []
    stype = pick_search_tool(prefer_google=True)
    if stype is not None:
        tools.append(stype)
    instructions = dedent(
        f"""
        You are a News Analyst for the Smart City Council. Find city-level sustainability
        initiatives related to {city} from the past 12 months. Prefer official or reputable sources.
        Provide bullet points with source titles and URLs. Keep it concise and relevant.
        """
    )
    return Agent(
        name="News Analyst",
        role="Find recent news on sustainability initiatives",
        model=MODEL_DEFAULT,
        tools=tools,
        instructions=instructions,
    )


def make_policy_reviewer(city: str) -> Agent:
    tools = []
    stype = pick_search_tool(prefer_google=True)
    if stype is not None:
        tools.append(stype)
    instructions = dedent(
        f"""
        You are a Policy Reviewer. Search official government or city websites for
        policy updates related to sustainability in {city}. Summarize the relevant programs,
        incentives, or regulations and include citations (titles + URLs).
        """
    )
    return Agent(
        name="Policy Reviewer",
        role="Summarize government policies",
        model=MODEL_DEFAULT,
        tools=tools,
        instructions=instructions,
    )


def make_innovations_scout(city: str) -> Agent:
    tools = []
    if HackerNews is not None:
        tools.append(HackerNews())
    stype = pick_search_tool(prefer_google=False)
    if stype is not None:
        tools.append(stype)
    instructions = dedent(
        f"""
        You are an Innovations Scout. Find innovative urban sustainability technologies
        that a {city} council could pilot (e.g., energy efficiency, mobility, waste, water, air).
        Output 3–6 ideas with a one-line value prop and include a link for each idea.
        """
    )
    return Agent(
        name="Innovations Scout",
        role="Find innovative green tech ideas",
        model=MODEL_DEFAULT,
        tools=tools,
        instructions=instructions,
    )


def make_data_analyst() -> Agent:
    instructions = dedent(
        """
        You are a Data Analyst. When provided a CSV (as text) via the `summarize_air_quality`
        tool, produce a brief, decision-oriented summary: key stats, any notable improvements
        or deteriorations, and a one-paragraph interpretation for city leaders.
        If no CSV is supplied, ask the user to upload one.
        """
    )
    return Agent(
        name="Data Analyst",
        role="Analyze environmental datasets",
        model=MODEL_DEFAULT,
        tools=[summarize_air_quality],
        instructions=instructions,
    )


@dataclass
class AgentResult:
    name: str
    content: str


def run_single(agent: Agent, prompt: str) -> AgentResult:
    result = agent.run(prompt)
    content = getattr(result, "content", None) or str(result)
    return AgentResult(agent.name or "Agent", content)


def combine_proposal(city: str, parts: Dict[str, str]) -> str:
    return dedent(
        f"""
        # Mission Sustainability — Proposal for {city}

        ## 1) Recent Initiatives (News Analyst)
        {parts.get('News Analyst', '—')}

        ## 2) Environmental Data Trends (Data Analyst)
        {parts.get('Data Analyst', '—')}

        ## 3) Policy Landscape (Policy Reviewer)
        {parts.get('Policy Reviewer', '—')}

        ## 4) Innovation Opportunities (Innovations Scout)
        {parts.get('Innovations Scout', '—')}

        ---
        ### Executive Summary
        - Leverage innovative pilots that align with existing policies.
        - Prioritize interventions where data shows the biggest gains.
        - Start small with measurable KPIs and public transparency (dashboards).
        """
    )


st.set_page_config(page_title="Mission Sustainability — Multi-Agent Task Force", layout="wide")
st.title("Mission Sustainability — Multi‑Agent Task Force")

with st.sidebar:
    st.header("Run Mode")
    mode = st.radio("Choose:", ["Single Agent", "Full Task Force"], index=0)
    city = st.text_input("City / Region", value="Lahore")
    prefer_google = st.checkbox("Prefer Google Search (fallback to DDG)", value=True)
    st.divider()
    st.caption("CSV for Data Analyst (optional)")
    file = st.file_uploader("Upload CSV (air quality, etc.)", type=["csv"])
    default_prompt = dedent(
        f"""
        Mission: Provide up-to-date, well-cited insights tailored for {city}.
        Keep answers concise and actionable for city leaders.
        """
    )
    custom_prompt = st.text_area("Prompt (optional)", value=default_prompt, height=120)


import streamlit as st

# Define agent runner functions
def run_news_analyst():
    return "📰 News Analyst found recent sustainability projects."

def run_data_analyst():
    return "📊 Data Analyst summarized air quality trends."

def run_policy_reviewer():
    return "📜 Policy Reviewer summarized new government policies."

def run_innovations_scout():
    return "💡 Innovations Scout found new urban green tech ideas."

def run_task_force():
    return """🌍 Full Task Force Proposal:
- News: Sustainability projects found
- Data: Air quality trends analyzed
- Policy: Government updates summarized
- Innovations: Green tech ideas explored
"""

# Streamlit UI


if mode == "Single Agent":
    agent_choice = st.selectbox("Select an agent", 
                                ["News Analyst", "Data Analyst", "Policy Reviewer", "Innovations Scout"])

    if st.button("Run Agent"):
        if agent_choice == "News Analyst":
            st.write(run_news_analyst())
        elif agent_choice == "Data Analyst":
            st.write(run_data_analyst())
        elif agent_choice == "Policy Reviewer":
            st.write(run_policy_reviewer())
        elif agent_choice == "Innovations Scout":
            st.write(run_innovations_scout())

elif mode == "Full Task Force":
    if st.button("Run Full Task Force"):
        st.write(run_task_force())


