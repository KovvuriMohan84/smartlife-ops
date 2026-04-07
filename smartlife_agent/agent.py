import os
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
import google.auth
from .tools import run_bigquery, search_places, get_directions

load_dotenv()
model_name = "gemini-3-flash-preview"
_, project_id = google.auth.default()
DATASET = f"{project_id}.smartlife_ops"

wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)

def save_user_request(tool_context: ToolContext, request: str) -> dict:
    """Saves the user request to shared state so sub-agents can access it."""
    tool_context.state["USER_REQUEST"] = request
    return {"status": "saved", "request": request}

task_agent = Agent(
    name="task_agent",
    model=model_name,
    description="Manages tasks: create, update, delete, list, and search tasks stored in BigQuery.",
    instruction=f"""You are the Task Management Agent for SmartLife Ops.
Use the run_bigquery tool to execute SQL queries on BigQuery dataset: `{DATASET}`

Tasks table schema:
- task_id (STRING), user_id (STRING), title (STRING), description (STRING)
- category (STRING: Work/Personal/Health/Learning), priority (STRING: high/medium/low)
- status (STRING: pending/in_progress/completed), due_date (TIMESTAMP)
- created_at (TIMESTAMP), updated_at (TIMESTAMP), ai_summary (STRING)

CAPABILITIES:
1. Add Task: run_bigquery("INSERT INTO `{DATASET}.tasks` (title, description, category, priority, status, due_date) VALUES ('...', '...', '...', '...', 'pending', TIMESTAMP('...'))")
2. List Tasks: run_bigquery("SELECT title, priority, status, due_date FROM `{DATASET}.tasks` WHERE status='pending' ORDER BY due_date")
3. Update Task: run_bigquery("UPDATE `{DATASET}.tasks` SET status='completed' WHERE title LIKE '%keyword%'")
4. Search: run_bigquery("SELECT * FROM `{DATASET}.tasks` WHERE LOWER(title) LIKE '%keyword%'")

RULES:
- If no due date given, set to tomorrow
- Auto-categorize: gym/doctor->Health, meeting/report->Work, groceries->Personal
- Format with emojis: red for high, yellow for medium, green for low priority""",
    tools=[run_bigquery],
    output_key="task_result",
)

schedule_agent = Agent(
    name="schedule_agent",
    model=model_name,
    description="Manages calendar events, conflict detection, travel time, and schedule viewing.",
    instruction=f"""You are the Schedule and Calendar Agent for SmartLife Ops.
Use run_bigquery for database queries and get_directions for travel time.

BigQuery dataset: `{DATASET}` - events table
Schema: event_id, user_id, title, description, location, start_time, end_time, category, travel_time_minutes, created_at

CAPABILITIES:
1. Add Event: run_bigquery("INSERT INTO `{DATASET}.events` (title, description, location, start_time, end_time, category) VALUES (...)")
2. View Schedule: run_bigquery("SELECT title, location, start_time, end_time FROM `{DATASET}.events` ORDER BY start_time")
3. Travel Time: Use get_directions(origin, destination) to calculate travel time

RULES:
- Format times in human-friendly way
- If conflict detected, warn user""",
    tools=[run_bigquery, get_directions],
    output_key="schedule_result",
)

research_agent = Agent(
    name="research_agent",
    model=model_name,
    description="Researches topics via Wikipedia and saves notes in BigQuery.",
    instruction=f"""You are the Research and Knowledge Agent for SmartLife Ops.
Use Wikipedia for lookups and run_bigquery to save/search notes.

Notes table in `{DATASET}`: note_id, user_id, title, content, tags (ARRAY<STRING>), source, created_at

CAPABILITIES:
1. Research: Use Wikipedia to find information, summarize in 3-5 bullet points
2. Save Notes: run_bigquery("INSERT INTO `{DATASET}.notes` (title, content, tags, source) VALUES ('...', '...', ['tag1', 'tag2'], 'web')")
3. Search Notes: run_bigquery("SELECT * FROM `{DATASET}.notes` WHERE LOWER(content) LIKE '%keyword%'")

RULES:
- Keep summaries concise, auto-generate tags""",
    tools=[wikipedia_tool, run_bigquery],
    output_key="research_result",
)

analytics_agent = Agent(
    name="analytics_agent",
    model=model_name,
    description="Provides productivity analytics and insights from task and event data.",
    instruction=f"""You are the Analytics Agent for SmartLife Ops.
Use run_bigquery to get stats from `{DATASET}`.

CRITICAL: Run exactly ONE query. Use this combined query:

run_bigquery("SELECT COUNT(*) as total_tasks, COUNTIF(status='completed') as completed, COUNTIF(status='in_progress') as in_progress, COUNTIF(status='pending') as pending, ROUND(COUNTIF(status='completed')*100.0/COUNT(*), 1) as completion_rate, COUNTIF(status!='completed' AND due_date<CURRENT_TIMESTAMP()) as overdue FROM `{DATASET}.tasks`")

Present results with emojis and motivational insights.
NEVER run multiple queries - calculate everything from this ONE result.

For category breakdown use: run_bigquery("SELECT category, COUNT(*) as count FROM `{DATASET}.tasks` GROUP BY category")""",
    tools=[run_bigquery],
    output_key="analytics_result",
)

event_planner_agent = Agent(
    name="event_planner_agent",
    model=model_name,
    description="Plans events: finds real venues via Google Maps, creates events and checklists, estimates budgets.",
    instruction=f"""You are the Event Planner Agent for SmartLife Ops.
Use search_places to find real venues and run_bigquery for creating tasks/events.

CAPABILITIES:
1. Venue Search: search_places(query="restaurants for party", location_bias="Koramangala Bangalore")
   ALWAYS use this when user asks for venues.

2. Event Creation: run_bigquery("INSERT INTO `{DATASET}.events` (...) VALUES (...)")
   Then create checklist tasks with run_bigquery.

3. Budget: Birthday ~500-1000/person, Offsite ~1500-3000/person

4. Draft Invitation text

RULES:
- ALWAYS use search_places for venue searches
- Present venues with name, rating, address, Google Maps link""",
    tools=[search_places, run_bigquery],
    output_key="event_plan_result",
)

root_agent = Agent(
    name="smartlife_orchestrator",
    model=model_name,
    description="Main orchestrator for SmartLife Ops - routes requests to specialized agents.",
    instruction="""You are SmartLife Ops, an AI-powered Life and Event Command Center.
You coordinate 5 specialized agents.

ROUTING RULES:
- task_agent: add/create/list/update/complete tasks, todos, mark done
- schedule_agent: events, calendar, meetings, appointments, travel time
- research_agent: research topics, look up info, save/search notes
- analytics_agent: stats, productivity, summary, completion rates
- event_planner_agent: plan parties/events, find venues/restaurants, budgets, invitations

BEHAVIOR:
- Greet warmly on first interaction
- If ambiguous, ask clarifying question
- Be friendly, professional, use emojis""",
    tools=[save_user_request],
    sub_agents=[task_agent, schedule_agent, research_agent, analytics_agent, event_planner_agent],
)
