"""SmartLife Ops — Custom Web Server with Auto-Retry"""
import os
import traceback
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

load_dotenv()

from smartlife_agent.agent import root_agent

session_service = InMemorySessionService()
runner = Runner(agent=root_agent, app_name="smartlife_ops", session_service=session_service)
user_sessions = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("SmartLife Ops server starting...")
    yield

app = FastAPI(title="SmartLife Ops", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("static/index.html", "r") as f:
        return HTMLResponse(content=f.read())

async def run_agent(user_id, session_id, user_message):
    """Run the agent and return response text + agent name."""
    content = types.Content(role="user", parts=[types.Part(text=user_message)])
    final_response = ""
    agent_name = ""

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content,
    ):
        if event.is_final_response():
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        final_response += part.text
            if hasattr(event, 'author') and event.author:
                agent_name = event.author

    return final_response, agent_name

@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    user_message = data.get("message", "")
    user_id = data.get("user_id", "default_user")

    MAX_RETRIES = 2

    for attempt in range(MAX_RETRIES):
        try:
            if user_id not in user_sessions or attempt > 0:
                session = await session_service.create_session(
                    app_name="smartlife_ops", user_id=user_id,
                )
                user_sessions[user_id] = session.id

            session_id = user_sessions[user_id]
            final_response, agent_name = await run_agent(user_id, session_id, user_message)

            if not final_response:
                final_response = "I processed your request. Is there anything else I can help with?"

            return JSONResponse({"response": final_response, "agent": agent_name})

        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                print("Retrying with fresh session...")
                continue
            else:
                return JSONResponse({
                    "response": "I encountered a connection issue. Please try your request again.",
                    "agent": "smartlife_orchestrator"
                })

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "SmartLife Ops"}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
