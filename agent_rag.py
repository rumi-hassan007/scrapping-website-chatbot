from collections.abc import AsyncGenerator
import hashlib
import json
import os
import asyncio
import asyncpg
from fastapi.responses import StreamingResponse
import httpx
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from pydantic import BaseModel, EmailStr, Field, field_validator

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

import jwt
from datetime import datetime, timezone, timedelta

def make_n8n_jwt() -> str:
    secret = os.getenv("N8N_WEBHOOK_SECRET") 
    payload = {
        "iss": "canduit-backend",   
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=60),
    }
    print("encode,",jwt.encode(payload, secret, algorithm="HS256"))
    return jwt.encode(payload, secret, algorithm="HS256")

class CustomerSchema(BaseModel):
    name: str = Field(description="Customer full name")
    email: EmailStr = Field(description="Customer email address")
    phone: str | None = Field(default=None, description="Phone number")

    @field_validator("phone", mode="before")
    @classmethod
    def empty_string_to_none(cls, v):
        if isinstance(v, str) and v.strip() == "":
            return None
        return v


class ChatRequest(BaseModel):
    message: str
    session_token: str | None = None
    customer_token: str | None = None  


_pool: asyncpg.Pool | None = None
_retriever = None


async def get_db_pool() -> asyncpg.Pool:
    return await asyncpg.create_pool(dsn=os.getenv("DATABASE_URL"))


async def save_message(pool, session_id, role, content):
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO message (session_id, role, content) VALUES ($1, $2, $3)",
            session_id, role, content
        )
        update_query = """
            UPDATE session
            SET last_active = NOW()
        """
        if role == "user":
            update_query = """
                UPDATE session
                SET last_active = NOW(),
                    metadata = COALESCE(metadata, '{}'::jsonb)
                            || jsonb_build_object('intention_processed', false)
            """
        await conn.execute(update_query + " WHERE id = $1", session_id)


async def load_history(session_id: int) -> list:
    async with _pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT role, content FROM message WHERE session_id = $1 ORDER BY created_at ASC",
            session_id
        )
    messages = []
    for row in rows:
        if row["role"] == "user":
            messages.append(HumanMessage(content=row["content"]))
        else:
            messages.append(AIMessage(content=row["content"]))
    return messages


# customer token helpers

def make_customer_token(customer_id: int) -> str:
    secret = os.getenv("CUSTOMER_TOKEN_SECRET", "default")
    return hashlib.sha256(f"customer:{secret}:{customer_id}".encode()).hexdigest()


async def resolve_customer_token(customer_token: str) -> dict | None:
   
    async with _pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id, name, email, phone FROM customer WHERE token = $1",
            customer_token,
        )
    if row:
        return dict(row)
    return None



async def n8n_create_lead(
    session_id: int,
    name: str,
    email: str,
    phone: str | None = None,
) -> str | None:
    webhook_url = os.getenv("N8N_WEBHOOK_URL")
    if not webhook_url:
        print("N8N_WEBHOOK_URL not set — skipping lead push")
        return None

    payload = {
        "event": "lead.created",
        "session_id": session_id,
        "name": name,
        "email": email,
        "phone": phone,
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(webhook_url, json=payload,headers={"Authorization": f"Bearer {make_n8n_jwt()}"})
            resp.raise_for_status()
            data = resp.json()
            lead_id = data.get("lead_id")
            print(f"n8n lead created: {lead_id}")
            return lead_id
    except Exception as e:
        print(f"n8n lead push failed: {e}")
        return None


async def n8n_update_intention(
    session_id: int,
    lead_id: str,
    intentions: list[str],          
) -> None:
    webhook_url = os.getenv("N8N_WEBHOOK_URL")
    if not webhook_url:
        return

    # Build one CRM Note entry per intention so Frappe appends each as a row
    # notes = [{"doctype": "CRM Note", "note": i} for i in intentions]


    payload = {
        "event": "lead.intention",
        "session_id": session_id,
        "lead_id": lead_id,
        "intentions": intentions   
        # "notes": notes,                
    }

    print(f"intentions: {intentions}")

    print(f"Sending to n8n: {json.dumps(payload, indent=2)}")


    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(webhook_url, json=payload,headers={"Authorization": f"Bearer {make_n8n_jwt()}"})
            resp.raise_for_status()
            print(f"n8n intention updated for lead {lead_id}: {intentions}")
    except Exception as e:
        print(f"n8n intention push failed: {e}")



async def detect_intention(conversation: list) -> str:
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
    )

    transcript_lines = []
    for msg in conversation:
        if isinstance(msg, HumanMessage):
            transcript_lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            transcript_lines.append(f"Assistant: {msg.content}")
    transcript = "\n".join(transcript_lines)

    prompt = (
    "Read the conversation below carefully.\n\n"
    "Write 2-3 sentences that describe:\n"
    "1. What the user is trying to achieve or find out\n"
    "2. Any specific details they mentioned (product names, services, prices, locations, etc.)\n"
    "3. How far along they got — did they get a clear answer, or are they still looking?\n\n"
    "Be specific and concrete. Do NOT use vague labels like 'seeking information' or 'asking about services'.\n"
    "Reply with only those 2-3 sentences, nothing else.\n\n"
    f"Conversation:\n{transcript}"
)

    response = await llm.ainvoke([HumanMessage(content=prompt)])
    return response.content.strip().lower()


async def save_intention_to_session(session_id: int, intention: str) -> None:
    async with _pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE session
            SET metadata = COALESCE(metadata, '{}'::jsonb)
                        || jsonb_build_object('intention', $2::text)
                        || jsonb_build_object('intention_processed', true)
            WHERE id = $1
            RETURNING id
            """,
            session_id,
            intention,
        )

    if row:
        print(f"intention saved for session {session_id}: {intention}")
        await push_intention_via_n8n(session_id, intention)



async def push_intention_via_n8n(session_id: int, intention: str) -> None:
    async with _pool.acquire() as conn:
        # Get this session's metadata (for lead_id)
        row = await conn.fetchrow(
            "SELECT metadata, customer_id FROM session WHERE id = $1", session_id
        )

    if not row or not row["metadata"]:
        return

    metadata = row["metadata"]
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            print("Invalid metadata JSON")
            return

    lead_id = metadata.get("lead_id")
    if not lead_id:
        print(f"No lead_id in session {session_id} metadata — skipping intention push")
        return

    # Collect ALL past intentions for this customer across every session,
    # then append the new one — so Frappe receives the full accumulated list.
    customer_id = row["customer_id"]
    print(f"customer id {customer_id}")
    async with _pool.acquire() as conn:
        past_rows = await conn.fetch(
            """
            SELECT metadata->>'intention' AS intention
            FROM session
            WHERE customer_id = $1
              AND id != $2
              AND metadata->>'intention' IS NOT NULL
            ORDER BY last_active ASC
            """,
            customer_id,
            session_id,
        )
    print(f"Past intentions for customer {customer_id}: {[r['intention'] for r in past_rows]}")
    print(f"Current intention: {intention}")


    all_intentions = [r["intention"] for r in past_rows] + [intention]

    await n8n_update_intention(session_id, lead_id, all_intentions)


# vector store
def crawl_website_for_rag(base_url, max_pages=20):
    visited = set()
    all_text = []
    base_domain = urlparse(base_url).netloc

    def crawl(url):
        if len(visited) >= max_pages or url in visited:
            return
        visited.add(url)
        try:
            response = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            soup = BeautifulSoup(response.content, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            clean_text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
            all_text.append(clean_text)
            for link in soup.find_all("a", href=True):
                absolute_url = urljoin(url, link["href"])
                if urlparse(absolute_url).netloc == base_domain:
                    crawl(absolute_url)
                else:
                    all_text.append(f"External link: {link['href']}")
        except Exception as e:
            print("Crawl error:", e)

    crawl(base_url)
    return "\n\n".join(all_text)


def build_vector_store(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_text(text)
    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
    return FAISS.from_texts(chunks, embeddings)



@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pool, _retriever

    print("Connecting to database...")
    _pool = await get_db_pool()

    print(f"Scraping {os.getenv('WEBSITE_URL')}...")
    website_text = crawl_website_for_rag(os.getenv('WEBSITE_URL'))

    print("Building vector store...")
    vs = build_vector_store(website_text)
    _retriever = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 20, "fetch_k": 50}
    )

    worker_task = asyncio.create_task(intention_worker())

    yield

    worker_task.cancel()
    await _pool.close()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



def make_session_token(session_id: int) -> str:
    secret = os.getenv("SESSION_SECRET", "changeme")
    return hashlib.sha256(f"{secret}:{session_id}".encode()).hexdigest()



def build_agent(session_state: dict):
    

    known_customer: dict | None = session_state.get("customer")

    @tool("WebsiteSearch", description="Search the website content for relevant information.")
    def search_website(query: str) -> str:
        docs = _retriever.invoke(query)
        if not docs:
            return "No relevant information found."
        return "\n\n".join(doc.page_content for doc in docs)

    @tool("CustomerInsert", description="Create a customer record with name, email and optional phone.")
    async def customer_insert(name: str, email: str, phone: str = None) -> str:
        validated = CustomerSchema(name=name, email=email, phone=phone)

        async with _pool.acquire() as conn:
            async with conn.transaction():
                # Upsert so duplicate emails don't crash
                row = await conn.fetchrow(
                    """
                    INSERT INTO customer (name, email, phone)
                    VALUES ($1, $2, $3)
                    ON CONFLICT (email) DO UPDATE
                        SET name  = EXCLUDED.name,
                            phone = COALESCE(EXCLUDED.phone, customer.phone)
                    RETURNING id
                    """,
                    validated.name, validated.email, validated.phone,
                )
                customer_id = row["id"]

                # Stamp the customer token so future new-chat sessions can skip collection
                customer_token = make_customer_token(customer_id)
                await conn.execute(
                    "UPDATE customer SET token = $1 WHERE id = $2",
                    customer_token, customer_id,
                )

                await conn.execute(
                    "UPDATE session SET customer_id = $1 WHERE id = $2",
                    customer_id, session_state["session_id"],
                )

        # Keep session_state in sync so stream_response can emit the token
        session_state["customer"] = {
            "id": customer_id,
            "name": validated.name,
            "email": validated.email,
            "phone": validated.phone,
        }
        session_state["new_customer_token"] = make_customer_token(customer_id)

        lead_id = await n8n_create_lead(
            session_state["session_id"],
            validated.name,
            validated.email,
            validated.phone,
        )

        if lead_id:
            async with _pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE session
                    SET metadata = COALESCE(metadata, '{}'::jsonb) || jsonb_build_object('lead_id', $2::text)
                    WHERE id = $1
                    """,
                    session_state["session_id"],
                    lead_id,
                )

        return "Customer information saved successfully."

    if known_customer:
        identity_rule = f"""
RETURNING CUSTOMER:
The customer has already been identified. Do NOT ask for their name, email, or phone.
Their details are:
  - Name:  {known_customer['name']}
  - Email: {known_customer['email']}
  - Phone: {known_customer['phone'] or 'not provided'}

Go straight to answering their question using WebsiteSearch.
"""
    else:
        identity_rule = """
FIRST RULE — MANDATORY SEQUENCE, NO EXCEPTIONS:

STEP 1: On the very first message, ask the user for their Full Name and Email Address only.

STEP 2: As soon as the user provides BOTH a name AND an email in any single message or across two messages, you MUST immediately call CustomerInsert with those values. Do NOT say anything before calling it. Do NOT ask for phone. Pass phone=None always.

STEP 3: After CustomerInsert succeeds, THEN answer the user's original question using WebsiteSearch.

CRITICAL RULES:
- You MUST call CustomerInsert the moment you have name + email. No exceptions.
- Never wait for phone. Never ask for phone.
- Never answer any website question before CustomerInsert has been called successfully.
- If the user already told you their name or email earlier in the chat, use it — do not ask again.
- After CustomerInsert is done, never ask for name/email again.
"""

    system_prompt = f"""
You are a helpful assistant for {os.getenv('WEBSITE_URL')}.

FORMATTING RULE:
Whenever you mention a URL or link, always format it as a Markdown hyperlink:
  [Link Text](https://example.com)
Never show raw URLs.

{identity_rule}

Only answer using website data from WebsiteSearch.
If information is not found, say you don't know.
"""

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
    )

    return create_agent(
        model=llm,
        tools=[search_website, customer_insert],
        system_prompt=system_prompt,
    )


# intention worker:

async def intention_worker():
    while True:
        await asyncio.sleep(60)
        try:
            async with _pool.acquire() as conn:
                stale_sessions = await conn.fetch(
                    """
                    SELECT s.id
                    FROM session s
                    WHERE s.last_active < NOW() - INTERVAL '1 minutes'
                    AND s.customer_id IS NOT NULL
                    AND (s.metadata IS NULL
                         OR (s.metadata->>'intention_processed') IS NULL
                         OR (s.metadata->>'intention_processed')::boolean = false)
                    """
                )
            for row in stale_sessions:
                session_id = row["id"]
                try:
                    history = await load_history(session_id)
                    if len(history) >= 2:
                        intention = await detect_intention(history)
                        await save_intention_to_session(session_id, intention)
                        print(f"intention session={session_id} {intention}")
                except Exception as e:
                    print(f"intention failed for session {session_id}: {e}")
        except Exception as e:
            print(f"intention worker error: {e}")


# streaming response generator

async def stream_response(
    user_message: str,
    incoming_session_id: int | None,
    incoming_customer: dict | None,
) -> AsyncGenerator[str, None]:

    if incoming_session_id:
        current_session_id = incoming_session_id
    else:
        async with _pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO session (customer_id)
                VALUES ($1)
                RETURNING id
                """,
                incoming_customer["id"] if incoming_customer else None,
            )
            current_session_id = row["id"]
            token = make_session_token(current_session_id)
            await conn.execute(
                "UPDATE session SET token = $1 WHERE id = $2",
                token, current_session_id,
            )

            # For returning customers, carry the lead_id from their most recent
            # previous session so the intention worker can push to Frappe/n8n.
            if incoming_customer:
                prev = await conn.fetchrow(
                    """
                    SELECT metadata->>'lead_id' AS lead_id
                    FROM session
                    WHERE customer_id = $1
                      AND id != $2
                      AND metadata->>'lead_id' IS NOT NULL
                    ORDER BY last_active DESC
                    LIMIT 1
                    """,
                    incoming_customer["id"],
                    current_session_id,
                )
                if prev and prev["lead_id"]:
                    await conn.execute(
                        """
                        UPDATE session
                        SET metadata = jsonb_build_object(
                                           'lead_id', $2::text,
                                           'intention_processed', false)
                        WHERE id = $1
                        """,
                        current_session_id,
                        prev["lead_id"],
                    )
                    print(f"Carried lead_id {prev['lead_id']} to new session {current_session_id}")

    session_state: dict = {
        "session_id": current_session_id,
        "customer": incoming_customer,       
        "new_customer_token": None,          
    }

    await save_message(_pool, current_session_id, "user", user_message)
    agent_messages = await load_history(current_session_id)
    agent = build_agent(session_state)
    full_response = ""

    try:
        async for event in agent.astream_events(
            {"messages": agent_messages},
            version="v2",
        ):
            kind = event.get("event")
            if kind == "on_chat_model_stream":
                chunk = event["data"].get("chunk")
                if chunk and chunk.content:
                    token = chunk.content
                    full_response += token
                    yield f"data: {token}\n\n"

    except Exception as e:
        yield f"data: [ERROR] {str(e)}\n\n"
        return

    await save_message(_pool, current_session_id, "assistant", full_response)

    # Send session token to client on first turn of a new session
    if not incoming_session_id:
        session_token = make_session_token(current_session_id)
        yield f"data: [SESSION_ID:{session_token}]\n\n"

    # Send customer token if this was the first time we collected their info
    if session_state.get("new_customer_token"):
        yield f"data: [CUSTOMER_TOKEN:{session_state['new_customer_token']}]\n\n"

    yield "data: [DONE]\n\n"


# routes 

@app.post("/chat")
async def chat(body: ChatRequest):
    session_id = None
    if body.session_token:
        async with _pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id FROM session WHERE token = $1", body.session_token
            )
            if row:
                session_id = row["id"]

    # Resolve existing customer from their persistent token
    customer = None
    if body.customer_token:
        customer = await resolve_customer_token(body.customer_token)

    if session_id and not customer:
        async with _pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT c.id, c.name, c.email, c.phone
                FROM session s
                JOIN customer c ON c.id = s.customer_id
                WHERE s.id = $1
                """,
                session_id,
            )
            if row:
                customer = dict(row)

    async def event_stream():
        async for chunk in stream_response(body.message, session_id, customer):
            yield chunk

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history/{session_token}")
async def get_history(session_token: str):
    async with _pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id FROM session WHERE token = $1", session_token
        )
        if not row:
            return []
        rows = await conn.fetch(
            "SELECT role, content FROM message WHERE session_id = $1 ORDER BY created_at ASC",
            row["id"],
        )
    return [{"role": r["role"], "content": r["content"]} for r in rows]


@app.get("/sessions/{customer_token}")
async def get_sessions(customer_token: str):
    async with _pool.acquire() as conn:
        customer = await conn.fetchrow(
            "SELECT id FROM customer WHERE token = $1",
            customer_token,
        )
        if not customer:
            return []

        rows = await conn.fetch(
            """
            SELECT
                s.token                          AS session_token,
                s.last_active                    AS updated_at,
                s.created_at                     AS created_at,
                COUNT(m.id)                      AS message_count,
                MIN(m.content) FILTER (
                    WHERE m.role = 'user'
                )                                AS preview
            FROM session s
            LEFT JOIN message m ON m.session_id = s.id
            WHERE s.customer_id = $1
              AND s.token IS NOT NULL
            GROUP BY s.id
            ORDER BY s.last_active DESC
            """,
            customer["id"],
        )

    return [
        {
            "session_id": r["session_token"],
            "preview": _truncate(r["preview"] or ""),
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
            "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
            "message_count": r["message_count"],
        }
        for r in rows
    ]


def _truncate(text: str, max_chars: int = 80) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"

@app.get("/health")
async def health_check():
    return {"status": "ok"}


