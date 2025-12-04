# app.py - COMPLETE Commander System for Render
# Includes: All endpoints, Sandbox runner, Override tokens, Creator API, File uploads

import os
import time
import uuid
import threading
import asyncio
import json
import io
import hashlib
import re
import smtplib
import zipfile
import tempfile
import subprocess
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

from fastapi import FastAPI, HTTPException, Header, Body, Depends, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from jose import jwt, JWTError
from passlib.context import CryptContext
import httpx

# ==================== CONFIGURATION ====================
SECRET_KEY = os.environ.get("SECRET_KEY", "change_this_in_render")
CREATOR_EMAIL = os.environ.get("CREATOR_EMAIL", "ssemujjua3@gmail.com")
CREATOR_PASSWORD = os.environ.get("CREATOR_PASSWORD", "ChangeMe123!")
DATABASE_URL = os.environ.get("DATABASE_URL", "")
SANDBOX_RUNNER_URL = os.environ.get("SANDBOX_RUNNER_URL", "")
RENDER_DEPLOY_HOOK = os.environ.get("RENDER_DEPLOY_HOOK", "")
OVERRIDE_TOKEN = os.environ.get("OVERRIDE_TOKEN", None)
AUDIT_LOG_PATH = os.environ.get("AUDIT_LOG_PATH", None)
CREATOR_API_KEY = os.environ.get("CREATOR_API_KEY", "creator-api-key")
SMTP_HOST = os.environ.get("SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("SMTP_PORT", 587))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASS = os.environ.get("SMTP_PASS", "")
EMAIL_FROM = os.environ.get("EMAIL_FROM", "commander@example.com")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
RATE_LIMIT_PER_MINUTE = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60"))

# ==================== INITIAL SETUP ====================
pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7

# ==================== DATABASE MODELS ====================
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Boolean, JSON, ForeignKey, MetaData
from sqlalchemy.orm import sessionmaker, declarative_base, relationship
from sqlalchemy.sql import func
from sqlalchemy.ext.declarative import declarative_base

# Vector support
USE_PG = False
try:
    if DATABASE_URL and DATABASE_URL.startswith("postgres"):
        from pgvector.sqlalchemy import Vector
        USE_PG = True
except Exception:
    USE_PG = False

if DATABASE_URL:
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
else:
    engine = create_engine("sqlite:///./commander.sqlite", connect_args={"check_same_thread": False})

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(256), unique=True, index=True)
    hashed_password = Column(String(512), nullable=True)
    api_key = Column(String(256), unique=True, index=True, nullable=True)
    is_admin = Column(Boolean, default=False)
    created_at = Column(DateTime, server_default=func.now())

class Bot(Base):
    __tablename__ = "bots"
    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"))
    name = Column(String(128))
    skills = Column(JSON, default=[])
    created_at = Column(DateTime, server_default=func.now())
    alive = Column(Boolean, default=True)
    generated_code_id = Column(String(64), nullable=True)
    owner = relationship("User")

class Task(Base):
    __tablename__ = "tasks"
    id = Column(Integer, primary_key=True, index=True)
    bot_id = Column(Integer, ForeignKey("bots.id"))
    task_id = Column(String(64), unique=True, index=True, nullable=False)
    payload = Column(Text)
    result = Column(JSON, nullable=True)
    status = Column(String(32), default="pending")
    created_at = Column(DateTime, server_default=func.now())

class GeneratedCode(Base):
    __tablename__ = "generated_code"
    id = Column(String(64), primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"))
    code = Column(Text)
    meta = Column(JSON, default={})
    approved = Column(Boolean, default=False)
    created_at = Column(DateTime, server_default=func.now())
    approved_at = Column(DateTime, nullable=True)

# Memory chunks with vector support
if USE_PG:
    class MemoryChunk(Base):
        __tablename__ = "memory_chunks"
        id = Column(String(64), primary_key=True)
        source = Column(String(512))
        source_id = Column(String(256))
        text = Column(Text)
        meta = Column(JSON, default={})
        embedding = Column(Vector(384))
        created_at = Column(DateTime, server_default=func.now())
else:
    class MemoryChunk(Base):
        __tablename__ = "memory_chunks"
        id = Column(String(64), primary_key=True)
        source = Column(String(512))
        source_id = Column(String(256))
        text = Column(Text)
        meta = Column(JSON, default={})
        embedding = Column(JSON, default=[])
        created_at = Column(DateTime, server_default=func.now())

# Rate limiting table
class RateLimit(Base):
    __tablename__ = "rate_limits"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    endpoint = Column(String(128))
    count = Column(Integer, default=0)
    reset_time = Column(DateTime)
    created_at = Column(DateTime, server_default=func.now())

Base.metadata.create_all(bind=engine)

# ==================== EMBEDDINGS ====================
EMBED_DIM = 384
try:
    from sentence_transformers import SentenceTransformer
    _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    def embed_texts(texts: List[str]) -> List[List[float]]:
        arr = _embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [list(map(float, a)) for a in arr]
    
    EMBED_DIM = _embed_model.get_sentence_embedding_dimension()
except Exception:
    def embed_texts(texts: List[str]) -> List[List[float]]:
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            vec = [b/255.0 for b in h[:EMBED_DIM]]
            out.append(vec)
        return out

# ==================== UTILITIES ====================
_audit_lock = threading.Lock()
_audit = []

def audit_record(entry: Dict[str, Any]):
    entry = dict(entry)
    entry.setdefault("ts", time.time())
    with _audit_lock:
        _audit.append(entry)
        if len(_audit) > 5000:
            del _audit[0:1000]
        if AUDIT_LOG_PATH:
            try:
                with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, default=str) + "\n")
            except Exception:
                pass

def get_audit(limit: int = 200) -> List[Dict[str, Any]]:
    with _audit_lock:
        return list(reversed(_audit))[:limit]

def send_email(to_email: str, subject: str, body: str) -> bool:
    if not SMTP_HOST or not SMTP_USER or not SMTP_PASS:
        return False
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = EMAIL_FROM
        msg["To"] = to_email
        msg.set_content(body)
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as s:
            s.starttls()
            s.login(SMTP_USER, SMTP_PASS)
            s.send_message(msg)
        return True
    except Exception as e:
        audit_record({"action": "email_failed", "error": str(e), "to": to_email})
        return False

# ==================== RATE LIMITING ====================
def check_rate_limit(user_id: int, endpoint: str):
    db = SessionLocal()
    try:
        now = datetime.utcnow()
        limit = RateLimit.query.filter(
            RateLimit.user_id == user_id,
            RateLimit.endpoint == endpoint,
            RateLimit.reset_time > now
        ).first()
        
        if not limit:
            limit = RateLimit(user_id=user_id, endpoint=endpoint, count=1, reset_time=now + timedelta(minutes=1))
            db.add(limit)
        else:
            if limit.count >= RATE_LIMIT_PER_MINUTE:
                raise HTTPException(429, "Rate limit exceeded. Try again in a minute.")
            limit.count += 1
        
        db.commit()
    finally:
        db.close()

# ==================== SECURITY ====================
HIGH_RISK_KEYWORDS = [
    "delete database", "drop table", "format disk", "rm -rf", "shutdown", "reboot",
    "export keys", "reveal secret", "exfiltrate", "transfer funds", "send money",
    "execute shell", "open reverse shell", "spawn root shell", "modify env",
    "change secret", "kill process", "kill -9", "poweroff", "halt"
]

def is_high_risk_command(command_text: str) -> bool:
    if not command_text:
        return False
    text = command_text.lower()
    for kw in HIGH_RISK_KEYWORDS:
        if kw in text:
            return True
    if "subprocess" in text or "os.system" in text or "exec(" in text:
        return True
    return False

# ==================== AUTHENTICATION ====================
def create_access_token(data: dict, expires_delta: Optional[int] = None):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(
        minutes=expires_delta or ACCESS_TOKEN_EXPIRE_MINUTES
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def decode_token(token: str) -> Optional[str]:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("sub")
    except Exception:
        return None

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_current_user(token: str = Header(None), db = Depends(get_db)):
    if not token:
        raise HTTPException(401, "Missing token")
    username = decode_token(token)
    if not username:
        raise HTTPException(401, "Invalid token")
    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise HTTPException(401, "User not found")
    return user

def api_key_auth(x_api_key: str = Header(None), db = Depends(get_db)):
    if not x_api_key:
        raise HTTPException(401, "Missing X-API-Key header")
    
    # Check if it's the creator API key
    if x_api_key == CREATOR_API_KEY:
        user = db.query(User).filter(User.username == CREATOR_EMAIL).first()
        if user:
            return user
    
    # Check if it's a user API key
    user = db.query(User).filter(User.api_key == x_api_key).first()
    if not user:
        raise HTTPException(401, "Invalid API key")
    
    return user

# ==================== BOT SYSTEM ====================
class BotAgent:
    def __init__(self, db_model):
        self.id = db_model.id
        self.name = db_model.name
        self.skills = db_model.skills or []
        self.alive = db_model.alive

    async def execute(self, task_id: str, payload: str) -> Dict[str, Any]:
        await asyncio.sleep(0.1)
        if "analysis" in self.skills:
            return {"ok": True, "analysis": payload[:400]}
        elif "code" in self.skills:
            return {"ok": True, "note": "Code tasks require sandbox runner"}
        else:
            return {"ok": True, "result": f"{self.name} did: {payload}"}

class BotFactory:
    def __init__(self, db):
        self.db = db

    def create_bot(self, owner_id: int, name: str, skills: list):
        bot = Bot(owner_id=owner_id, name=name, skills=skills)
        self.db.add(bot)
        self.db.commit()
        self.db.refresh(bot)
        return bot

    def remove_bot(self, bot_id: int):
        bot = self.db.query(Bot).filter(Bot.id == bot_id).first()
        if bot:
            self.db.delete(bot)
            self.db.commit()

    def list_bots_for_owner(self, owner_id: int):
        return self.db.query(Bot).filter(Bot.owner_id == owner_id).all()

    def get_bot(self, bot_id: int):
        return self.db.query(Bot).filter(Bot.id == bot_id).first()

    def store_generated_code(self, owner_id: int, code_text: str, meta: dict):
        code_id = str(uuid.uuid4())
        gc = GeneratedCode(id=code_id, owner_id=owner_id, code=code_text, meta=meta)
        self.db.add(gc)
        self.db.commit()
        self.db.refresh(gc)
        return code_id

    def approve_code(self, code_id: str):
        gc = self.db.query(GeneratedCode).filter(GeneratedCode.id == code_id).first()
        if not gc:
            return False
        gc.approved = True
        gc.approved_at = datetime.utcnow()
        self.db.commit()
        return True

# ==================== OPENAI INTEGRATION ====================
class OpenAIClient:
    def __init__(self):
        self.api_key = OPENAI_API_KEY
        self.enabled = bool(self.api_key)
        
    async def generate_code(self, spec: dict) -> str:
        if not self.enabled:
            return self._fallback_code(spec)
        
        try:
            import openai
            openai.api_key = self.api_key
            
            prompt = f"""Generate a Python class called GeneratedBot with the following specifications:
Name: {spec.get('name', 'Unnamed')}
Purpose: {spec.get('purpose', 'General purpose')}
Skills: {spec.get('skills', [])}
Instructions: {spec.get('instructions', '')}

The class should have:
1. An __init__ method accepting name and skills
2. An async execute method accepting a task string
3. Return a dictionary with at least 'ok' and 'result' keys

Generate ONLY the Python code, no explanations:"""
            
            response = await openai.ChatCompletion.acreate(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful code generator. Output only valid Python code."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            audit_record({"action": "openai_error", "error": str(e)})
            return self._fallback_code(spec)
    
    def _fallback_code(self, spec: dict) -> str:
        name = spec.get('name', 'GeneratedBot')
        return f'''class {name}:
    def __init__(self, name, skills):
        self.name = name
        self.skills = skills
    
    async def execute(self, task):
        return {{"ok": True, "result": f"Executed: {{task}}"}}
'''

# ==================== SANDBOX RUNNER ====================
class SandboxRunner:
    def __init__(self, external_url: str = None):
        self.external_url = external_url or SANDBOX_RUNNER_URL
        self.internal_enabled = not self.external_url
        
    async def run_code(self, code_id: str, code: str, meta: dict) -> Dict[str, Any]:
        if self.external_url:
            return await self._call_external_sandbox(code_id, code, meta)
        else:
            return await self._run_internal_sandbox(code_id, code, meta)
    
    async def _call_external_sandbox(self, code_id: str, code: str, meta: dict) -> Dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{self.external_url.rstrip('/')}/run_code",
                    json={"code_id": code_id, "code": code, "meta": meta}
                )
                response.raise_for_status()
                return response.json()
        except Exception as e:
            return {"error": f"Sandbox runner error: {str(e)}", "code_id": code_id}
    
    async def _run_internal_sandbox(self, code_id: str, code: str, meta: dict) -> Dict[str, Any]:
        """Internal sandbox - WARNING: Not safe for production!"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            f.flush()
            temp_path = f.name
        
        try:
            # Run in isolated environment
            result = subprocess.run(
                ['python', '-c', f'''
import sys
sys.path.insert(0, ".")
exec("""{code.replace('"', '\\"').replace("'", "\\'")}""")
try:
    from generated_bot import GeneratedBot
    bot = GeneratedBot("{meta.get('name', 'test')}", {meta.get('skills', [])})
    import asyncio
    result = asyncio.run(bot.execute("test task"))
    print(json.dumps(result))
except Exception as e:
    print(json.dumps({{"error": str(e)}}))
'''],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=tempfile.gettempdir()
            )
            
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()
            
            try:
                if stdout:
                    output = json.loads(stdout)
                else:
                    output = {"error": "No output", "stderr": stderr}
            except json.JSONDecodeError:
                output = {"stdout": stdout, "stderr": stderr, "returncode": result.returncode}
            
            return {
                "code_id": code_id,
                "result": output,
                "success": result.returncode == 0,
                "execution_time": 0.5  # simulated
            }
            
        except subprocess.TimeoutExpired:
            return {"error": "Execution timeout", "code_id": code_id}
        except Exception as e:
            return {"error": f"Internal error: {str(e)}", "code_id": code_id}
        finally:
            try:
                os.unlink(temp_path)
            except:
                pass

# ==================== COMMANDER SYSTEM ====================
class Commander:
    def __init__(self):
        self.db = SessionLocal()
        self.factory = BotFactory(self.db)
        self.openai = OpenAIClient()
        self.sandbox = SandboxRunner()
        self.creator_mode = False
        self.keep_alive_manager = None

    def current_user_id_for_command(self, user=None) -> int:
        if user and hasattr(user, 'id'):
            return user.id
        return 1  # Fallback

    def perform_command_text(self, command_text: str, user=None) -> Dict[str, Any]:
        cmd = (command_text or "").strip()
        if not cmd:
            raise ValueError("empty command")

        if cmd.startswith("create_bot"):
            m_name = re.search(r'name=([^\s]+)', cmd)
            m_skills = re.search(r'skills=\[(.*?)\]', cmd)
            name = m_name.group(1) if m_name else f"bot-{int(time.time())}"
            skills = []
            if m_skills:
                skills = [s.strip().strip('"').strip("'") for s in m_skills.group(1).split(",") if s.strip()]
            owner = self.current_user_id_for_command(user)
            bot = self.factory.create_bot(owner, name, skills)
            return {"action": "create_bot", "bot_id": bot.id, "name": bot.name}

        elif cmd.startswith("delete_bot"):
            m = re.search(r'id=(\d+)', cmd)
            if not m:
                raise ValueError("delete_bot requires id=<bot_id>")
            bot_id = int(m.group(1))
            self.factory.remove_bot(bot_id)
            return {"action": "delete_bot", "bot_id": bot_id}

        elif cmd.startswith("assign_task"):
            m_bot = re.search(r'bot_id=(\d+)', cmd)
            m_task = re.search(r'task="([^"]+)"', cmd)
            if not m_bot or not m_task:
                raise ValueError('assign_task requires bot_id=<int> and task="..."')
            bot_id = int(m_bot.group(1))
            task_text = m_task.group(1)
            task_id = self.assign_task(bot_id, task_text, timeout=60)
            return {"action": "assign_task", "bot_id": bot_id, "task_id": task_id}

        elif cmd.startswith("enable_creator"):
            if not user or not user.is_admin:
                raise ValueError("Only admins can enable creator mode")
            self.creator_mode = True
            return {"action": "enable_creator", "creator_mode": True}

        elif cmd.startswith("disable_creator"):
            if not user or not user.is_admin:
                raise ValueError("Only admins can disable creator mode")
            self.creator_mode = False
            return {"action": "disable_creator", "creator_mode": False}

        else:
            raise ValueError(f"Unknown command. Available: create_bot, delete_bot, assign_task, enable_creator, disable_creator")

    async def generate_code_with_ai(self, owner_id: int, spec: dict):
        code_text = await self.openai.generate_code(spec)
        return self.factory.store_generated_code(owner_id, code_text, spec)

    async def test_code(self, code_id: str):
        gc = self.db.query(GeneratedCode).filter(GeneratedCode.id == code_id).first()
        if not gc:
            return {"error": "code not found"}
        
        return await self.sandbox.run_code(code_id, gc.code, gc.meta)

    def create_bot_from_code(self, owner_id: int, code_id: str, name: str, skills: list):
        gc = self.db.query(GeneratedCode).filter(
            GeneratedCode.id == code_id,
            GeneratedCode.approved == True
        ).first()
        
        if not gc:
            return None
        
        bot = self.factory.create_bot(owner_id, name, skills)
        bot.generated_code_id = code_id
        self.db.add(bot)
        self.db.commit()
        self.db.refresh(bot)
        return bot

    def assign_task(self, bot_id: int, payload: str, timeout: int = 30):
        task_id = str(uuid.uuid4())
        task = Task(bot_id=bot_id, task_id=task_id, payload=payload, status="pending")
        self.db.add(task)
        self.db.commit()
        
        def run_async():
            asyncio.run(self._execute_and_store(bot_id, task_id, payload, timeout))
        
        threading.Thread(target=run_async, daemon=True).start()
        return task_id

    async def _execute_and_store(self, bot_id: int, task_id: str, payload: str, timeout: int):
        db = SessionLocal()
        try:
            task = db.query(Task).filter(Task.task_id == task_id).first()
            if not task:
                return
            
            task.status = "running"
            db.commit()
            
            bot_model = db.query(Bot).filter(Bot.id == bot_id).first()
            if not bot_model:
                task.status = "failed"
                task.result = {"error": "bot not found"}
                db.commit()
                return
            
            bot = BotAgent(bot_model)
            try:
                res = await asyncio.wait_for(bot.execute(task_id, payload), timeout=timeout)
                task.result = res
                task.status = "done"
            except Exception as e:
                task.result = {"error": str(e)}
                task.status = "failed"
            db.commit()
        finally:
            db.close()

# ==================== KEEP-ALIVE SYSTEM ====================
class KeepAliveManager:
    def __init__(self, interval_minutes: int = 5):
        self.interval = interval_minutes * 60
        self._running = False
        self._thread = None
        self._ping_count = 0
        
    def start(self) -> Dict[str, Any]:
        if self._running:
            return {"status": "already_running"}
        
        self._running = True
        
        def run_keep_alive():
            import requests
            port = os.environ.get("PORT", "8000")
            
            # Try to get external URL from environment
            external_url = os.environ.get("RENDER_EXTERNAL_URL")
            if external_url:
                base_url = external_url
            else:
                base_url = f"http://localhost:{port}"
            
            while self._running:
                try:
                    requests.get(f"{base_url}/health", timeout=10)
                    self._ping_count += 1
                    
                    # Log every 10 pings
                    if self._ping_count % 10 == 0:
                        audit_record({"action": "keep_alive_ping", "count": self._ping_count, "url": base_url})
                    
                except Exception as e:
                    audit_record({"action": "keep_alive_error", "error": str(e)})
                
                # Sleep with check for stop
                for _ in range(self.interval // 10):
                    if not self._running:
                        break
                    time.sleep(10)
        
        self._thread = threading.Thread(target=run_keep_alive, daemon=True)
        self._thread.start()
        
        audit_record({"action": "keep_alive_started", "interval": self.interval})
        return {"status": "started", "interval_minutes": self.interval // 60}
    
    def stop(self) -> Dict[str, Any]:
        self._running = False
        audit_record({"action": "keep_alive_stopped", "total_pings": self._ping_count})
        return {"status": "stopping", "total_pings": self._ping_count}
    
    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "ping_count": self._ping_count,
            "thread_alive": self._thread.is_alive() if self._thread else False,
            "interval_seconds": self.interval
        }

# ==================== FASTAPI APP ====================
app = FastAPI(title="Commander System", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

commander = Commander()
keep_alive = KeepAliveManager()
commander.keep_alive_manager = keep_alive

# Startup event
@app.on_event("startup")
def startup_event():
    db = SessionLocal()
    try:
        # Create creator user if not exists
        user = db.query(User).filter(User.username == CREATOR_EMAIL).first()
        if not user:
            hashed = pwd_ctx.hash(CREATOR_PASSWORD)
            api_key = CREATOR_API_KEY
            user = User(username=CREATOR_EMAIL, hashed_password=hashed, api_key=api_key, is_admin=True)
            db.add(user)
            db.commit()
            audit_record({"action": "init_create_creator", "email": CREATOR_EMAIL})
        
        # Start keep-alive (delayed to ensure app is ready)
        def delayed_start():
            time.sleep(10)
            keep_alive.start()
        
        threading.Thread(target=delayed_start, daemon=True).start()
        
    finally:
        db.close()

# ==================== HEALTH ENDPOINTS ====================
@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": time.time(), "service": "commander"}

@app.get("/api/ping")
def ping():
    return {"pong": time.time(), "service": "commander"}

# ==================== AUTH ENDPOINTS ====================
class LoginRequest(BaseModel):
    email: str
    password: str

class RegisterRequest(BaseModel):
    username: str
    password: Optional[str] = None

@app.post("/api/login")
def login(req: LoginRequest):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == req.email).first()
        if not user or not user.hashed_password or not pwd_ctx.verify(req.password, user.hashed_password):
            raise HTTPException(401, "Invalid credentials")
        
        token = create_access_token({"sub": user.username})
        
        audit_record({"action": "login", "username": user.username, "success": True})
        return {"access_token": token, "api_key": user.api_key, "is_admin": user.is_admin}
    finally:
        db.close()

@app.post("/api/register")
def register(req: RegisterRequest):
    db = SessionLocal()
    try:
        if db.query(User).filter(User.username == req.username).first():
            raise HTTPException(400, "User already exists")
        
        user = User(username=req.username)
        if req.password:
            user.hashed_password = pwd_ctx.hash(req.password)
        
        user.api_key = str(uuid.uuid4())
        db.add(user)
        db.commit()
        
        audit_record({"action": "register", "username": req.username})
        return {"username": user.username, "api_key": user.api_key, "message": "Registration successful"}
    finally:
        db.close()

@app.post("/api/change_password")
def change_password(payload: dict = Body(...), user = Depends(get_current_user)):
    old = payload.get("old_password")
    new = payload.get("new_password")
    if not old or not new:
        raise HTTPException(400, "old_password and new_password required")
    
    db = SessionLocal()
    try:
        u = db.query(User).filter(User.username == user.username).first()
        if not u or not u.hashed_password:
            raise HTTPException(403, "Cannot change password")
        if not pwd_ctx.verify(old, u.hashed_password):
            raise HTTPException(403, "Old password incorrect")
        
        u.hashed_password = pwd_ctx.hash(new)
        db.commit()
        
        audit_record({"action": "change_password", "user": u.username})
        return {"changed": True, "message": "Password changed successfully"}
    finally:
        db.close()

# ==================== BOT ENDPOINTS ====================
@app.post("/api/bots")
def create_bot(payload: dict = Body(...), user = Depends(get_current_user)):
    check_rate_limit(user.id, "create_bot")
    
    name = payload.get("name") or f"bot-{int(time.time())}"
    skills = payload.get("skills", ["general"])
    
    db = SessionLocal()
    try:
        bot = Bot(owner_id=user.id, name=name, skills=skills)
        db.add(bot)
        db.commit()
        db.refresh(bot)
        
        audit_record({"action": "create_bot", "name": name, "owner": user.username})
        return {"id": bot.id, "name": bot.name, "skills": skills, "message": "Bot created successfully"}
    finally:
        db.close()

@app.get("/api/bots")
def list_bots(user = Depends(get_current_user)):
    check_rate_limit(user.id, "list_bots")
    
    db = SessionLocal()
    try:
        bots = db.query(Bot).filter(Bot.owner_id == user.id).all()
        return {"bots": [
            {
                "id": b.id,
                "name": b.name,
                "skills": b.skills,
                "alive": b.alive,
                "created_at": b.created_at.isoformat()
            } for b in bots
        ]}
    finally:
        db.close()

@app.get("/api/bots/all")
def list_all_bots(user = Depends(api_key_auth)):
    """Admin only - list all bots"""
    if not user.is_admin:
        raise HTTPException(403, "Admin only")
    
    db = SessionLocal()
    try:
        bots = db.query(Bot).all()
        return {"bots": [
            {
                "id": b.id,
                "name": b.name,
                "skills": b.skills,
                "owner": b.owner.username if b.owner else None,
                "created_at": b.created_at.isoformat()
            } for b in bots
        ]}
    finally:
        db.close()

@app.delete("/api/bots/{bot_id}")
def delete_bot(bot_id: int, user = Depends(get_current_user)):
    db = SessionLocal()
    try:
        bot = db.query(Bot).filter(Bot.id == bot_id, Bot.owner_id == user.id).first()
        if not bot:
            raise HTTPException(404, "Bot not found or not authorized")
        
        db.delete(bot)
        db.commit()
        
        audit_record({"action": "delete_bot", "bot_id": bot_id, "by": user.username})
        return {"deleted": True, "message": f"Bot {bot_id} deleted"}
    finally:
        db.close()

# ==================== TASK ENDPOINTS ====================
@app.post("/api/assign_task")
def assign_task(payload: dict = Body(...), user = Depends(get_current_user)):
    check_rate_limit(user.id, "assign_task")
    
    bot_id = payload.get("bot_id")
    task_text = payload.get("task")
    timeout = int(payload.get("timeout", 30))
    
    if not bot_id or not task_text:
        raise HTTPException(400, "bot_id and task required")
    
    # Verify bot belongs to user
    db = SessionLocal()
    try:
        bot = db.query(Bot).filter(Bot.id == bot_id, Bot.owner_id == user.id).first()
        if not bot:
            raise HTTPException(404, "Bot not found or not authorized")
    finally:
        db.close()
    
    task_id = commander.assign_task(bot_id, task_text, timeout)
    
    audit_record({
        "action": "assign_task",
        "task_id": task_id,
        "bot_id": bot_id,
        "by": user.username,
        "task_preview": task_text[:100]
    })
    
    return {
        "task_id": task_id,
        "bot_id": bot_id,
        "status": "pending",
        "message": "Task assigned successfully"
    }

@app.get("/api/task/{task_id}")
def get_task(task_id: str, user = Depends(get_current_user)):
    db = SessionLocal()
    try:
        task = db.query(Task).filter(Task.task_id == task_id).first()
        if not task:
            raise HTTPException(404, "Task not found")
        
        # Verify user owns the bot that has this task
        bot = db.query(Bot).filter(Bot.id == task.bot_id, Bot.owner_id == user.id).first()
        if not bot and not user.is_admin:
            raise HTTPException(403, "Not authorized to view this task")
        
        return {
            "task_id": task.task_id,
            "bot_id": task.bot_id,
            "status": task.status,
            "result": task.result,
            "created_at": task.created_at.isoformat(),
            "payload_preview": task.payload[:200] if task.payload else None
        }
    finally:
        db.close()

@app.get("/api/tasks")
def list_tasks(user = Depends(get_current_user)):
    db = SessionLocal()
    try:
        # For admins, show all tasks
        if user.is_admin:
            tasks = db.query(Task).order_by(Task.created_at.desc()).limit(100).all()
        else:
            # For regular users, show only their tasks
            tasks = db.query(Task).join(Bot).filter(Bot.owner_id == user.id).order_by(Task.created_at.desc()).limit(100).all()
        
        return {"tasks": [
            {
                "task_id": t.task_id,
                "bot_id": t.bot_id,
                "status": t.status,
                "created_at": t.created_at.isoformat(),
                "payload_preview": t.payload[:100] if t.payload else None
            } for t in tasks
        ]}
    finally:
        db.close()

# ==================== CODE ENDPOINTS ====================
@app.post("/api/code/save")
async def save_code(payload: dict = Body(...), user = Depends(get_current_user)):
    check_rate_limit(user.id, "save_code")
    
    code = payload.get("code", "")
    name = payload.get("name", "unnamed")
    description = payload.get("description", "")
    skills = payload.get("skills", [])
    purpose = payload.get("purpose", "")
    
    if not code.strip():
        raise HTTPException(400, "Code cannot be empty")
    
    db = SessionLocal()
    try:
        code_id = str(uuid.uuid4())
        gc = GeneratedCode(
            id=code_id,
            owner_id=user.id,
            code=code,
            meta={
                "name": name,
                "description": description,
                "skills": skills,
                "purpose": purpose,
                "created_by": user.username
            }
        )
        db.add(gc)
        db.commit()
        
        audit_record({
            "action": "save_code",
            "code_id": code_id,
            "owner": user.username,
            "name": name
        })
        
        return {
            "code_id": code_id,
            "name": name,
            "message": "Code saved successfully"
        }
    finally:
        db.close()

@app.get("/api/code/list")
def list_codes(user = Depends(get_current_user)):
    """MISSING ENDPOINT - Now added!"""
    db = SessionLocal()
    try:
        codes = db.query(GeneratedCode).filter(GeneratedCode.owner_id == user.id).order_by(GeneratedCode.created_at.desc()).all()
        return {"codes": [
            {
                "id": c.id,
                "name": c.meta.get("name", "Unnamed"),
                "description": c.meta.get("description", ""),
                "approved": c.approved,
                "created_at": c.created_at.isoformat(),
                "code_preview": c.code[:100] if c.code else ""
            } for c in codes
        ]}
    finally:
        db.close()

@app.get("/api/code/{code_id}")
def get_code(code_id: str, user = Depends(get_current_user)):
    db = SessionLocal()
    try:
        gc = db.query(GeneratedCode).filter(GeneratedCode.id == code_id, GeneratedCode.owner_id == user.id).first()
        if not gc:
            raise HTTPException(404, "Code not found or not authorized")
        
        return {
            "id": gc.id,
            "code": gc.code,
            "meta": gc.meta,
            "approved": gc.approved,
            "created_at": gc.created_at.isoformat(),
            "approved_at": gc.approved_at.isoformat() if gc.approved_at else None
        }
    finally:
        db.close()

@app.post("/api/code/generate")
async def generate_code(payload: dict = Body(...), user = Depends(get_current_user)):
    """Generate code using AI"""
    check_rate_limit(user.id, "generate_code")
    
    spec = {
        "name": payload.get("name", "GeneratedBot"),
        "purpose": payload.get("purpose", "General purpose bot"),
        "skills": payload.get("skills", []),
        "instructions": payload.get("instructions", "")
    }
    
    if not spec["name"]:
        raise HTTPException(400, "Name is required")
    
    try:
        code_id = await commander.generate_code_with_ai(user.id, spec)
        
        audit_record({
            "action": "generate_code",
            "code_id": code_id,
            "owner": user.username,
            "spec": spec
        })
        
        return {
            "code_id": code_id,
            "message": "Code generated successfully",
            "spec": spec
        }
    except Exception as e:
        raise HTTPException(500, f"Code generation failed: {str(e)}")

@app.post("/api/code/run/{code_id}")
async def run_code(code_id: str, user = Depends(get_current_user)):
    check_rate_limit(user.id, "run_code")
    
    result = await commander.test_code(code_id)
    
    # Update code metadata with last test result
    db = SessionLocal()
    try:
        gc = db.query(GeneratedCode).filter(GeneratedCode.id == code_id, GeneratedCode.owner_id == user.id).first()
        if gc:
            gc.meta = {**(gc.meta or {}), "last_test_result": result, "last_tested": datetime.utcnow().isoformat()}
            db.commit()
    finally:
        db.close()
    
    # Send email notification
    subject = f"[Commander] Code Test Result - {code_id}"
    body = f"""
User: {user.username}
Code ID: {code_id}
Result: {json.dumps(result, indent=2)}

Test completed at: {datetime.utcnow().isoformat()}
"""
    send_email(CREATOR_EMAIL, subject, body)
    
    audit_record({
        "action": "code_run",
        "code_id": code_id,
        "owner": user.username,
        "result_summary": str(result)[:200]
    })
    
    return {"sandbox_result": result}

@app.post("/api/code/approve/{code_id}")
def approve_code(code_id: str, payload: dict = Body(...), user = Depends(get_current_user)):
    """HOW OVERRIDE TOKENS WORK:
    1. If user is admin: always allowed
    2. If user is not admin but provides correct OVERRIDE_TOKEN: allowed
    3. Otherwise: denied
    """
    provided_token = payload.get("override_token")
    
    # Check if override is required
    requires_override = not user.is_admin
    
    if requires_override:
        if not OVERRIDE_TOKEN:
            raise HTTPException(500, "Server override token not configured")
        if not provided_token or provided_token != OVERRIDE_TOKEN:
            raise HTTPException(403, "Override token required or invalid")
    
    db = SessionLocal()
    try:
        gc = db.query(GeneratedCode).filter(GeneratedCode.id == code_id, GeneratedCode.owner_id == user.id).first()
        if not gc:
            raise HTTPException(404, "Code not found or not authorized")
        
        gc.approved = True
        gc.approved_at = datetime.utcnow()
        db.commit()
        
        audit_record({
            "action": "code_approve",
            "code_id": code_id,
            "by": user.username,
            "used_override": requires_override and provided_token == OVERRIDE_TOKEN
        })
        
        return {
            "approved": True,
            "message": "Code approved successfully",
            "used_override": requires_override
        }
    finally:
        db.close()

@app.post("/api/code/deploy/{code_id}")
async def deploy_code(code_id: str, payload: dict = Body(...), user = Depends(get_current_user)):
    """HOW OVERRIDE TOKENS WORK FOR DEPLOYMENT:
    Same as approve - requires admin or override token
    """
    provided_token = payload.get("override_token")
    
    # Check if override is required
    requires_override = not user.is_admin
    
    if requires_override:
        if not OVERRIDE_TOKEN:
            raise HTTPException(500, "Server override token not configured")
        if not provided_token or provided_token != OVERRIDE_TOKEN:
            raise HTTPException(403, "Override token required or invalid")
    
    db = SessionLocal()
    try:
        gc = db.query(GeneratedCode).filter(GeneratedCode.id == code_id, GeneratedCode.owner_id == user.id).first()
        if not gc:
            raise HTTPException(404, "Code not found or not authorized")
        
        if not gc.approved:
            raise HTTPException(400, "Code must be approved before deployment")
        
        if not RENDER_DEPLOY_HOOK:
            raise HTTPException(500, "RENDER_DEPLOY_HOOK not configured")
        
        # Create zip package
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("bot.py", gc.code)
            zf.writestr("run.py", """
from bot import GeneratedBot
import asyncio
import os

bot_name = os.environ.get("BOT_NAME", "deployed")
bot_skills = os.environ.get("BOT_SKILLS", "[]")

async def main():
    bot = GeneratedBot(bot_name, eval(bot_skills))
    result = await bot.execute("startup")
    print(f"Deployment test: {result}")

if __name__ == "__main__":
    asyncio.run(main())
""")
            zf.writestr("requirements.txt", "fastapi\nuvicorn[standard]\n")
            zf.writestr("Dockerfile", """
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "run.py"]
""")
        
        z.seek(0)
        
        # Deploy to Render
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    RENDER_DEPLOY_HOOK,
                    files={"file": ("deploy.zip", z, "application/zip")},
                    data={
                        "name": f"bot-{code_id[:8]}",
                        "env_vars": json.dumps({
                            "BOT_NAME": gc.meta.get("name", "DeployedBot"),
                            "BOT_SKILLS": json.dumps(gc.meta.get("skills", []))
                        })
                    }
                )
                response.raise_for_status()
                res = response.json() if response.text else {"status": "deployment_triggered"}
        except Exception as e:
            raise HTTPException(500, f"Deploy error: {str(e)}")
        
        audit_record({
            "action": "code_deploy",
            "code_id": code_id,
            "by": user.username,
            "deploy_result": str(res)[:200],
            "used_override": requires_override
        })
        
        return {
            "deploy_result": res,
            "message": "Deployment initiated",
            "used_override": requires_override
        }
    finally:
        db.close()

@app.post("/api/code/create_bot/{code_id}")
def create_bot_from_code(code_id: str, payload: dict = Body(...), user = Depends(get_current_user)):
    """Create a bot from approved code"""
    name = payload.get("name", f"bot-from-{code_id[:8]}")
    skills = payload.get("skills", [])
    
    bot = commander.create_bot_from_code(user.id, code_id, name, skills)
    if not bot:
        raise HTTPException(400, "Cannot create bot from code. Make sure code is approved.")
    
    audit_record({
        "action": "create_bot_from_code",
        "code_id": code_id,
        "bot_id": bot.id,
        "owner": user.username
    })
    
    return {
        "bot_id": bot.id,
        "name": bot.name,
        "code_id": code_id,
        "message": "Bot created from code successfully"
    }

# ==================== FILE UPLOAD ENDPOINTS ====================
@app.post("/api/upload/pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    description: str = Form(""),
    user = Depends(get_current_user)
):
    """Upload and process PDF file"""
    check_rate_limit(user.id, "upload_pdf")
    
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(400, "Only PDF files are allowed")
    
    try:
        contents = await file.read()
        
        # Extract text from PDF (simplified - in production use pdfminer or PyPDF2)
        import PyPDF2
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(contents))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        if not text.strip():
            raise HTTPException(400, "Could not extract text from PDF")
        
        # Chunk and embed
        chunks = [text[i:i+1000] for i in range(0, len(text), 800)]
        embs = embed_texts(chunks)
        
        # Store in memory
        db = SessionLocal()
        count = 0
        try:
            for i, chunk in enumerate(chunks):
                mc = MemoryChunk(
                    id=str(uuid.uuid4()),
                    source=f"pdf:{file.filename}",
                    source_id=f"{file.filename}#{i}",
                    text=chunk,
                    meta={
                        "filename": file.filename,
                        "description": description,
                        "uploaded_by": user.username,
                        "uploaded_at": datetime.utcnow().isoformat()
                    },
                    embedding=embs[i]
                )
                db.add(mc)
                count += 1
            db.commit()
        finally:
            db.close()
        
        audit_record({
            "action": "upload_pdf",
            "filename": file.filename,
            "chunks": count,
            "owner": user.username
        })
        
        return {
            "filename": file.filename,
            "chunks": count,
            "text_length": len(text),
            "message": "PDF uploaded and processed successfully"
        }
        
    except Exception as e:
        raise HTTPException(500, f"PDF processing error: {str(e)}")

@app.post("/api/upload/text")
async def upload_text(
    file: UploadFile = File(...),
    description: str = Form(""),
    user = Depends(get_current_user)
):
    """Upload and process text file"""
    check_rate_limit(user.id, "upload_text")
    
    try:
        contents = await file.read()
        text = contents.decode('utf-8')
        
        # Chunk and embed
        chunks = [text[i:i+1000] for i in range(0, len(text), 800)]
        embs = embed_texts(chunks)
        
        # Store in memory
        db = SessionLocal()
        count = 0
        try:
            for i, chunk in enumerate(chunks):
                mc = MemoryChunk(
                    id=str(uuid.uuid4()),
                    source=f"text:{file.filename}",
                    source_id=f"{file.filename}#{i}",
                    text=chunk,
                    meta={
                        "filename": file.filename,
                        "description": description,
                        "uploaded_by": user.username,
                        "uploaded_at": datetime.utcnow().isoformat()
                    },
                    embedding=embs[i]
                )
                db.add(mc)
                count += 1
            db.commit()
        finally:
            db.close()
        
        audit_record({
            "action": "upload_text",
            "filename": file.filename,
            "chunks": count,
            "owner": user.username
        })
        
        return {
            "filename": file.filename,
            "chunks": count,
            "text_length": len(text),
            "message": "Text file uploaded and processed successfully"
        }
        
    except Exception as e:
        raise HTTPException(500, f"Text file processing error: {str(e)}")

# ==================== MEMORY ENDPOINTS ====================
@app.post("/api/memory/ingest_url")
async def ingest_url(payload: dict = Body(...), user = Depends(get_current_user)):
    check_rate_limit(user.id, "ingest_url")
    
    url = payload.get("url")
    if not url:
        raise HTTPException(400, "URL required")
    
    try:
        async with httpx.AsyncClient(timeout=20.0) as c:
            r = await c.get(url)
            r.raise_for_status()
            text = r.text
    except Exception as e:
        raise HTTPException(400, f"Failed to fetch URL: {str(e)}")
    
    # Basic HTML cleaning
    import re
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    if not text:
        return {"ingested": 0, "message": "No text content found"}
    
    # Chunk and embed
    chunks = [text[i:i+800] for i in range(0, len(text), 700)]
    embs = embed_texts(chunks)
    
    db = SessionLocal()
    try:
        count = 0
        for i, c in enumerate(chunks):
            mc = MemoryChunk(
                id=str(uuid.uuid4()),
                source=url,
                source_id=f"{url}#{i}",
                text=c,
                meta={
                    "ingested_by": user.username,
                    "ingested_at": datetime.utcnow().isoformat()
                },
                embedding=embs[i]
            )
            db.add(mc)
            count += 1
        db.commit()
        
        audit_record({
            "action": "memory_ingest_url",
            "url": url,
            "owner": user.username,
            "chunks": count
        })
        
        return {
            "ingested": count,
            "url": url,
            "message": f"Successfully ingested {count} chunks from URL"
        }
    finally:
        db.close()

@app.post("/api/ingest/search")
def ingest_search(payload: dict = Body(...), user = Depends(get_current_user)):
    check_rate_limit(user.id, "ingest_search")
    
    q = payload.get("q")
    if not q:
        raise HTTPException(400, "Query required")
    
    try:
        from duckduckgo_search import ddg
        results = ddg(q, max_results=6) or []
        urls = [r.get("href") for r in results if r.get("href")]
    except Exception as e:
        urls = []
        audit_record({"action": "search_error", "error": str(e), "query": q})
    
    # Background ingestion
    def worker(urls, query, username):
        for u in urls:
            try:
                r = httpx.get(u, timeout=15)
                if r.status_code == 200 and r.text:
                    text = r.text.strip()
                    
                    # Basic cleaning
                    import re
                    text = re.sub(r'<[^>]+>', '', text)
                    text = re.sub(r'\s+', ' ', text)
                    
                    if len(text) > 500:
                        chunks = [text[i:i+800] for i in range(0, len(text), 700)]
                        embs = embed_texts(chunks)
                        
                        db = SessionLocal()
                        try:
                            for i, c in enumerate(chunks):
                                mc = MemoryChunk(
                                    id=str(uuid.uuid4()),
                                    source=f"search:{query}",
                                    source_id=f"{u}#{i}",
                                    text=c,
                                    meta={
                                        "search_query": query,
                                        "ingested_by": username
                                    },
                                    embedding=embs[i]
                                )
                                db.add(mc)
                            db.commit()
                        finally:
                            db.close()
            except Exception:
                continue
    
    threading.Thread(target=worker, args=(urls, q, user.username), daemon=True).start()
    
    audit_record({
        "action": "ingest_search",
        "query": q,
        "owner": user.username,
        "found_urls": len(urls)
    })
    
    return {
        "found": len(urls),
        "query": q,
        "sample": urls[:3],
        "message": f"Found {len(urls)} URLs, ingesting in background"
    }

@app.post("/api/memory/query")
def memory_query(payload: dict = Body(...), user = Depends(get_current_user)):
    check_rate_limit(user.id, "memory_query")
    
    q = payload.get("q")
    k = int(payload.get("k", 6))
    
    if not q:
        raise HTTPException(400, "Query required")
    
    qvec = embed_texts([q])[0]
    db = SessionLocal()
    try:
        if USE_PG:
            sql = """
            SELECT id, source, text, meta, embedding <-> :qvec AS distance 
            FROM memory_chunks 
            ORDER BY embedding <-> :qvec 
            LIMIT :k
            """
            rows = db.execute(sql, {"qvec": qvec, "k": k}).fetchall()
            out = [
                {
                    "id": str(r[0]),
                    "source": r[1],
                    "text": r[2],
                    "meta": r[3],
                    "distance": float(r[4])
                } for r in rows
            ]
        else:
            rows = db.query(MemoryChunk).all()
            
            def dot(a, b):
                return sum(x * y for x, y in zip(a, b))
            def norm(a):
                return sum(x * x for x in a) ** 0.5
            
            scored = []
            for r in rows:
                emb = r.embedding or []
                if not emb:
                    continue
                sim = dot(qvec, emb) / (norm(qvec) * norm(emb) + 1e-9)
                scored.append((sim, r))
            
            scored.sort(reverse=True, key=lambda x: x[0])
            out = [
                {
                    "id": r.id,
                    "source": r.source,
                    "text": r.text,
                    "meta": r.meta,
                    "similarity": sim
                } for sim, r in scored[:k]
            ]
        
        return {
            "results": out,
            "query": q,
            "count": len(out)
        }
    finally:
        db.close()

# ==================== ADMIN & CREATOR ENDPOINTS ====================
@app.post("/api/admin/set_creator_mode")
def set_creator_mode(payload: dict = Body(...), user = Depends(api_key_auth)):
    """HOW CREATOR API AND OVERRIDE TOKENS WORK:
    1. Can be called with X-API-Key header (creator API key or user API key)
    2. If using override token, it must match OVERRIDE_TOKEN env var
    3. Creator mode gives elevated privileges
    """
    mode = payload.get("mode")
    provided_token = payload.get("override_token")
    
    if mode == "enable":
        # If user is not admin, require override token
        if not user.is_admin:
            if not OVERRIDE_TOKEN:
                raise HTTPException(500, "Server override token not configured")
            if not provided_token or provided_token != OVERRIDE_TOKEN:
                raise HTTPException(403, "Override token required or invalid")
        
        commander.creator_mode = True
        audit_record({
            "action": "set_creator_mode",
            "result": "enabled",
            "by": user.username,
            "used_override": not user.is_admin
        })
        return {
            "status": "creator_mode_enabled",
            "message": "Creator mode enabled",
            "used_override": not user.is_admin
        }
    
    elif mode == "disable":
        # Disabling only requires API key auth (already enforced by decorator)
        commander.creator_mode = False
        audit_record({
            "action": "set_creator_mode",
            "result": "disabled",
            "by": user.username
        })
        return {
            "status": "creator_mode_disabled",
            "message": "Creator mode disabled"
        }
    
    else:
        raise HTTPException(400, "Invalid mode. Use 'enable' or 'disable'")

@app.post("/api/admin/execute_command")
def execute_command(payload: dict = Body(...), user = Depends(api_key_auth)):
    """Execute a command with creator privileges"""
    command_text = payload.get("command", "")
    provided_override = payload.get("override_token")
    
    # Check if command is high risk
    high_risk = is_high_risk_command(command_text)
    
    # If high risk and not already in creator mode, require override
    if high_risk and not commander.creator_mode:
        if not OVERRIDE_TOKEN:
            audit_record({
                "action": "execute_command",
                "command": command_text,
                "result": "blocked_no_server_override"
            })
            raise HTTPException(403, "High-risk action blocked: server override not configured")
        
        if not provided_override or provided_override != OVERRIDE_TOKEN:
            audit_record({
                "action": "execute_command",
                "command": command_text,
                "result": "blocked_bad_token"
            })
            raise HTTPException(403, "High-risk action blocked: invalid override token")
        
        # Valid override token provided - enable creator mode for this session
        commander.creator_mode = True
    
    try:
        res = commander.perform_command_text(command_text, user)
        audit_record({
            "action": "execute_command",
            "command": command_text,
            "result": "success",
            "output": str(res)[:200],
            "high_risk": high_risk,
            "used_override": high_risk and provided_override == OVERRIDE_TOKEN
        })
        
        return {
            "status": "success",
            "result": res,
            "high_risk": high_risk,
            "creator_mode": commander.creator_mode
        }
        
    except ValueError as e:
        audit_record({
            "action": "execute_command",
            "command": command_text,
            "result": "bad_command",
            "error": str(e)
        })
        raise HTTPException(400, str(e))
    except Exception as e:
        audit_record({
            "action": "execute_command",
            "command": command_text,
            "result": "error",
            "error": str(e)
        })
        raise HTTPException(500, f"Command execution failed: {str(e)}")

# ==================== KEEP-ALIVE ENDPOINTS ====================
@app.get("/api/admin/keep-alive/status")
def keep_alive_status(user = Depends(get_current_user)):
    if not user.is_admin:
        raise HTTPException(403, "Admin only")
    return keep_alive.get_status()

@app.post("/api/admin/keep-alive/start")
def start_keep_alive(user = Depends(get_current_user)):
    if not user.is_admin:
        raise HTTPException(403, "Admin only")
    return keep_alive.start()

@app.post("/api/admin/keep-alive/stop")
def stop_keep_alive(user = Depends(get_current_user)):
    if not user.is_admin:
        raise HTTPException(403, "Admin only")
    return keep_alive.stop()

# ==================== AUDIT ENDPOINTS ====================
@app.get("/api/audit")
def get_audit_endpoint(
    limit: int = 100,
    user = Depends(get_current_user)
):
    if not user.is_admin:
        raise HTTPException(403, "Admin only")
    
    return {"audit": get_audit(limit)}

# ==================== SANDBOX RUNNER ENDPOINTS ====================
@app.post("/api/sandbox/run")
async def sandbox_run(payload: dict = Body(...), user = Depends(get_current_user)):
    """Direct sandbox execution endpoint"""
    check_rate_limit(user.id, "sandbox_run")
    
    code = payload.get("code", "")
    if not code:
        raise HTTPException(400, "Code is required")
    
    code_id = str(uuid.uuid4())
    result = await commander.sandbox.run_code(code_id, code, {"executed_by": user.username})
    
    audit_record({
        "action": "sandbox_run",
        "code_id": code_id,
        "owner": user.username,
        "result_preview": str(result)[:200]
    })
    
    return result

# ==================== HOW TO USE OVERRIDE TOKENS ====================
"""
OVERRIDE TOKEN USAGE EXAMPLES:

1. Enable Creator Mode (if not admin):
POST /api/admin/set_creator_mode
Headers: X-API-Key: your-api-key
Body: {
  "mode": "enable",
  "override_token": "your-server-override-token"
}

2. Approve Code (if not admin):
POST /api/code/approve/{code_id}
Headers: Authorization: Bearer {token} OR X-API-Key: {api-key}
Body: {
  "override_token": "your-server-override-token"
}

3. Deploy Code (if not admin):
POST /api/code/deploy/{code_id}
Headers: Authorization: Bearer {token} OR X-API-Key: {api-key}
Body: {
  "override_token": "your-server-override-token"
}

4. Execute High-Risk Command:
POST /api/admin/execute_command
Headers: X-API-Key: your-api-key
Body: {
  "command": "delete_bot id=123",
  "override_token": "your-server-override-token"
}
"""

# ==================== HOW TO USE CREATOR API ====================
"""
CREATOR API USAGE:

1. With X-API-Key header (from environment):
Headers: X-API-Key: CREATOR_API_KEY_VALUE

2. With JWT token (from login):
Headers: Authorization: Bearer {jwt_token}

3. Example API calls:
GET /api/bots/all - List all bots (admin only)
POST /api/admin/execute_command - Execute admin commands
POST /api/admin/set_creator_mode - Enable/disable creator mode
"""

# ==================== STANDALONE SANDBOX RUNNER ====================
"""
To run a separate sandbox runner service:

1. Create sandbox_runner.py:
"""
sandbox_runner_code = '''
import os
import tempfile
import subprocess
import json
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Sandbox Runner")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

SAFE_MODULES = ["math", "json", "datetime", "random", "string", "collections", "itertools", "typing"]

@app.post("/run_code")
async def run_code(payload: dict):
    code = payload.get("code", "")
    code_id = payload.get("code_id", str(uuid.uuid4()))
    
    if not code:
        raise HTTPException(400, "No code provided")
    
    # Create temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        # Add safety wrapper
        safe_code = f"""
import sys
import json

# Restrict imports
original_import = __builtins__.__import__
def safe_import(name, *args, **kwargs):
    if name in {SAFE_MODULES}:
        return original_import(name, *args, **kwargs)
    raise ImportError(f"Module {{name}} is not allowed")

__builtins__.__import__ = safe_import

# Execute user code
try:
    {code}
    result = {{"status": "executed", "output": "Code executed"}}
except Exception as e:
    result = {{"status": "error", "error": str(e)}}

print(json.dumps(result))
"""
        f.write(safe_code)
        f.flush()
        temp_path = f.name
    
    try:
        # Run in subprocess with timeout
        result = subprocess.run(
            ["python", temp_path],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=tempfile.gettempdir()
        )
        
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        
        try:
            if stdout:
                output = json.loads(stdout)
            else:
                output = {"error": "No output", "stderr": stderr}
        except json.JSONDecodeError:
            output = {"stdout": stdout, "stderr": stderr}
        
        return {
            "code_id": code_id,
            "output": output,
            "returncode": result.returncode,
            "success": result.returncode == 0
        }
        
    except subprocess.TimeoutExpired:
        return {"code_id": code_id, "error": "Execution timeout (30s)"}
    except Exception as e:
        return {"code_id": code_id, "error": f"Sandbox error: {str(e)}"}
    finally:
        import os
        try:
            os.unlink(temp_path)
        except:
            pass

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 5000))
    uvicorn.run(app, host="0.0.0.0", port=port)
'''

# Save sandbox runner code to file
if not os.path.exists("sandbox_runner.py"):
    with open("sandbox_runner.py", "w") as f:
        f.write(sandbox_runner_code)

# ==================== EDITOR UI ====================
@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse("""
<!DOCTYPE html>
<html>
<head>
    <title>Commander System</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .container { max-width: 800px; margin: 0 auto; }
        .endpoint { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }
        code { background: #eee; padding: 2px 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 Commander System API</h1>
        <p>Complete bot management system with AI code generation, sandbox execution, and deployment.</p>
        
        <h2>Key Endpoints:</h2>
        
        <div class="endpoint">
            <h3>🔐 Authentication</h3>
            <code>POST /api/login</code> - Login with email/password<br>
            <code>POST /api/register</code> - Register new user<br>
            <code>POST /api/change_password</code> - Change password
        </div>
        
        <div class="endpoint">
            <h3>🤖 Bot Management</h3>
            <code>POST /api/bots</code> - Create bot<br>
            <code>GET /api/bots</code> - List your bots<br>
            <code>DELETE /api/bots/{id}</code> - Delete bot
        </div>
        
        <div class="endpoint">
            <h3>💻 Code Generation & Execution</h3>
            <code>POST /api/code/save</code> - Save code<br>
            <code>GET /api/code/list</code> - List saved codes<br>
            <code>POST /api/code/generate</code> - Generate code with AI<br>
            <code>POST /api/code/run/{id}</code> - Run code in sandbox<br>
            <code>POST /api/code/approve/{id}</code> - Approve code (needs override token if not admin)<br>
            <code>POST /api/code/deploy/{id}</code> - Deploy to Render (needs override token if not admin)
        </div>
        
        <div class="endpoint">
            <h3>🔧 Admin & Creator Tools</h3>
            <code>POST /api/admin/set_creator_mode</code> - Enable/disable creator mode<br>
            <code>POST /api/admin/execute_command</code> - Execute creator commands<br>
            <code>GET /api/audit</code> - View audit log (admin only)
        </div>
        
        <div class="endpoint">
            <h3>📁 File Upload</h3>
            <code>POST /api/upload/pdf</code> - Upload and process PDF<br>
            <code>POST /api/upload/text</code> - Upload text file
        </div>
        
        <h2>📚 Documentation</h2>
        <p>For detailed API documentation, use the API key authentication:</p>
        <ul>
            <li><strong>Creator API Key:</strong> Set as X-API-Key header for admin access</li>
            <li><strong>Override Token:</strong> Required for high-risk operations if not admin</li>
            <li><strong>JWT Token:</strong> From login, use as Authorization: Bearer {token}</li>
        </ul>
        
        <h2>⚙️ Setup Instructions</h2>
        <ol>
            <li>Set environment variables (SECRET_KEY, DATABASE_URL, etc.)</li>
            <li>Deploy sandbox runner separately or use internal</li>
            <li>Set OPENAI_API_KEY for AI features</li>
            <li>Set RENDER_DEPLOY_HOOK for auto-deployment</li>
        </ol>
        
        <p><a href="/editor">Go to Web Editor</a></p>
    </div>
</body>
</html>
""")

@app.get("/editor", response_class=HTMLResponse)
def editor():
    with open("editor.html", "r") as f:
        return HTMLResponse(f.read())

# Create editor.html if it doesn't exist
editor_html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Commander Editor</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .container { display: flex; gap: 20px; }
        .left-panel { flex: 1; }
        .right-panel { width: 300px; }
        textarea { width: 100%; height: 400px; font-family: monospace; }
        .button { padding: 10px; margin: 5px; background: #007bff; color: white; border: none; cursor: pointer; }
        .output { background: #f8f9fa; padding: 10px; margin-top: 10px; min-height: 100px; }
        .auth-section { background: #e9ecef; padding: 15px; margin-bottom: 20px; }
    </style>
</head>
<body>
    <h1>Commander Code Editor</h1>
    
    <div class="auth-section">
        <h3>Authentication</h3>
        <input id="email" placeholder="Email" value="ssemujjua3@gmail.com">
        <input id="password" type="password" placeholder="Password">
        <button class="button" onclick="login()">Login</button>
        <span id="auth-status"></span>
    </div>
    
    <div class="container">
        <div class="left-panel">
            <h3>Code Editor</h3>
            <textarea id="code">class GeneratedBot:
    def __init__(self, name, skills):
        self.name = name
        self.skills = skills
    
    async def execute(self, task):
        return {"ok": True, "result": f"Executed: {task}"}</textarea>
            
            <div>
                <input id="code-name" placeholder="Code Name">
                <button class="button" onclick="saveCode()">Save Code</button>
                <button class="button" onclick="listCodes()">List Codes</button>
                <button class="button" onclick="runCode()">Run in Sandbox</button>
                <button class="button" onclick="approveCode()">Approve</button>
                <button class="button" onclick="deployCode()">Deploy</button>
            </div>
            
            <div class="output" id="output"></div>
        </div>
        
        <div class="right-panel">
            <h3>Admin Tools</h3>
            <div>
                <input id="override-token" type="password" placeholder="Override Token">
                <button class="button" onclick="enableCreatorMode()">Enable Creator Mode</button>
            </div>
            
            <h3>Saved Codes</h3>
            <div id="code-list"></div>
            
            <h3>API Info</h3>
            <div id="api-info"></div>
        </div>
    </div>
    
    <script>
        let token = null;
        let apiKey = null;
        let selectedCodeId = null;
        
        function log(msg) {
            document.getElementById('output').innerHTML += `<div>${new Date().toLocaleTimeString()}: ${msg}</div>`;
        }
        
        async function login() {
            const email = document.getElementById('email').value;
            const password = document.getElementById('password').value;
            
            const response = await fetch('/api/login', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({email, password})
            });
            
            const data = await response.json();
            if (response.ok) {
                token = data.access_token;
                apiKey = data.api_key;
                document.getElementById('auth-status').textContent = 'Logged in';
                log('Login successful');
                
                // Display API info
                document.getElementById('api-info').innerHTML = `
                    <strong>API Key:</strong> ${apiKey}<br>
                    <strong>Token:</strong> ${token.substring(0, 20)}...
                `;
            } else {
                log('Login failed: ' + JSON.stringify(data));
            }
        }
        
        function getHeaders() {
            if (token) {
                return {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${token}`
                };
            }
            return {'Content-Type': 'application/json'};
        }
        
        async function saveCode() {
            const code = document.getElementById('code').value;
            const name = document.getElementById('code-name').value || 'unnamed';
            
            const response = await fetch('/api/code/save', {
                method: 'POST',
                headers: getHeaders(),
                body: JSON.stringify({code, name})
            });
            
            const data = await response.json();
            if (response.ok) {
                selectedCodeId = data.code_id;
                log(`Code saved: ${data.code_id}`);
                listCodes();
            } else {
                log('Save failed: ' + JSON.stringify(data));
            }
        }
        
        async function listCodes() {
            const response = await fetch('/api/code/list', {
                method: 'GET',
                headers: getHeaders()
            });
            
            const data = await response.json();
            if (response.ok) {
                const list = document.getElementById('code-list');
                list.innerHTML = '<h4>Your Codes:</h4>';
                data.codes.forEach(code => {
                    list.innerHTML += `
                        <div style="margin: 5px 0; padding: 5px; background: #f0f0f0;">
                            <strong>${code.name}</strong> ${code.approved ? '✅' : ''}
                            <button onclick="selectCode('${code.id}')">Select</button>
                        </div>
                    `;
                });
            }
        }
        
        function selectCode(codeId) {
            selectedCodeId = codeId;
            log(`Selected code: ${codeId}`);
            // Load code content
            fetch(`/api/code/${codeId}`, {headers: getHeaders()})
                .then(r => r.json())
                .then(data => {
                    if (data.code) {
                        document.getElementById('code').value = data.code;
                        document.getElementById('code-name').value = data.meta.name || '';
                    }
                });
        }
        
        async function runCode() {
            if (!selectedCodeId) {
                alert('Select a code first');
                return;
            }
            
            const response = await fetch(`/api/code/run/${selectedCodeId}`, {
                method: 'POST',
                headers: getHeaders()
            });
            
            const data = await response.json();
            log('Sandbox result: ' + JSON.stringify(data, null, 2));
        }
        
        async function approveCode() {
            if (!selectedCodeId) {
                alert('Select a code first');
                return;
            }
            
            const overrideToken = document.getElementById('override-token').value;
            
            const response = await fetch(`/api/code/approve/${selectedCodeId}`, {
                method: 'POST',
                headers: getHeaders(),
                body: JSON.stringify({override_token: overrideToken})
            });
            
            const data = await response.json();
            log('Approve result: ' + JSON.stringify(data, null, 2));
        }
        
        async function deployCode() {
            if (!selectedCodeId) {
                alert('Select a code first');
                return;
            }
            
            const overrideToken = document.getElementById('override-token').value;
            
            const response = await fetch(`/api/code/deploy/${selectedCodeId}`, {
                method: 'POST',
                headers: getHeaders(),
                body: JSON.stringify({override_token: overrideToken})
            });
            
            const data = await response.json();
            log('Deploy result: ' + JSON.stringify(data, null, 2));
        }
        
        async function enableCreatorMode() {
            const overrideToken = document.getElementById('override-token').value;
            
            const response = await fetch('/api/admin/set_creator_mode', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-API-Key': apiKey
                },
                body: JSON.stringify({
                    mode: 'enable',
                    override_token: overrideToken
                })
            });
            
            const data = await response.json();
            log('Creator mode: ' + JSON.stringify(data, null, 2));
        }
        
        // Initialize
        log('Ready. Please login.');
    </script>
</body>
</html>
"""

if not os.path.exists("editor.html"):
    with open("editor.html", "w") as f:
        f.write(editor_html_content)

# ==================== MAIN ENTRY ====================
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"🚀 Commander System starting on port {port}")
    print(f"📚 API Documentation: http://localhost:{port}")
    print(f"💻 Editor: http://localhost:{port}/editor")
    print(f"🔐 Creator Email: {CREATOR_EMAIL}")
    print(f"⚠️  Override Token required for non-admin users")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        log_level="info"
    )
