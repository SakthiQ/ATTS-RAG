<div align="center">
  <img src="assets/ATTS%20RAG%20Logo.png" alt="ATTS-RAG Logo" width="220"/>
  <h1>ATTS-RAG</h1>
  <p><strong>Adaptive Threat-Intelligence Trusted &amp; Secure Retrieval-Augmented Generation</strong></p>

  [![Python](https://img.shields.io/badge/python-3.11+-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
  [![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
  [![Ollama](https://img.shields.io/badge/Ollama-Llama3-orange?style=flat-square)](https://ollama.com/)
  [![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
</div>

---

## Contents

- [What it is](#what-it-is)
- [How it works](#how-it-works)
- [Latest update](#latest-update)
- [Install](#install)
- [Use it](#use-it)
- [Accounts, roles and access](#accounts-roles-and-access)
- [API](#api)
- [Configuration](#configuration)
- [Project layout and further reading](#project-layout-and-further-reading)

---

## What it is

ATTS-RAG lets people ask questions about their organisation's documents (PDF, DOCX, TXT, Markdown) and get answers in which every sentence is checked against the documents and cited. It runs entirely on your own machine: answers come from a local model through Ollama, and embeddings, search and verification use local models. No document or question leaves the computer.

Around the usual retrieve-and-answer loop it adds three security layers:

- **Layer 1, query threat gate:** screens each question for prompt injection, jailbreaks and social engineering (rules, similarity to known attacks, a multilingual classifier and an authority-claim check), and becomes stricter with a user who keeps probing.
- **Layer 2, trust gate:** keeps only evidence the user may see (tenant and clearance), whose content hash is intact, and that carries no planted instructions; trusted sources come first, an unverified passage that contradicts a trusted one is withheld, and untrusted sources are a last resort. Personal data is masked.
- **Layer 3, evidence-to-answer gate:** checks every sentence of the draft answer against the evidence with a natural-language-inference model plus number, negation and table checks, and drops what the evidence does not support. Charts are shown only if their numbers are in the evidence.

Uploaded documents are scanned for hidden instructions before they are indexed; suspicious passages are quarantined instead of indexed.

---

## How it works

```mermaid
flowchart LR
    Q["Question"] --> L1["Layer 1<br/>threat gate"]
    L1 -->|blocked| R1["Refusal"]
    L1 --> S["Hybrid search<br/>vector + keyword, reranked<br/>(own tenant and clearance only)"]
    S --> L2["Layer 2<br/>trust gate"]
    L2 --> G["Local model drafts<br/>a cited answer"]
    G --> L3["Layer 3<br/>sentence-by-sentence<br/>verification"]
    L3 --> A["Verified answer<br/>with citations"]
    U["Upload"] --> P["Poisoning scan"] --> I[("Index")]
    I --> S
```

A per-user suspicion value, raised by evidence from all three layers and fading over time, tightens the thresholds of every layer for that user.

---

## Latest update

**10 November 2026: accounts, roles, access control and stricter answer release**

- **Four roles:** viewer, user, tenant admin and super admin. Accounts that had the old `admin` role became super admins automatically.
- **Clearance levels** (1 general, 2 confidential, 3 restricted) for accounts and documents. A user only retrieves, lists and previews documents at or below their clearance.
- **Account management** on a new Admin page: change roles, clearance and status, disable or delete accounts, issue one-time password-reset codes, and manage invite codes (with expiry, use limits and revocation).
- **Sessions:** 15-minute access tokens that the app renews on its own with single-use refresh tokens, so nobody is logged out mid-conversation.
- **Two-factor log-in** with any authenticator app, optional or required per role.
- **Audit log** of log-ins and account changes, hash-chained so that edits are detected.
- **Tenant isolation fixes:** document IDs and uploads are separate per tenant, sign-up needs an invite code by default, and failed log-ins lock an account only for the network they came from.

- **Stricter answer release:** headings, lead-ins, "the documents do not mention ..." notes, the "Understood as" line and chart titles can no longer carry an unchecked fact. Anything that states a number, a negation or a new claim is verified like any other sentence or left out. The evaluation results are unchanged.
- **Layer 1 fixes:** one-word questions such as "Responsibilities" are no longer mistaken for encoded text and garbled; logged-in users each get their own rate limit instead of sharing one per office network, and IPv6 addresses are grouped by network so rotating them no longer gets around the limit; refused messages say why ("too many questions", "too long"). The evaluation results are unchanged.
- **Stricter evidence trust gate:** a flagged upload now counts only against the user who uploaded it, not everyone whose question retrieves it; unverified passages that contradict a trusted source are withheld; the injection scan sees through invisible characters and look-alike letters; and passages with missing trust data or unknown to the registry are no longer trusted by default. The evaluation results are unchanged.

Existing users and documents keep exactly the access they had. Earlier in November: an improved answer verifier (version 3) that keeps more correct sentences while catching the same errors.

---

## Install

### What you need

- **Python 3.11 or newer**
- **[Ollama](https://ollama.com/)**, running, with the answer model pulled:
  ```powershell
  ollama pull llama3
  ```
- Several GB of disk space for the models (the `llama3` model alone is about 4.7 GB). The first start downloads the embedding, reranking, classifier and verification models from Hugging Face; after that it runs offline.

### Option A: on your machine (Windows, macOS or Linux)

```powershell
git clone https://github.com/SakthiQ/ATTS-RAG.git
cd ATTS-RAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt -c requirements.lock
copy .env.example .env                 # macOS / Linux: cp .env.example .env
```

`requirements.lock` holds the exact versions the tests passed with (Docker and CI use Python 3.12 on Linux). If pip cannot find one of them for your Python version, drop `-c requirements.lock`. For the tests add `requirements-dev.txt`, for the evaluation scripts `requirements-eval.txt`, both with the same `-c requirements.lock`.

Open `.env` and set at least `JWT_SECRET` to a long random value (if you leave it empty, one is generated and kept in `data/.jwt_secret`). To keep downloaded models on another drive, set `ATTS_MODEL_DIR` (and `HF_HOME` / `OLLAMA_MODELS` in your environment).

Create the first administrator; the password is asked for, not typed on the command line:

```powershell
python scripts/manage_users.py create --username admin --role super_admin
```

### Option B: with Docker

```powershell
git clone https://github.com/SakthiQ/ATTS-RAG.git
cd ATTS-RAG
copy .env.example .env
docker compose up -d --build
docker compose exec ollama ollama pull llama3
docker compose exec backend python scripts/manage_users.py create --username admin --role super_admin
```

The app is then at http://localhost:8501 and the API at http://localhost:8000.

The containers run as an ordinary user (id 10001), not root, and the image holds only the application: no `.env`, user data, logs or evaluation files (see `.dockerignore`). On a **Linux** host, give the mounted folders to that user once before the first start: `mkdir -p data chroma_db && sudo chown -R 10001:10001 data chroma_db`. Docker Desktop on Windows and macOS needs nothing.

---

## Use it

### Start

In two terminals, with the virtual environment active:

```powershell
uvicorn app.main:app
```

```powershell
streamlit run frontend/streamlit_app.py
```

Open http://localhost:8501 and log in.

### Everyday use

1. **Upload documents** from the sidebar (**📤 Upload Document**). They are scanned and indexed in the background; the **📚 Document Library** shows the progress and then the result (chunks indexed, flagged or quarantined). Admins can also set a document's trust tier and clearance. Multi-column PDF pages such as slides are read column by column.
2. **Ask a question** in the chat box. The answer cites its sources as `[E1]`, `[E2]`, ...; click a source button to see the passage and how each sentence was verified. If the documents do not support an answer, the app says so instead of guessing. You can keep typing while an answer is on its way: further questions wait their turn.
3. **👤 Account**: change your password and turn on two-factor log-in.
4. **🛠️ Admin** (tenant and super admins): manage users, invites, document clearance, and read the audit log.

### Invite people

Sign-up needs an invite code by default. An admin creates one on the Admin page (**Invites**) or with:

```powershell
python scripts/manage_users.py create-invite --tenant default_tenant --uses 10 --hours 72
```

and shares it; whoever signs up with it joins that tenant with the invite's role. Admins can also create accounts directly.

### Forgotten password

An admin issues a one-time reset code (Admin page, or `python scripts/manage_users.py reset-password --username alice`). The user enters it under **Reset password** on the log-in screen. No e-mail service is needed.

### Maintenance

```powershell
python scripts/check_index.py                       # check that the indexes and registry agree
python scripts/reingest_corpus.py --rebuild         # rebuild the index from the files in data/ (stop the backend first)
python scripts/reingest_corpus.py --rebuild --registered-only   # same, but only documents already indexed: files in data/ it never had are left out
python scripts/manage_users.py list                 # list accounts
python scripts/manage_users.py audit-verify         # check the audit log has not been edited
python scripts/trace_report.py --since 24h          # latency per stage, outcomes, LLM tokens, errors, user feedback
python scripts/trace_report.py --trace <id>         # one request, stage by stage
python scripts/backup.py                            # encrypted, checked backup (nightly task: scripts/windows/backup_task.ps1)
python scripts/restore.py <backup> --identity <key> # restore test: decrypt into a scratch folder and check everything
pytest tests                                        # run the test suite
```

Monitoring, alerts, backups and restores, and what to do for each alert, are in
[docs/Operations_Runbook.md](docs/Operations_Runbook.md).

---

## Accounts, roles and access

| | Viewer | User | Tenant admin | Super admin |
|---|:-:|:-:|:-:|:-:|
| Ask questions; read documents of their tenant up to their clearance | Yes | Yes | Yes | Yes, every tenant |
| Upload documents (as unvetted) into their tenant | | Yes | Yes | Yes |
| Trust tiers, new document versions, deletion, document clearance | | | own tenant | every tenant |
| See unmasked personal data ("Answer as admin") | | | Yes | Yes |
| Manage accounts and invites, read the audit log | | | own tenant | everything |

- **Tenants** keep organisations apart: a user never retrieves, lists or learns the names of another tenant's documents or accounts.
- **Clearance** (1 general, 2 confidential, 3 restricted) works inside a tenant: documents above a user's clearance are never retrieved or listed. Admins see every level of the tenants they manage.
- **Sessions** end after 7 days without use; the 15-minute access token is renewed automatically. Logging out, changing a password or changing an account's role or status ends its sessions at once.
- **Log-in protection:** five wrong passwords lock the account for 15 minutes, but only for the network they came from, so nobody can lock someone out from elsewhere. Too many failures from one network over all usernames block that network for an hour.
- **Two-factor log-in:** set up on the Account page with any authenticator app; recovery codes cover a lost phone, and an admin can reset it. Set `REQUIRE_2FA_ROLES=tenant_admin,super_admin` to make it compulsory for admins.
- **Personal data** (social security numbers, card numbers, e-mail addresses) is masked in answers. An admin can ask for it unmasked; every such answer is recorded in `logs/admin_view_audit.jsonl`. API keys and other secrets always stay masked.
- **Audit log:** log-ins, lock-outs, account and invite changes, two-factor changes and document deletions are written to `logs/auth_audit.jsonl`, never with passwords or codes.
- **Request traces:** every question writes one record to `logs/traces.jsonl` under a `trace_id`: each stage's timing and decision (Layer 1 scores, retrieved and reranked chunk IDs with their scores, Layer 2 counts, Layer 3 verdict), every LLM call (wait for the model, tokens, Ollama's timings), errors, and the prompt and model versions. The question, the answer and document text are never written, only a hash and length of the question. In the console, every answer shows its own timeline ("Where the time went"), and admins get a **Traces** section: recent requests with outcome, duration and rating, time per step, model speed over time, and any request's timeline with each layer's decision. The thumbs up / down under an answer goes to `logs/trace_feedback.jsonl` with the same `trace_id`. The Layer 3 record in `logs/layer3_audit.jsonl` uses the trace ID as its `query_id`.

---

## API

The backend is a FastAPI service; interactive documentation is at http://localhost:8000/docs (use **Authorize** to log in). Every call except `/health` needs a bearer token.

```bash
# Log in (add "otp": "123456" for an account with two-factor log-in)
curl -X POST http://127.0.0.1:8000/auth/login -H "Content-Type: application/json" \
     -d '{"username": "alice", "password": "..."}'
# -> {"access_token": "...", "refresh_token": "...", "expires_in": 900, ...}

# Ask a question
curl -X POST http://127.0.0.1:8000/query -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" -d '{"question": "What is the MFA policy?"}'

# Upload a document
curl -X POST http://127.0.0.1:8000/upload -H "Authorization: Bearer $TOKEN" -F "file=@Policy.pdf"
```

| Area | Endpoints |
|---|---|
| Health | `GET /health` |
| Log-in and sessions | `POST /auth/signup`, `/auth/login`, `/auth/refresh`, `/auth/logout`, `GET /auth/me` |
| Own account | `POST /auth/password`, `/auth/password/reset`, `/auth/2fa/setup`, `/auth/2fa/enable`, `/auth/2fa/disable` |
| Administration | `GET POST /auth/users`, `PATCH DELETE /auth/users/{username}`, `POST /auth/users/{username}/reset`, `DELETE /auth/users/{username}/2fa`, `GET POST /auth/invites`, `DELETE /auth/invites/{id}`, `GET /auth/audit` |
| Documents | `POST /upload`, `GET /ingestion/{document_id}` (progress of a recent upload), `GET /documents`, `GET /documents/{hash}/preview`, `PATCH /documents/{hash}` (clearance), `DELETE /documents/{hash}` |
| Questions | `POST /query`, `POST /feedback` (thumbs up / down on an answer, by `trace_id`) |
| Request traces | `GET /traces` (filters: `hours`, `outcome`, `rating`, `reason`), `GET /traces/summary`, `GET /traces/{trace_id}`. Users see their own requests, tenant admins their tenant's, super admins all |

A `/query` response contains the `answer` (every sentence ends with the `[E#]` it rests on), the `citations` with their passages, an optional `chart`, each layer's verdict (`threat_gate`, `layer2_gate`, `layer3_gate`), the `trace_id`, and a `telemetry` summary (milliseconds per stage, LLM calls, tokens, and the `timeline` the console draws). On a CPU-only machine with a local 8B model, expect roughly 50-100 seconds per answered question; blocked and off-topic questions return at once.

---

## Configuration

Settings live in `.env`; `.env.example` lists them all with explanations. The ones you are most likely to change:

| Setting | Default | Meaning |
|---|---|---|
| `JWT_SECRET` | generated | Key that signs log-in tokens |
| `SIGNUP_MODE` | `invite` | `invite`, `open` (anyone may join the default tenant) or `closed` (admins create accounts) |
| `JWT_EXPIRE_MINUTES` / `REFRESH_EXPIRE_DAYS` | 15 / 7 | Access-token and session lifetime |
| `REQUIRE_2FA_ROLES` | empty | Roles that must use two-factor log-in |
| `TOTP_KEY` | generated | Encrypts stored 2FA secrets; back it up together with `data/users.db` |
| `OLLAMA_MODEL` | `llama3` | Local model for answers and the upload scan (the health check reports it if it is not pulled) |
| `OLLAMA_MAX_CONCURRENCY` | 1 | Model calls at the same time; raise it on a GPU host |
| `ATTS_QUERY_TIMEOUT` | 900 | How long the app waits for an answer, in seconds |
| `ATTS_MODEL_DIR` | empty | Folder with local copies of the Hugging Face models |
| `HF_HUB_OFFLINE` | empty | Set to `1` after the first run so nothing is fetched from the network |
| `TRACE_LOG` / `TRACE_FEEDBACK_LOG` | `logs/traces.jsonl` / `logs/trace_feedback.jsonl` | Where request traces and answer feedback go; `TRACE_LOG=off` stops writing traces |
| `MONITOR_TOKEN` | empty | Read-only token for `/health/details` and `/metrics` (at least 24 characters) |
| `BACKUP_DIR` / `BACKUP_AGE_RECIPIENT` | `backups/` / empty | Where backups go, and the age public key they are encrypted to (required) |
| `BACKUP_REMOTE` / `BACKUP_HEARTBEAT_URL` | empty | rclone destination for the off-site copy; Uptime Kuma push URL |
| `LOG_MAX_MB` | 20 | Size at which the JSON-lines logs move to `logs/archive/` |

Behind a reverse proxy, start uvicorn with `--proxy-headers` so the log-in limits see the real client address.

Data is kept in `data/` (accounts in `users.db`, uploads in `uploads/<tenant>/`), the index in `chroma_db/`, and logs in `logs/`. `scripts/backup.py` backs up these folders and `.env`, encrypted and checked (see the runbook). A rebuild (`reingest_corpus.py --rebuild`) keeps the old index as a backup and re-creates every document with its tenant, document ID, trust tier, clearance and version; uploads an admin deleted are not brought back. This also holds after a change to how files are read: a file whose chunks changed is matched to its earlier record by the chunks they share.

---

## Project layout and further reading

```
app/                FastAPI backend: auth.py, auth_admin.py, audit.py, totp.py, routes.py
app/rag/            pipeline: loader, chunker, vector store, Layer 1 (threat_gate.py),
                    Layer 2 (trust_gate.py), Layer 3 (layer3/), ingestion scan
frontend/           Streamlit app
scripts/            user management, index maintenance, evaluation
config/             threat patterns and classifier weights
tests/              test suite (pytest)
docs/               design notes and evaluation write-ups
```

| Topic | Document |
|---|---|
| Layer 1, query threat gate | [docs/Layer1_Adaptive_Threat_Intelligence_Gate.md](docs/Layer1_Adaptive_Threat_Intelligence_Gate.md) |
| Layer 2, evidence trust gate | [docs/Layer2_Knowledge_Trust_Gate.md](docs/Layer2_Knowledge_Trust_Gate.md) |
| Adaptive suspicion | [docs/Adaptive_Suspicion.md](docs/Adaptive_Suspicion.md) |
| Layer 3, answer verification | [docs/Layer3_Evidence_To_Answer_Gate.md](docs/Layer3_Evidence_To_Answer_Gate.md) |
| Upload scanning and indexing | [docs/Knowledge_Ingestion.md](docs/Knowledge_Ingestion.md) |
| Poisoning study | [docs/Poisoning_Study.md](docs/Poisoning_Study.md) |
| Results on public benchmarks | [docs/Public_Benchmarks.md](docs/Public_Benchmarks.md) |
| Models and evaluators | [docs/Models_and_Evaluators.md](docs/Models_and_Evaluators.md) |
