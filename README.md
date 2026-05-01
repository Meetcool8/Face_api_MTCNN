# WorkRoomFace API

Production-oriented FastAPI backend for face registration and verification on a Windows LAN server with SQL Server.

## Setup

1. Create or activate the project virtual environment.
2. Install pinned dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill in SQL Server plus API-key values.
4. Rotate the old exposed SQL Server password and use a least-privilege SQL user, not `sa`.
5. Run `schema/001_production_hardening.sql` against the target database.

## Run

```powershell
.\.venv\Scripts\python.exe demo.py
```

The app reads `APP_HOST`, `APP_PORT`, and `APP_RELOAD` from `.env`. Production should keep `APP_RELOAD=false`.

## Security

Client endpoints require:

```text
X-API-Key: <WORKROOMFACE_API_KEY>
```

Admin endpoints require:

```text
X-Admin-API-Key: <WORKROOMFACE_ADMIN_API_KEY>
```

Admin-only endpoints include user listing, image reads, stats, and delete/clear operations.

## Health

- `GET /health/live` confirms the process is alive.
- `GET /health/ready` confirms config, SQL Server, schema, and model readiness.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
