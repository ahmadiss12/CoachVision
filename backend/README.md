# CoachVision Backend

FastAPI backend for auth, user profiles, workout sessions, realtime coaching, post-session feedback, fatigue prediction, and gamification.

## Prerequisites

- Python 3.11+
- PostgreSQL 15+ or Docker Desktop

## Start PostgreSQL With Docker

```powershell
docker run --name coachvision-postgres `
  -e POSTGRES_PASSWORD=postgres `
  -e POSTGRES_USER=postgres `
  -e POSTGRES_DB=coachvision `
  -p 5432:5432 `
  -d postgres:16
```

If the container already exists:

```powershell
docker start coachvision-postgres
```

## Configure And Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn coachvision.main:app --reload --host 0.0.0.0 --port 8001
```

Open:

- Swagger UI: `http://127.0.0.1:8001/docs`
- OpenAPI JSON: `http://127.0.0.1:8001/v1/openapi.json`
- Health: `http://127.0.0.1:8001/v1/health`

## Smoke Test

Run in a second terminal while the backend is running:

```powershell
python scripts\smoke_auth.py --base-url http://127.0.0.1:8001 --email test@example.com --password test1234 --display-name "Test User"
```

Expected output ends with `Smoke test passed`.

## Password Reset Emails

`Forgot password?` in the app emails a 6-digit code (valid 15 minutes, 5 tries,
at most 3 codes per hour).

- Locally the default `EMAIL_PROVIDER=console` prints the email, code included,
  in the backend window. Nothing is sent.
- On a deployed server `console` counts as not configured, and the app is told
  to contact support instead. To send real emails, set these environment variables:

| Variable | Value |
|---|---|
| `EMAIL_PROVIDER` | `resend` or `brevo` |
| `EMAIL_FROM` | Sender, e.g. `CoachVision <noreply@your-domain.com>` |
| `RESEND_API_KEY` or `BREVO_API_KEY` | The provider's API key |

Both providers are called over HTTPS, which also works where outgoing SMTP is blocked.

## Notes

- Startup creates missing tables and seeds the supported exercises.
- Swagger `Authorize` uses `username = email` and `password = password`.
- The optional server-side pose model path is `coachvision/ai/pose_landmarker.task`. The mobile app sends client-side landmarks, so this file is not required for normal mobile live workouts.
- Squat repetitions are counted by the temporal finite-state counter, while live squat-form feedback is classified by `coachvision/ai/models/squat_xgboost.json`. Retrain it with `python scripts/train_squat_xgboost.py --dataset <squat_features_augmented.csv>`.
