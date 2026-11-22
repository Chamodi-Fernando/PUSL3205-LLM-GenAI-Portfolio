"""Part D tools: check the schedule and create events in Google Calendar.

Google Calendar holds private data, so an API key alone is not enough: the program has to
sign in as the user with OAuth. One-time setup (see the README):
  credentials.json : the OAuth "Desktop app" client downloaded from Google Cloud Console
  token.json       : created on the first run after signing in through the browser
Both files are kept in the Lab-06-AI-Agents folder and are gitignored.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

import config

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]   # read and write events only
CREDENTIALS_FILE = config.BASE_DIR / "credentials.json"
TOKEN_FILE = config.BASE_DIR / "token.json"
TZ = ZoneInfo(config.TIMEZONE)

_service = None


def get_service():
    """Sign in with OAuth (browser on the first run, then token.json) and return the Calendar API client."""
    global _service
    if _service is not None:
        return _service

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())                       # renew silently
        else:
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(f"{CREDENTIALS_FILE} not found. Follow the Google Cloud setup steps.")
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES)
            creds = flow.run_local_server(port=0)          # opens the browser to sign in
        TOKEN_FILE.write_text(creds.to_json())
    _service = build("calendar", "v3", credentials=creds)
    return _service


def list_events(day: datetime) -> list[dict]:
    """All events on one day (local time), in start-time order."""
    start = datetime(day.year, day.month, day.day, tzinfo=TZ)
    end = start + timedelta(days=1)
    result = get_service().events().list(
        calendarId=config.CALENDAR_ID, timeMin=start.isoformat(), timeMax=end.isoformat(),
        singleEvents=True, orderBy="startTime").execute()
    return result.get("items", [])


def format_event(e: dict) -> str:
    start, end = e["start"], e["end"]
    if "dateTime" in start:
        s = datetime.fromisoformat(start["dateTime"]).astimezone(TZ).strftime("%H:%M")
        f = datetime.fromisoformat(end["dateTime"]).astimezone(TZ).strftime("%H:%M")
        when = f"{s}-{f}"
    else:
        when = "all day"
    return f"- {when}  {e.get('summary', '(no title)')}"


@tool(parse_docstring=True)
def get_calendar_events(date: str = "") -> str:
    """Check the user's Google Calendar schedule for one day. Use this for questions like "What is on my schedule today?" or "Am I free tomorrow?".

    Args:
        date: The day to check in YYYY-MM-DD format. Leave empty for today.
    """
    try:
        day = datetime.strptime(date.strip(), "%Y-%m-%d") if date.strip() else datetime.now(TZ)
    except ValueError:
        return f"Error: '{date}' is not a date in YYYY-MM-DD format."
    events = list_events(day)
    label = day.strftime("%A %d %B %Y")
    if not events:
        return f"There are no events on {label}."
    return f"Events on {label}:\n" + "\n".join(format_event(e) for e in events)


@tool(parse_docstring=True)
def create_calendar_event(title: str, date: str, start_time: str, duration_minutes: int = 60,
                          description: str = "") -> str:
    """Create a new event in the user's Google Calendar. The user is asked to approve it before it is created.

    Args:
        title: Short name of the event, for example "Group project meeting".
        date: Day of the event in YYYY-MM-DD format.
        start_time: Start time in 24-hour HH:MM format, for example "15:00" for 3 pm.
        duration_minutes: Length of the event in minutes. Default 60.
        description: Optional notes for the event.
    """
    try:
        start = datetime.strptime(f"{date.strip()} {start_time.strip()}", "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    except ValueError:
        return "Error: date must be YYYY-MM-DD and start_time must be HH:MM (24-hour)."
    end = start + timedelta(minutes=int(duration_minutes))
    body = {
        "summary": title,
        "description": description,
        "start": {"dateTime": start.isoformat(), "timeZone": config.TIMEZONE},
        "end": {"dateTime": end.isoformat(), "timeZone": config.TIMEZONE},
    }
    event = get_service().events().insert(calendarId=config.CALENDAR_ID, body=body).execute()
    return (f"Created '{title}' on {start:%A %d %B %Y} from {start:%H:%M} to {end:%H:%M}. "
            f"Link: {event.get('htmlLink', '')}")


def ask_approval(tool_name: str, args: dict) -> bool:
    """Human approval step: only create_calendar_event needs a yes from the user."""
    if tool_name != "create_calendar_event":
        return True
    print("\n  The agent wants to create this calendar event:")
    for key in ("title", "date", "start_time", "duration_minutes", "description"):
        if args.get(key) not in (None, ""):
            print(f"    {key}: {args[key]}")
    return input("  Create it? (y/n): ").strip().lower() in {"y", "yes"}


CALENDAR_TOOLS = [get_calendar_events, create_calendar_event]
