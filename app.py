"""
Gmail AI Agent - app.py
=======================
This is the main backend file.
It connects Gmail API + Gemini AI together.

HOW IT WORKS:
1. User types a message in the chat UI
2. Gemini AI reads the message and decides what to do
3. It calls the right Gmail function (read/send/reply/label)
4. Returns the result back to the chat
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import os
import json
import google.generativeai as genai

# Gmail API imports
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
import base64
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import pickle

load_dotenv()

app = Flask(__name__, static_folder="frontend")
CORS(app)

# ── Setup Gemini AI ──
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

# ── Gmail API Scopes (what permissions we need) ──
# These tell Google what our app is allowed to do
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",    # Read emails
    "https://www.googleapis.com/auth/gmail.send",        # Send emails
    "https://www.googleapis.com/auth/gmail.modify",      # Label/organize emails
]

# ─────────────────────────────────────────────────
# GMAIL CONNECTION
# This function connects to Gmail using saved login
# ─────────────────────────────────────────────────
def get_gmail_service():
    """
    Connects to Gmail API.
    First time: opens browser to ask for permission.
    After that: uses saved token.pkl file automatically.
    """
    creds = None

    # Check if we already have a saved login token
    if os.path.exists("token.pkl"):
        with open("token.pkl", "rb") as f:
            creds = pickle.load(f)

    # If no token OR token expired, login again
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())  # Auto-refresh if expired
        else:
            # Open browser for user to login with Google
            flow = InstalledAppFlow.from_client_secrets_file(
                "credentials.json", SCOPES
            )
            creds = flow.run_local_server(port=0)

        # Save the token so we don't need to login next time
        with open("token.pkl", "wb") as f:
            pickle.dump(creds, f)

    # Return the Gmail service object
    return build("gmail", "v1", credentials=creds)


# ─────────────────────────────────────────────────
# GMAIL FUNCTIONS (Tools the AI can use)
# ─────────────────────────────────────────────────

def get_emails(max_results=5, query=""):
    """
    Reads emails from Gmail inbox.
    
    max_results = how many emails to fetch
    query = Gmail search (e.g. "is:unread", "from:boss@company.com")
    """
    try:
        service = get_gmail_service()

        # Search for emails
        search_query = query if query else "in:inbox"
        results = service.users().messages().list(
            userId="me",
            maxResults=max_results,
            q=search_query
        ).execute()

        messages = results.get("messages", [])

        if not messages:
            return []

        emails = []
        for msg in messages:
            # Get full email details
            email_data = service.users().messages().get(
                userId="me",
                id=msg["id"],
                format="full"
            ).execute()

            # Extract headers (From, Subject, Date)
            headers = email_data["payload"]["headers"]
            subject = next((h["value"] for h in headers if h["name"] == "Subject"), "No Subject")
            sender  = next((h["value"] for h in headers if h["name"] == "From"), "Unknown")
            date    = next((h["value"] for h in headers if h["name"] == "Date"), "")

            # Extract email body text
            body = extract_body(email_data["payload"])

            emails.append({
                "id":      msg["id"],
                "subject": subject,
                "from":    sender,
                "date":    date,
                "body":    body[:500],  # First 500 chars only
                "snippet": email_data.get("snippet", "")
            })

        return emails

    except Exception as e:
        return {"error": str(e)}


def extract_body(payload):
    """
    Extracts plain text from email body.
    Emails can have many parts (HTML, plain text, attachments).
    We just want the plain text.
    """
    body = ""

    if "parts" in payload:
        for part in payload["parts"]:
            if part["mimeType"] == "text/plain":
                data = part["body"].get("data", "")
                if data:
                    body = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
                    break
    else:
        data = payload["body"].get("data", "")
        if data:
            body = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")

    return body.strip()


def send_email(to, subject, body):
    """
    Sends an email from your Gmail account.
    
    to      = recipient email address
    subject = email subject line
    body    = email content
    """
    try:
        service = get_gmail_service()

        # Create the email message
        message = MIMEMultipart()
        message["to"]      = to
        message["subject"] = subject
        message.attach(MIMEText(body, "plain"))

        # Encode it for Gmail API
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

        # Send it!
        service.users().messages().send(
            userId="me",
            body={"raw": raw}
        ).execute()

        return {"success": True, "message": f"Email sent to {to}!"}

    except Exception as e:
        return {"success": False, "error": str(e)}


def reply_to_email(email_id, reply_body):
    """
    Replies to a specific email.
    
    email_id   = the ID of the email to reply to
    reply_body = the reply text
    """
    try:
        service = get_gmail_service()

        # Get the original email
        original = service.users().messages().get(
            userId="me",
            id=email_id,
            format="full"
        ).execute()

        headers = original["payload"]["headers"]
        to      = next((h["value"] for h in headers if h["name"] == "From"), "")
        subject = next((h["value"] for h in headers if h["name"] == "Subject"), "")
        msg_id  = next((h["value"] for h in headers if h["name"] == "Message-ID"), "")
        thread_id = original.get("threadId", "")

        # Create reply with Re: prefix
        if not subject.startswith("Re:"):
            subject = "Re: " + subject

        message = MIMEMultipart()
        message["to"]          = to
        message["subject"]     = subject
        message["In-Reply-To"] = msg_id
        message["References"]  = msg_id
        message.attach(MIMEText(reply_body, "plain"))

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

        service.users().messages().send(
            userId="me",
            body={"raw": raw, "threadId": thread_id}
        ).execute()

        return {"success": True, "message": f"Reply sent to {to}!"}

    except Exception as e:
        return {"success": False, "error": str(e)}


def label_email(email_id, label_name):
    """
    Adds a label to an email (like putting it in a folder).
    Creates the label if it doesn't exist.
    
    email_id   = the email to label
    label_name = name of the label (e.g. "Important", "Work", "Follow Up")
    """
    try:
        service = get_gmail_service()

        # Check if label exists
        labels_result = service.users().labels().list(userId="me").execute()
        labels        = labels_result.get("labels", [])
        label_id      = None

        for label in labels:
            if label["name"].lower() == label_name.lower():
                label_id = label["id"]
                break

        # Create label if it doesn't exist
        if not label_id:
            new_label = service.users().labels().create(
                userId="me",
                body={"name": label_name, "labelListVisibility": "labelShow"}
            ).execute()
            label_id = new_label["id"]

        # Apply label to email
        service.users().messages().modify(
            userId="me",
            id=email_id,
            body={"addLabelIds": [label_id]}
        ).execute()

        return {"success": True, "message": f"Label '{label_name}' added!"}

    except Exception as e:
        return {"success": False, "error": str(e)}


def mark_as_read(email_id):
    """Marks an email as read."""
    try:
        service = get_gmail_service()
        service.users().messages().modify(
            userId="me",
            id=email_id,
            body={"removeLabelIds": ["UNREAD"]}
        ).execute()
        return {"success": True}
    except Exception as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────────
# AI AGENT BRAIN
# This is where Gemini decides what to do
# ─────────────────────────────────────────────────

# Store conversation history (so AI remembers context)
conversation_history = []
last_emails = []  # Store last fetched emails so AI can reference them

def run_agent(user_message):
    """
    The main AI brain.
    
    Takes user's message → decides what Gmail action to take → does it → responds.
    
    Example:
    User: "Show me my unread emails"
    AI decides: call get_emails(query="is:unread")
    AI responds: Shows the emails in a nice format
    """
    global last_emails

    # Build the system prompt — this teaches Gemini what it can do
    system_prompt = """
You are a Gmail AI Agent. You help users manage their Gmail inbox by reading, 
sending, replying to, and organizing emails.

You have access to these actions. When you need to perform an action, respond 
with a JSON block like this (and ONLY this, no other text before the JSON):

For reading emails:
{"action": "get_emails", "params": {"max_results": 5, "query": "is:unread"}}

For sending an email:
{"action": "send_email", "params": {"to": "email@example.com", "subject": "Subject here", "body": "Email body here"}}

For replying to an email (use email ID from previously fetched emails):
{"action": "reply_email", "params": {"email_id": "EMAIL_ID_HERE", "body": "Your reply text"}}

For labeling an email:
{"action": "label_email", "params": {"email_id": "EMAIL_ID_HERE", "label": "Label Name"}}

For normal conversation (no Gmail action needed):
{"action": "chat", "response": "Your friendly response here"}

RULES:
- If user asks to read/show/check emails → use get_emails
- If user asks to send an email → use send_email
- If user asks to reply → use reply_email with the correct email_id
- If user asks to label/organize → use label_email
- For greetings or general questions → use chat action
- Always be friendly and helpful
- When showing emails, format them nicely
- If you need an email ID and don't have it, first fetch the emails

Gmail query examples:
- Unread: "is:unread"
- From someone: "from:john@gmail.com"
- With word: "subject:meeting"
- Today: "newer_than:1d"
- Unread + inbox: "is:unread in:inbox"
"""

    # Add user message to history
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    # Build full conversation for Gemini
    # Include last emails as context if we have them
    context = ""
    if last_emails and isinstance(last_emails, list):
        context = "\n\nLast fetched emails (use these IDs for reply/label actions):\n"
        for i, email in enumerate(last_emails):
            context += f"\n[{i+1}] ID: {email['id']}\n"
            context += f"    From: {email['from']}\n"
            context += f"    Subject: {email['subject']}\n"
            context += f"    Date: {email['date']}\n"

    # Build message history for Gemini
    gemini_messages = []
    for msg in conversation_history[-10:]:  # Last 10 messages only
        role = "user" if msg["role"] == "user" else "model"
        gemini_messages.append({"role": role, "parts": [msg["content"]]})

    full_prompt = system_prompt + context + f"\n\nUser said: {user_message}"

    # Ask Gemini what to do
    try:
        response = model.generate_content(full_prompt)
        ai_text  = response.text.strip()

        # Try to parse as JSON action
        # Sometimes Gemini wraps JSON in ```json ... ``` — clean that up
        if "```json" in ai_text:
            ai_text = ai_text.split("```json")[1].split("```")[0].strip()
        elif "```" in ai_text:
            ai_text = ai_text.split("```")[1].split("```")[0].strip()

        action_data = json.loads(ai_text)
        action      = action_data.get("action", "chat")

        # ── Execute the action Gemini chose ──

        if action == "get_emails":
            params      = action_data.get("params", {})
            emails      = get_emails(
                max_results=params.get("max_results", 5),
                query=params.get("query", "")
            )
            last_emails = emails  # Save for future reference

            if isinstance(emails, list) and emails:
                # Format emails nicely for the chat
                result = f"📬 Found **{len(emails)} emails**:\n\n"
                for i, email in enumerate(emails, 1):
                    result += f"**{i}. {email['subject']}**\n"
                    result += f"   📧 From: {email['from']}\n"
                    result += f"   📅 {email['date'][:16]}\n"
                    result += f"   💬 {email['snippet'][:100]}...\n\n"
                result += "_You can say 'reply to email 1' or 'label email 2 as Work'_"
                reply = result
            elif isinstance(emails, list) and not emails:
                reply = "📭 No emails found matching that criteria."
            else:
                reply = f"❌ Error reading emails: {emails.get('error', 'Unknown error')}"

        elif action == "send_email":
            params = action_data.get("params", {})
            result = send_email(
                to=params.get("to", ""),
                subject=params.get("subject", ""),
                body=params.get("body", "")
            )
            if result.get("success"):
                reply = f"✅ **Email sent successfully!**\n📧 To: {params.get('to')}\n📝 Subject: {params.get('subject')}"
            else:
                reply = f"❌ Failed to send: {result.get('error')}"

        elif action == "reply_email":
            params = action_data.get("params", {})
            result = reply_to_email(
                email_id=params.get("email_id", ""),
                reply_body=params.get("body", "")
            )
            if result.get("success"):
                reply = f"✅ **Reply sent successfully!**"
            else:
                reply = f"❌ Failed to reply: {result.get('error')}"

        elif action == "label_email":
            params = action_data.get("params", {})
            result = label_email(
                email_id=params.get("email_id", ""),
                label_name=params.get("label", "")
            )
            if result.get("success"):
                reply = f"🏷️ **Label added successfully!** Email labeled as '{params.get('label')}'"
            else:
                reply = f"❌ Failed to label: {result.get('error')}"

        else:
            # Normal chat response
            reply = action_data.get("response", "I'm here to help with your Gmail!")

    except json.JSONDecodeError:
        # If Gemini didn't return JSON, just show the text response
        reply = ai_text
    except Exception as e:
        reply = f"Sorry, something went wrong: {str(e)}"

    # Save AI response to history
    conversation_history.append({
        "role": "assistant",
        "content": reply
    })

    return reply


# ─────────────────────────────────────────────────
# FLASK ROUTES (URLs)
# ─────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """Main chat endpoint — receives user message, returns AI response"""
    data    = request.get_json()
    message = data.get("message", "")

    if not message:
        return jsonify({"error": "No message provided"}), 400

    reply = run_agent(message)
    return jsonify({"reply": reply})


@app.route("/api/status", methods=["GET"])
def status():
    """Check if Gmail is connected"""
    try:
        service = get_gmail_service()
        profile = service.users().getProfile(userId="me").execute()
        return jsonify({
            "connected": True,
            "email": profile.get("emailAddress", ""),
            "total_messages": profile.get("messagesTotal", 0)
        })
    except Exception as e:
        return jsonify({"connected": False, "error": str(e)})


@app.route("/api/clear", methods=["POST"])
def clear_chat():
    """Clear conversation history"""
    global conversation_history, last_emails
    conversation_history = []
    last_emails          = []
    return jsonify({"message": "Chat cleared!"})


# ─────────────────────────────────────────────────
# START THE SERVER
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Gmail AI Agent")
    print("="*50)
    print("\n📋 SETUP CHECKLIST:")
    print("  ✅ Make sure credentials.json is in this folder")
    print("  ✅ Make sure .env has your GEMINI_API_KEY")
    print("\n🚀 Starting server...")
    print("   Open Chrome and go to: http://localhost:5000")
    print("\n💡 First time: A browser will open asking you")
    print("   to login with Google. That's normal!")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
