"""
agent.py — browser-use AI agent for job applications.

Uses an LLM (Claude Sonnet) to see the page, understand the form,
fill every field using the applicant profile, and submit.

Works across Workday, Greenhouse, Lever, iCIMS, and custom portals
because the AI adapts to what it actually sees — no brittle selectors.
"""

import os
import json
import asyncio
import logging
from pathlib import Path

from browser_use import Agent, Browser, BrowserConfig, Controller
from browser_use.browser.context import BrowserContextConfig
from langchain_anthropic import ChatAnthropic

log = logging.getLogger(__name__)

# ── ATS detection hints (help the agent front-load the right strategy) ────────
ATS_HINTS = {
    "myworkdayjobs.com": "Workday ATS",
    "workday.com":       "Workday ATS",
    "greenhouse.io":     "Greenhouse ATS",
    "boards.greenhouse": "Greenhouse ATS",
    "jobs.lever.co":     "Lever ATS",
    "lever.co":          "Lever ATS",
    "icims.com":         "iCIMS ATS",
    "taleo.net":         "Taleo ATS",
    "smartrecruiters":   "SmartRecruiters ATS",
    "ashbyhq.com":       "Ashby ATS",
    "jobvite.com":       "Jobvite ATS",
    "successfactors":    "SAP SuccessFactors ATS",
}

def detect_ats(url: str) -> str:
    url_lower = url.lower()
    for key, label in ATS_HINTS.items():
        if key in url_lower:
            return label
    return "Unknown / Custom portal"


def build_task_prompt(
    url: str,
    job_title: str,
    company: str,
    profile: dict,
    resume_path: str,
    extra_notes: str,
) -> str:
    ats_type = detect_ats(url)
    profile_json = json.dumps(profile, indent=2, default=str)

    return f"""
You are an expert job application assistant. Your task is to fully complete and SUBMIT
a job application on behalf of the applicant described below.

=== JOB INFO ===
URL:      {url}
Title:    {job_title}
Company:  {company}
ATS Type: {ats_type}
Notes:    {extra_notes if extra_notes else "None"}

=== APPLICANT PROFILE ===
{profile_json}

=== RESUME FILE ===
Path: {resume_path}
When asked to upload a resume, use this exact file path.

=== YOUR STEP-BY-STEP INSTRUCTIONS ===

1. NAVIGATE to the URL.

2. DETECT the application flow:
   - If it's a job listing page, find and click the "Apply" button.
   - If it requires signing in / creating an account first, proceed to step 3.
   - If the form is immediately visible, skip to step 4.

3. ACCOUNT CREATION (Workday, iCIMS, Taleo, etc.):
   - Click "Create Account" or "Sign Up".
   - Use profile.email as the email address.
   - Use profile.account_password as the password.
   - Complete any email verification step if prompted (check if there's a
     verification bypass or use "Resend email" — if truly blocked, return
     status "needs_human" with note "email verification required").
   - After account creation, navigate back to the job and click Apply.

4. FILL ALL FORM FIELDS using the profile data:
   - Personal info: first_name, last_name, email, phone, address fields.
   - Work authorization: answer "Yes" / authorized / no sponsorship needed.
   - Resume upload: upload the file at the resume path above.
   - Education: fill all education entries from profile.education.
   - Work history: fill all experience entries from profile.experience.
   - Skills: use profile.skills_summary text.
   - Salary: use profile.desired_salary_min (or the midpoint if a single value needed).
   - Start date: use profile.available_start_date.
   - LinkedIn / GitHub / Portfolio: fill from profile fields.

5. ANSWER SCREENING / ESSAY QUESTIONS:
   - For "Why do you want to work here?": use profile.screening_answers.why_this_company.
   - For "Tell us about yourself" or "Summary": use profile.skills_summary.
   - For "Why are you leaving?": use profile.screening_answers.why_leaving_current_role.
   - For demographic questions: use values from profile.screening_answers.
   - For yes/no compliance questions (background check, drug test): answer "Yes".
   - For "How did you hear about us?": select "LinkedIn" or "Job Board".
   - For any question not covered above, write a concise, honest answer
     based on the applicant's actual experience in the profile.

6. MULTI-PAGE FORMS:
   - After filling each page, click "Next", "Continue", or "Save and Continue".
   - Scroll down to check for hidden fields before proceeding.
   - Repeat until you reach the final review / submit page.

7. REVIEW PAGE:
   - Scan the review page for any empty required fields and fill them.
   - Do NOT change any correctly filled field.

8. SUBMIT:
   - Click the final "Submit", "Submit Application", or "Apply Now" button.
   - Wait for the confirmation page / message.
   - Confirm the application was submitted successfully.

9. RETURN YOUR RESULT in this exact JSON format (just the JSON, nothing else):
{{
  "success": true,
  "status": "submitted",
  "notes": "Application submitted. Confirmation: <any confirmation number or message>",
  "account_created": false,
  "account_email": ""
}}

=== STATUS VALUES ===
- "submitted"       — Application fully submitted and confirmed.
- "needs_human"     — Blocked by CAPTCHA or email verification that requires a human.
- "already_applied" — The portal says applicant already applied.
- "failed"          — Any other unrecoverable error.

=== IMPORTANT RULES ===
- Be patient. Wait for page loads and animations before interacting.
- Scroll down on every page to find hidden fields.
- If a required field shows an error after clicking Next, go back and fix it.
- Never fabricate information. Only use what is in the profile.
- If a dropdown doesn't have an exact match, pick the closest option.
- If the application has optional sections (cover letter, portfolio), skip them
  unless they are required.
- Work at a human-like pace — 1 to 3 second pauses between actions.
"""


async def run_application(
    url: str,
    job_title: str,
    company: str,
    profile: dict,
    resume_path: str,
    extra_notes: str = "",
) -> dict:
    """
    Runs the browser-use agent for one job application.
    Returns a dict matching ApplyResult fields.
    """

    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0.1,
        timeout=180,
        max_tokens=4096,
    )

    browser = Browser(
        config=BrowserConfig(
            headless=False,                   # Set True on headless server
            disable_security=False,
            new_context_config=BrowserContextConfig(
                viewport={"width": 1280, "height": 900},
                user_agent=(
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                accept_downloads=False,
            ),
        )
    )

    task = build_task_prompt(
        url=url,
        job_title=job_title,
        company=company,
        profile=profile,
        resume_path=resume_path,
        extra_notes=extra_notes,
    )

    agent = Agent(
        task=task,
        llm=llm,
        browser=browser,
        max_actions_per_step=15,
        max_failures=5,
    )

    try:
        history = await agent.run(max_steps=80)
        final = history.final_result() or ""
        log.info(f"Agent final result: {final[:300]}")

        # Try to parse JSON from the agent output
        import re
        json_match = re.search(r"\{[\s\S]*\}", final)
        if json_match:
            result = json.loads(json_match.group())
            # Ensure all required keys exist
            result.setdefault("success", result.get("status") == "submitted")
            result.setdefault("account_created", False)
            result.setdefault("account_email", "")
            return result

        # Fallback: infer from text
        lower = final.lower()
        if any(w in lower for w in ["submitted", "application received", "thank you for applying"]):
            return {"success": True,  "status": "submitted",    "notes": final[:500], "account_created": False, "account_email": ""}
        if "already applied" in lower or "already submitted" in lower:
            return {"success": False, "status": "already_applied", "notes": final[:500], "account_created": False, "account_email": ""}
        if "captcha" in lower or "verify" in lower or "needs_human" in lower:
            return {"success": False, "status": "needs_human",  "notes": final[:500], "account_created": False, "account_email": ""}
        return {"success": False, "status": "failed", "notes": final[:500], "account_created": False, "account_email": ""}

    finally:
        await browser.close()
