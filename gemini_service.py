# gemini_service.py
#
# Google Gemini helper for the AI Chatbot.
# The API key is read ONLY from the environment variable GEMINI_API_KEY
# and is never exposed to the browser, templates, or JavaScript.

import os
import re
import time


# --- Model configuration ------------------------------------------------
#
# Verified live against this API key (real generateContent calls):
#   - gemini-flash-lite-latest  -> 200 OK (fast, current primary)
#   - gemini-3.8-flash          -> listed by Google as available for
#                                   this key (recommended in Google's
#                                   own error text), currently 503
#   - gemini-3.6-flash          -> listed, currently 503/timeout
#
# The chatbot walks this chain when a model is busy, retired or slow,
# so one broken model can no longer break the whole chatbot.

MODEL = "gemini-flash-lite-latest"

MODEL_FALLBACKS = (
    "gemini-3.8-flash",
    "gemini-flash-latest",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
)

ALL_MODELS = (MODEL,) + MODEL_FALLBACKS

# per-request timeout (SDK HttpOptions.timeout is in milliseconds)
REQUEST_TIMEOUT_MS = 25000

# hard limits so a chat request can never hang forever
MAX_ATTEMPTS = 7
MAX_WAIT_SECONDS = 100

# exponential backoff (seconds) for TEMPORARY errors only:
# fast-fail API errors (429/5xx) are retried on the same model first
RETRY_DELAYS = (1.5, 4.0)

# HTTP codes that are temporary by nature
TRANSIENT_CODES = (408, 429, 500, 502, 503, 504)

# status/message text that marks a temporary condition
TRANSIENT_TEXT = (
    "high demand",
    "unavailable",
    "temporarily",
    "resource_exhausted",
    "overloaded",
    "deadline exceeded",
    "rate limit",
    "quota",
)

# how many previous chat messages are sent to Gemini as context
MAX_CONTEXT_MESSAGES = 10

SYSTEM_PROMPT = (
    "You are AI Study Assistant, a friendly tutor inside the "
    "AI Study Planner web application. "
    "Answer the student's academic questions clearly, accurately "
    "and in simple language. "
    "Use short paragraphs, bullet points and small examples."
)

# Google issues two key formats (both accepted here; Google's servers
# are the real validator - this only filters out obvious paste mistakes):
#   - Standard keys: AIzaSy... ("AIza" + 35 more characters)
#   - Auth keys:     AQ.xxxxx... (the new default in Google AI Studio)
KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"AQ\.[0-9A-Za-z\-._~]{20,}"),
)


class GeminiError(Exception):
    """User-friendly chatbot error (never contains the API key)."""


def is_configured():
    """True when GEMINI_API_KEY is available in the environment."""
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def _clean_key():
    """Return the key, repairing common paste mistakes.

    - removes whitespace / surrounding quotes
    - extracts the real "AIza..." key if the value accidentally
      contains extra text (e.g. 'GEMINI_API_KEY=AIza...')

    The key itself is never printed or logged anywhere.
    """

    raw = os.environ.get("GEMINI_API_KEY", "") or ""

    match = None
    for pattern in KEY_PATTERNS:
        match = pattern.search(raw)
        if match:
            return match.group(0)

    return raw.strip().strip('"').strip("'")


def _scrub(text):
    """Redact any key-looking material before logging/printing."""
    text = str(text)
    for pattern in KEY_PATTERNS:
        text = pattern.sub("[REDACTED-KEY]", text)
    text = re.sub(r"key=[^&\s'\"]+", "key=[REDACTED]", text)
    return text


def _looks_like_key(key):
    """Plausible Google key: right prefix, sane length, safe characters.

    Accepts both "AIza..." standard keys and "AQ...." auth keys.
    Anything failing this is an obvious paste mistake, so it is
    rejected before wasting a network call.
    """
    if not key or len(key) < 20:
        return False
    if re.fullmatch(r"[A-Za-z0-9\-._~]+", key) is None:
        return False
    return key.startswith("AIza") or key.startswith("AQ.")


def _log(model, attempt, code, status, message):
    """Show the real error in the Flask terminal (never the key)."""
    print(
        "[gemini_service] model=%s attempt=%s code=%r status=%r message=%s"
        % (model, attempt, code, status, _scrub(message)),
        flush=True,
    )


def _is_transient(code, text):
    if code in TRANSIENT_CODES:
        return True
    return any(marker in text for marker in TRANSIENT_TEXT)


def _is_timeout_error(error):
    name = type(error).__name__.lower()
    text = str(error).lower()
    return (
        "timeout" in name
        or "timed out" in text
        or "read operation" in text
        or "connect" in name
        or "transport" in name
    )


def generate_answer(question, history=None):
    """Return Gemini's answer for `question`.

    history: previous messages of the same conversation as
             [{"role": "user"|"ai", "text": "..."}, ...]
             so the chatbot can continue an old conversation
             with the previous context.

    Walks ALL_MODELS in order: a model that is retired (404), busy
    (429/5xx), blocked/empty or too slow is logged and skipped, with
    exponential backoff between retries of temporary errors.

    Raises GeminiError with a friendly message on any problem.
    """

    question = (question or "").strip()

    if not question:
        raise GeminiError("Please enter a question.")

    if not is_configured():
        raise GeminiError(
            "Gemini API is not configured. Please check GEMINI_API_KEY."
        )

    api_key = _clean_key()

    if not api_key:
        raise GeminiError(
            "Gemini API is not configured. Please check GEMINI_API_KEY."
        )

    if not _looks_like_key(api_key):
        raise GeminiError(
            "GEMINI_API_KEY is not a valid Google API key. "
            "It should start with 'AIza' or 'AQ.'. "
            "Please copy the complete key again from Google AI Studio "
            "and set GEMINI_API_KEY again."
        )

    # imported lazily so the Flask app still starts even if the
    # package is not installed yet
    try:
        from google import genai
        from google.genai import types
        from google.genai import errors as genai_errors
    except ImportError:
        raise GeminiError(
            "google-genai is not installed. "
            "Run: pip install google-genai"
        )

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                # our own bounded retry loop below; the SDK's hidden
                # retries would multiply the wait time
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    except Exception as error:
        print(
            "[gemini_service] client setup failed:",
            type(error).__name__, _scrub(error),
            flush=True,
        )
        raise GeminiError(
            "Could not reach Gemini. Please check your internet "
            "connection and try again."
        ) from None

    contents = _build_contents(question, history, types)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.7,
    )

    start = time.time()
    attempt = 0
    model_index = 0
    delay_index = 0
    retried_models = set()
    last_kind = None        # "transient" | "timeout" | "empty"
    saw_demand = False
    saw_quota = False

    while (attempt < MAX_ATTEMPTS
           and model_index < len(ALL_MODELS)
           and time.time() - start < MAX_WAIT_SECONDS):

        model = ALL_MODELS[model_index]
        attempt += 1

        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )

        except genai_errors.APIError as error:

            code = getattr(error, "code", None)
            status = getattr(error, "status", None)
            message = getattr(error, "message", None) or str(error)

            _log(model, attempt, code, status, message)

            try:
                code_int = int(code)
            except (TypeError, ValueError):
                code_int = None

            text = ("%s %s" % (status or "", message or "")).lower()

            # model retired / wrong name -> try the next model, no retry
            if code_int == 404 or "not found" in text:
                model_index += 1
                continue

            # problems that no fallback model can fix -> stop now
            if _is_auth_error(code_int, text):
                raise GeminiError(_auth_message(code_int, text)) from None

            if "billing" in text:
                raise GeminiError(
                    "Gemini billing is not enabled for this API key's "
                    "project. Please check the billing settings in "
                    "Google AI Studio / Google Cloud, then try again."
                ) from None

            # temporary (429 / 5xx / high demand): backoff + retry,
            # then fall back to the next model
            if _is_transient(code_int, text):

                last_kind = "transient"
                if code_int == 429 or "quota" in text or "rate limit" in text:
                    saw_quota = True
                if "demand" in text or code_int == 503 or "unavailable" in text:
                    saw_demand = True

                if (model not in retried_models
                        and delay_index < len(RETRY_DELAYS)
                        and attempt < MAX_ATTEMPTS
                        and time.time() - start < MAX_WAIT_SECONDS):
                    retried_models.add(model)
                    time.sleep(RETRY_DELAYS[delay_index])
                    delay_index += 1
                    continue

                model_index += 1
                continue

            # anything else (auth, permission, bad request...) ->
            # a specific user-friendly message
            raise GeminiError(
                _api_error_message(code_int, status, message)
            ) from None

        except GeminiError:
            raise

        except Exception as error:
            # network failures, timeouts, unexpected SDK problems
            print(
                "[gemini_service] model=%s attempt=%s network error: %s: %s"
                % (model, attempt, type(error).__name__, _scrub(error)),
                flush=True,
            )

            if _is_timeout_error(error):
                # a model that times out is clogged: move to the next
                # model instead of waiting on it again
                last_kind = "timeout"
                model_index += 1
                continue

            raise GeminiError(
                "Could not reach Gemini. Please check your internet "
                "connection and try again."
            ) from None

        # --- response received ---------------------------------------
        try:
            answer = (getattr(response, "text", None) or "").strip()
        except Exception:
            # e.g. response blocked by safety filters -> .text raises
            answer = ""

        if answer:
            print(
                "[gemini_service] answered with model=%s "
                "after %d attempt(s) in %.1fs"
                % (model, attempt, time.time() - start),
                flush=True,
            )
            return answer

        _log(model, attempt, None, "EMPTY",
             "empty or blocked response, trying next model")
        last_kind = "empty"
        model_index += 1
        continue

    # --- all models exhausted / time budget reached -------------------
    if last_kind == "transient":
        if saw_demand:
            raise GeminiError(
                "Gemini is experiencing high demand right now. "
                "Please wait a moment and try again."
            )
        if saw_quota:
            raise GeminiError(
                "Gemini rate limit reached. Please wait a moment "
                "and try again."
            )
        raise GeminiError(
            "Gemini service is temporarily unavailable. "
            "Please try again later."
        )

    if last_kind == "timeout":
        raise GeminiError(
            "Gemini is responding too slowly right now. "
            "Please try again in a moment."
        )

    if last_kind == "empty":
        raise GeminiError(
            "Gemini returned an empty or blocked response. "
            "Please rephrase your question and try again."
        )

    raise GeminiError(
        "Gemini service is temporarily unavailable. "
        "Please try again later."
    )


def _build_contents(question, history, types):
    """Previous messages + the new question, as Gemini contents."""

    contents = []

    for message in (history or [])[-MAX_CONTEXT_MESSAGES:]:

        text = str(message.get("text") or "").strip()

        if not text:
            continue

        role = "user" if message.get("role") == "user" else "model"

        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=text)],
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    )

    return contents


def _is_auth_error(code, text):
    """Key rejected / invalid / not authorized (no fallback helps)."""
    if code == 401:
        return True
    if "unauthenticated" in text:
        return True
    if "api key" in text and ("invalid" in text or "not valid" in text):
        return True
    if "api_key" in text and "invalid" in text:
        return True
    return False


def _auth_message(code, text):
    if "invalid" in text or "not valid" in text or code == 401:
        return (
            "Gemini rejected the API key. Please re-copy the complete "
            "key from Google AI Studio (no missing characters), make "
            "sure it is allowed for the Gemini API, then set "
            "GEMINI_API_KEY again."
        )
    return (
        "This API key is not allowed to use Gemini. Please check the "
        "API restrictions in Google AI Studio."
    )


def _api_error_message(code, status, message):
    """Friendly message for a Gemini API error (no key, no internals).

    Works from the HTTP code AND the status/message text, so the
    right message is shown even when the code is missing/unusual.
    """

    try:
        code = int(code)
    except (TypeError, ValueError):
        code = None

    text = ("%s %s" % (status or "", message or "")).lower()

    # billing / project restrictions first (often arrives as 403/429)
    if "billing" in text or "payments" in text:
        return (
            "Gemini billing is not enabled for this API key's project. "
            "Please check the billing settings in Google AI Studio / "
            "Google Cloud, then try again."
        )

    # rate limit / quota exhausted  (429)
    if (code == 429
            or re.search(r"\b(rate|quota)\b", text)
            or "resource_exhausted" in text):
        return (
            "Gemini rate limit reached. "
            "Please wait a moment and try again."
        )

    # authentication rejected  (401: bad/truncated key, wrong restrictions)
    if (code == 401
            or "unauthenticated" in text
            or "access_token" in text
            or "oauth" in text):
        return _auth_message(code, text)

    # bad / forbidden API key  (400, 403)
    if (code in (400, 403)
            or "api key" in text
            or "api_key" in text
            or "permission_denied" in text):
        return "Gemini API key is invalid. Please check GEMINI_API_KEY."

    # model or endpoint not found  (404)
    if (code == 404
            or "not found" in text
            or "not_found" in text):
        return (
            "The Gemini model is not available right now. "
            "Please try again later."
        )

    # server-side failures  (5xx)
    if code is not None and code >= 500:
        return (
            "Gemini service is temporarily unavailable. "
            "Please try again later."
        )

    return "Gemini API error. Please try again later."
