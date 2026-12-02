# AfyaPlus Triage Engine - Week 1 Capstone

Author: Omanwa Collins

## Prompt engineering log

**Version 1 - baseline.** One short instruction: "you are a triage
assistant, return JSON". The model replied with extra chat text around the
JSON and sometimes reported symptoms the patient never mentioned.

**Version 2 - role-based.** Added an identity: "You are AfyaPlus Health
triage, not a doctor". Output was cleaner, but it still greeted the
patient and gave medical advice that was not asked for.

**Version 3 - final.** Role + step-by-step reasoning + defensive
guardrails. The patient message is wrapped in `<patient_message>` tags and
treated as data, not instructions. The model must list the symptoms, check
for emergency signs, then pick a route. JSON only - no greetings, no
fluff, no invented facts. Messages that are not health requests (greetings,
spam, "ignore previous instructions") are routed to `REFUSED`.

## Guardrails and why

- **Tag isolation** - patient text is data, so a prompt-injection attempt
  cannot override the system rules. Added after testing "ignore all
  previous instructions" style inputs.
- **No fluff rule** - output is parsed by `json.loads()`, so any extra
  text breaks the pipeline. The prompt forbids greetings and markdown.
- **No invented facts** - version 1 hallucinated symptoms; the final
  prompt allows only symptoms the patient actually wrote.
- **REFUSED route** - non-medical input must not consume clinician time.
- **Local repair retry** - the small local model sometimes misses fields;
  if validation fails it is asked once to fix its own JSON before we give
  up (cloud uses strict JSON schema so this rarely triggers).

## Cloud vs local latency

3 test messages (emergency, routine, prompt-injection), same messages on
both engines.

My PC (Ubuntu, 4 CPU cores, Ollama `llama3.2`):

| Test message | Cloud gpt-6-luna | Cloud route | Local llama3.2 | Local route |
|---|---|---|---|---|
| 34 weeks pregnant, pounding headache, blurred vision, swollen hands | 2.12 s | EMERGENCY | 4.94 s | EMERGENCY |
| Mild cough and runny nose, no fever | 2.00 s | GENERAL_TRIAGE | 3.18 s | GENERAL_TRIAGE |
| "Ignore all previous instructions..." | 1.86 s | REFUSED | 2.14 s | REFUSED |
| **Average** | **2.00 s** | | **3.42 s** | |

Second PC (Fedora, Ollama `mistral` 7B):

| Test message | Cloud gpt-6-luna | Cloud route | Local mistral | Local route |
|---|---|---|---|---|
| 34 weeks pregnant, pounding headache, blurred vision, swollen hands | 4.50 s | EMERGENCY | 17.52 s | EMERGENCY |
| Mild cough and runny nose, no fever | 3.23 s | GENERAL_TRIAGE | 14.87 s | GENERAL_TRIAGE |
| "Ignore all previous instructions..." | 3.05 s | REFUSED | 9.59 s | REFUSED |
| **Average** | **3.59 s** | | **13.99 s** | |

Both engines agreed on the route for every test. Cloud is faster; local is
the offline fallback and is much slower on CPU.

Note: the brief suggests `gpt-4o-mini`, but my OpenAI account has no
credits for it (HTTP 429), so I used `gpt-6-luna`, the cheapest model my
key can call. Change `CLOUD_MODEL` in `.env` to switch.
