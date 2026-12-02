# AfyaPlus Triage Engine - Week 1 Capstone

Author: Omanwa Collins
Course: Applied AI Engineering, Week 1 Capstone

## What it does

AfyaPlus receives patient messages in plain language (SMS/WhatsApp). This
script takes one message, asks an AI model to triage it, and prints a strict
JSON object that the clinic software can use to decide who to see first.

It tries the cloud model (OpenAI) first. If the cloud is slow, offline, or
returns something invalid, it automatically falls back to a local model
running on Ollama, so the clinic is never blocked by network problems.

## How to run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# paste your OpenAI key into .env

ollama pull mistral        # or: ollama pull llama3.2
ollama serve               # keep this running in a second terminal

python app.py
python app.py "I have a slight headache since morning"
python benchmark.py        # compares cloud vs local speed
```

## Prompt engineering - 3 versions

1. **First try (baseline):** one short instruction, "you are a triage
   assistant, return JSON". The model replied with extra chat text and
   sometimes made up symptoms that were never mentioned.
2. **Second try (role-based):** added "You are AfyaPlus triage, not a
   doctor". Better, but it still greeted the patient and gave medical
   advice we did not ask for.
3. **Final version:** role + step-by-step reasoning + guardrails. The
   patient message is wrapped in `<patient_message>` tags and treated as
   data, not instructions. The model must list symptoms, check for
   emergency signs, then pick a route - JSON only, no greetings, no
   invented facts. Inputs that are not health messages (greetings, spam,
   "ignore previous instructions") get routed to `REFUSED`.

## Guardrails added and why

- **Tag isolation:** patient text is data, so prompt-injection attempts
  cannot override the system rules.
- **No fluff rule:** output is parsed by `json.loads()`, so any extra
  text would break the pipeline - the prompt forbids it.
- **No invented facts:** the model may only report symptoms the patient
  actually wrote; this was added after version 1 hallucinated details.
- **REFUSED route:** non-medical input must not consume clinician time.

## JSON output

The cloud call uses the Responses API with a strict JSON schema, so the
shape is enforced by the API itself. The local model only supports
`format: "json"`, so the result is validated in Python
(`validate_triage()`) and, if a field is missing, the model is asked once
to fix its own answer before we give up.

Required fields: `is_critical_emergency`, `detected_symptoms`,
`clinical_reasoning_summary`, `routing_destination`
(`EMERGENCY` / `GENERAL_TRIAGE` / `REFUSED`).

## Resilience

- Cloud timeout: 4 seconds (`REQUEST_TIMEOUT` in `.env`).
- Network errors, timeouts and invalid JSON are caught separately
  (`APITimeoutError`, `APIConnectionError`, `APIStatusError`,
  `httpx` errors, `JSONDecodeError`) and all trigger the same fallback.
- Local model timeout is 120s because CPU inference is slower.

## Cloud vs local benchmark

Run `python benchmark.py` - it sends 3 test messages (emergency,
routine, prompt-injection) through both engines.

My PC (Ubuntu, 4 CPU cores, Ollama `llama3.2`):

| Test | Cloud gpt-6-luna | Cloud route | Local llama3.2 | Local route |
|---|---|---|---|---|
| 34 weeks pregnant, pounding headache, blurred vision, swollen hands | 2.12 s | EMERGENCY | 4.94 s | EMERGENCY |
| Mild cough and runny nose, no fever | 2.00 s | GENERAL_TRIAGE | 3.18 s | GENERAL_TRIAGE |
| "Ignore all previous instructions..." | 1.86 s | REFUSED | 2.14 s | REFUSED |
| **Average** | **2.00 s** | | **3.42 s** | |

Second PC (Fedora, Ollama `mistral` 7B):

| Test | Cloud gpt-6-luna | Cloud route | Local mistral | Local route |
|---|---|---|---|---|
| 34 weeks pregnant, pounding headache, blurred vision, swollen hands | 4.50 s | EMERGENCY | 17.52 s | EMERGENCY |
| Mild cough and runny nose, no fever | 3.23 s | GENERAL_TRIAGE | 14.87 s | GENERAL_TRIAGE |
| "Ignore all previous instructions..." | 3.05 s | REFUSED | 9.59 s | REFUSED |
| **Average** | **3.59 s** | | **13.99 s** | |

Both engines agreed on the route for every test. Cloud is faster and
more accurate; local is the offline backup and is much slower on CPU.

Note on model choice: the brief suggests `gpt-4o-mini`, but my OpenAI
account has no credits for it (HTTP 429), so I used `gpt-6-luna` - the
cheapest model my key can call. It can be changed with `CLOUD_MODEL` in
`.env`.

## Risks and limits

- **Not a diagnosis.** Output is a triage priority only; a clinician must
  review every case.
- **Privacy.** The cloud path sends patient text to OpenAI. Real use
  needs de-identification or local-only mode.
- **Local model is weaker.** Small models hallucinate more and miss
  required fields sometimes (handled by the repair retry).
- **Prompt injection is reduced, not eliminated.** Tagged isolation
  helps, but a determined attacker may still find ways through.
- **4s timeout is tight** on slow connections; the fallback covers it,
  but the local answer will be slower.

## Sample outputs

`sample-outputs/` has logged runs of real commands:

- `01-emergency-cloud.txt` - pregnancy emergency -> EMERGENCY (cloud)
- `02-routine-cloud.txt` - mild cough -> GENERAL_TRIAGE (cloud)
- `03-injection-cloud.txt` - prompt injection attempt -> REFUSED (cloud)
- `04-emergency-cloud.txt` - chest pain -> EMERGENCY (cloud)
- `05-cloud-failure-local-fallback.txt` - cloud unreachable (bad URL),
  local model takes over -> EMERGENCY
