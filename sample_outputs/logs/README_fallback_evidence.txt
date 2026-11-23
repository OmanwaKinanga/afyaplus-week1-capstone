Evidence for the local-model repair step (app.py call_local):
First attempt at offline run (before fix) ended with:
  [ERROR] both cloud and local failed. Local error: KeyError('is_critical_emergency')
The 2B local model returned valid JSON but without the required schema keys.
app.py now validates the local output and re-asks once with an explicit
schema-correction instruction; see sample_outputs/05_offline_local_only.txt
for the successful re-run.
