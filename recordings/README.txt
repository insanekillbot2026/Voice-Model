Optional: your own recorded voice lines.

Save a recording named after a line's key and the agent plays it instead of text-to-speech:

    recordings/greeting.wav
    recordings/zip.wav
    recordings/transfer.wav
    recordings/dnc.wav
    ...

Keys are the names in scripts/warranty_call.yaml ("greeting", "goodbye", the names under "lines:" and
"side:", "simple_<name>" for the simpler versions, "opener_0".."opener_4" for the openers).

Lines that contain {company}, {agent} or {vehicle} change from call to call, so only record them
if the recording works for every call (e.g. leave the vehicle name out).

Flows made on the Call flow page (http://localhost:8000/flow) keep their recordings in their own folder,
recordings/<flow name>/<line>.wav. Record or upload them on that page with the ● Record / ⬆ Upload
buttons under each line; you don't need to name files by hand.
