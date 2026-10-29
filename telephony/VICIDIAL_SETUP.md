# Connect the AI agent to VICIdial

VICIdial (Asterisk) streams each answered call's audio to the agent with **AudioSocket**. The agent
listens, replies with its voice on the same line, and hangs up or hands the caller to a person.

```
customer ── carrier ── VICIdial / Asterisk (192.168.18.26)
                          │  extension 8600 → AudioSocket(uuid, 192.168.18.14:9092)
                          ▼
             AI agent PC (192.168.18.14): python main.py --mode web
                 port 9092  call audio (AudioSocket)
                 port 8000  dashboard + caller info / result for the dialplan
```

## 1. On this PC (192.168.18.14)

1. `config.yaml` → `telephony.enabled: true` (already set).
2. Allow the two ports through Windows Firewall (PowerShell **as Administrator**):
   ```powershell
   New-NetFirewallRule -DisplayName "AI agent AudioSocket" -Direction Inbound -Protocol TCP -LocalPort 9092 -RemoteAddress 192.168.18.26 -Action Allow
   New-NetFirewallRule -DisplayName "AI agent HTTP" -Direction Inbound -Protocol TCP -LocalPort 8000 -RemoteAddress 192.168.18.26 -Action Allow
   ```
3. Start the agent and leave it running:
   ```powershell
   .venv\Scripts\python.exe main.py --mode web
   ```
   Wait for the dashboard (http://localhost:8000) to show **models ● ready**.

Give this PC a fixed IP (DHCP reservation), since the dialplan points at 192.168.18.14.

## 2. On the VICIdial server (SSH as root)

1. Check AudioSocket is available (needs Asterisk 16.6 or newer; ViciBox 10+ ships it):
   ```bash
   asterisk -rx "core show version"
   asterisk -rx "module show like audiosocket"     # should list app_audiosocket.so
   asterisk -rx "module show like func_curl"       # should list func_curl.so
   ```
   If `app_audiosocket.so` isn't listed, try `asterisk -rx "module load app_audiosocket.so"`.
   Older Asterisk (13 on ViciBox 8/9) doesn't have AudioSocket. Upgrade Asterisk first.
2. Check the server can reach this PC:
   ```bash
   curl http://192.168.18.14:8000/api/phone/result?uuid=test    # prints: hangup
   ```
3. Copy `telephony/extensions_ai_agent.conf` to `/etc/asterisk/extensions_ai_agent.conf`.
4. Edit `/etc/asterisk/extensions.conf`:
   - at the very end add: `#include extensions_ai_agent.conf`
   - inside the `[default]` context add: `exten => 8600,1,Goto(ai-agent,s,1)`
5. `asterisk -rx "dialplan reload"`

**Quick test:** from any VICIdial phone, dial **8600**. You should hear the agent greet you, and
the call shows up under **Live calls** on the dashboard.

## 3. Send calls to the agent in VICIdial admin

Open http://192.168.18.26/vicidial/admin.php.

**Inbound calls (a DID goes straight to the agent)**
Admin → Inbound → DIDs → your DID → **DID Route: EXTEN**, **Extension: 8600**,
**Extension Context: default** → Submit.

**Outbound campaign (the agent talks to every answered call)**
1. Admin → Call Menus → Add a new call menu, ID `AIAGENT`. In **Custom Dialplan Entry** put
   `exten => s,1,Goto(ai-agent,s,1)` (leave the options empty) → Submit.
2. Admin → Campaigns → your campaign → Detail view:
   - **Drop Call Seconds**: `0`
   - **Drop Action**: `CALLMENU`, **Drop Call Menu**: `AIAGENT`
   - Keep AMD on if you use it, so answering machines aren't sent to the agent.
3. Start the campaign with **no live agents logged in** (or a remote agent kept paused). Every
   answered call is then "dropped" straight to the AI agent.

## 4. Transfers to live agents

When the caller qualifies, or asks for a person, the agent ends its part and the dialplan asks
`/api/phone/result_full`. The answer is `transfer,<DID>,<caller ID name>` or `hangup,,`, driven by
`telephony.transfer` in `config.yaml`:

```yaml
telephony:
  transfer:
    enabled: true
    did: "8601"                  # DID routed to the live agents' in-group
    ingroup: AI_CLOSER
    caller_id_name: AI-QUALIFIED # what the live agent sees on screen
    outcomes: [transferred to specialist, asked for a person]
```

Set it up once in VICIdial admin (http://192.168.18.26/vicidial/admin.php):

1. **In-group for the live agents**: Admin → Inbound → Add a new in-group, ID `AI_CLOSER`
   (any name, keep it in sync with `ingroup:`). Set **Next Agent Call** to `longest_wait_time`,
   **Drop Call Seconds** to e.g. `120`, and an **On-Hold Prompt**/music so the caller hears hold
   music while waiting.
2. **DID into that in-group**: Admin → Inbound → Add a new DID, number `8601` (same as `did:`):
   - **DID Route**: `IN_GROUP`, **In-Group ID**: `AI_CLOSER`
   - **In-Group Call Handle Method**: `CIDLOOKUP` (outbound leads open with their existing lead
     record; use `CID` to always create a new lead)
   - **In-Group List ID**: the list of your outbound campaign
3. **Let agents take those calls**: Admin → Campaigns → the live agents' campaign →
   **Allow Closers**: `Y`, add `AI_CLOSER` to **Allowed Inbound Groups**.
4. **Agents log in** to that campaign and tick `AI_CLOSER` in the in-group selection (or set
   **Closer Default Blended** to `Y`). Transferred calls ring the next free agent with
   `AI-QUALIFIED` as the caller name and the customer's phone number.
5. On the AI PC, restart `python main.py --mode web` after changing `config.yaml`. Nothing to
   reload on the VICIdial server; the DID comes from the agent.

**Test:** dial 8600, answer the agent's questions to qualify (or say "let me talk to a person").
The call should drop into `AI_CLOSER` and ring a logged-in live agent. `asterisk -rvvv` shows
`AI agent transferring ... to DID 8601`.

Note: the outbound campaign that feeds the AI (section 3) must be a different campaign from the
one live agents log in to, otherwise new calls are routed to the live agents first.

## Troubleshooting

| Problem | Check |
|---|---|
| Silence, call drops right away | Firewall port 9092; the agent is running; `asterisk -rvvv` shows the AudioSocket error |
| Agent can't hear the caller | Codec: the call should be ulaw/alaw/slin. Asterisk converts to 8 kHz for AudioSocket |
| Agent cuts the caller off / waits too long | `audio.end_of_speech_ms` / `energy_factor` in config.yaml |
| Every call says "unknown call", no caller number | `func_curl` missing or port 8000 blocked. Calls still work, only the caller info is lost |
| Qualified calls hang up instead of transferring | `telephony.transfer.enabled`/`did` in config.yaml; `curl "http://192.168.18.14:8000/api/phone/result_full?uuid=test"` |
| Transfer rings nobody | DID 8601 → in-group `AI_CLOSER`; agents logged in with that in-group selected |
| Slow replies | `asr.model: tiny.en`, or run on a PC with an NVIDIA GPU |
