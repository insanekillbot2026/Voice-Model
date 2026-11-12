# Connect the AI agent to the hosted VICIdial (wolfvisionbpo.i5.tel)

```
customer ── VICIdial wolfvisionbpo.i5.tel (167.235.140.59)
              campaign AUTOcls → remote agent 77777001 → carrier "atlasbots"
                    │  internet
                    ▼
            your router (public IP 58.65.129.165) ── port forward 7788, 8000
                    ▼
            AI PC 192.168.18.14: python main.py --mode web
```

No root access is needed: everything on the dialer side is done in the admin web pages.

## 1. Internet (do first)

1. Open http://192.168.18.1 and read the router's **WAN / Internet IP**.
   - It shows `58.65.129.165`: continue.
   - It shows `10.x`, `100.64-127.x` or `172.16-31.x`: you are behind CGNAT. Ask your ISP for a
     **public static IP**, then use that IP everywhere this guide says 58.65.129.165.
2. Router → DHCP reservation: always give this PC `192.168.18.14`.
3. Router → Port forwarding:

   | External port | Internal IP | Internal port | Protocol |
   |---|---|---|---|
   | 7788 | 192.168.18.14 | 7788 | TCP |
   | 8000 | 192.168.18.14 | 8000 | TCP |

4. Use wired Ethernet for this PC; Wi-Fi drops cut live calls.

## 2. This PC

1. Firewall, PowerShell **as Administrator**, in the project folder:
   ```powershell
   .\telephony\setup_firewall.ps1
   ```
   (only the dialer 167.235.140.59 may connect)
2. Start the agent (one copy only), and wait for the dashboard to show **models ● ready**:
   ```powershell
   $env:HF_HUB_OFFLINE = "1"; .venv\Scripts\python.exe main.py --mode web
   ```
3. Check from outside, e.g. with your phone on mobile data: http://58.65.129.165:8000 must **not**
   open (the firewall only lets the dialer in). Ask the dialer provider to run
   `curl http://58.65.129.165:8000/api/phone/result?uuid=test`, which should print `hangup`.

## 3. VICIdial admin (https://wolfvisionbpo.i5.tel/vicidial/admin.php)

1. **Check AudioSocket**: Admin → Servers → Asterisk version must be **16.6 or newer**. Ask the
   provider to confirm `app_audiosocket` and `func_curl` are loaded.
2. **Carrier**: Admin → Carriers → Add A New Carrier, fill it from
   [carrier_atlasbots.conf](carrier_atlasbots.conf) (ID `atlasbots`, Account Entry empty,
   Dialplan Entry = the lines below the dashed line). Active `Y` → Submit.
3. **Remote agent**: Remote Agents → Add New Remote Agent
   - User ID Start: a VICIdial user made for the bots (Users → Add, user level 1)
   - Number of Lines: `1` for the first test, then up to `30`
   - Server IP: the dialer server
   - External Extension: `77777001`
   - Status: `ACTIVE`, Campaign: `AUTOcls`
4. **Transfers to live closers**: put the DID of your closers' in-group in `config.yaml`
   (`telephony.transfer.did`, now `8601`) and restart the agent. See section 4 of
   [VICIDIAL_SETUP.md](VICIDIAL_SETUP.md) to create the in-group and DID.

## 4. Test

1. Remote agent with 1 line, campaign `AUTOcls` running with a test lead (your own mobile).
2. Answer: the agent greets you and the call shows under **Live calls** on the dashboard.
3. Qualify or say "let me talk to a person": the call goes to a live closer.
4. Works: raise Number of Lines step by step (5, 10, 20, 30) and watch the reply delay.

| Problem | Check |
|---|---|
| Silence, call drops | Port forward / firewall 7788; WAN IP is public (no CGNAT); agent running |
| Every call "unknown call" | Port 8000 forward; `func_curl` on the dialer |
| Remote agent never gets calls | Remote agent ACTIVE, campaign AUTOcls, user exists |
| Transfers hang up | `telephony.transfer.did` matches a DID routed to the closers' in-group |
