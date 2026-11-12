# Opens the AI agent ports for the hosted VICIdial server only.
# Run once in PowerShell as Administrator:  .\telephony\setup_firewall.ps1
param([string[]]$Dialer = @("167.235.140.59",     # wolfvisionbpo.i5.tel
                             "168.107.74.106"))    # second VICIdial server

foreach ($r in @(@{Name = "AI agent AudioSocket (ViciDial)"; Port = 7788},
                 @{Name = "AI agent HTTP (ViciDial)"; Port = 8000})) {
    Get-NetFirewallRule -DisplayName $r.Name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $r.Name -Direction Inbound -Protocol TCP -LocalPort $r.Port `
        -RemoteAddress $Dialer -Action Allow | Out-Null
    Write-Host "allowed TCP $($r.Port) from $Dialer"
}
