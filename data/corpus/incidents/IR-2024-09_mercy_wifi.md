# Incident Report IR-2024-09: Mercy Medical Wi-Fi Roaming Stalls

- **Date:** 19 September 2024
- **Duration:** 14:10 to 15:25 UTC (75 minutes)
- **Severity:** High
- **Affected site:** Mercy Medical Center (9 Courier C2 robots)

## Summary and root cause

During an afternoon shift change, Mercy's IT team pushed a wireless controller firmware update that inadvertently disabled 802.11r fast BSS transition across Wing B. Roaming handoff latency jumped from 85 ms to over 800 ms, causing 9 Courier C2 units to lose heartbeat with the dispatch server and enter defensive safe-stop in corridors.

## SLA impact and follow-up actions

Because the outage lasted 75 minutes, Mercy Medical's monthly fleet availability for September 2024 was 99.6 percent, remaining above the 99.5 percent Pro SLA threshold; therefore no service credit was owed. Following this incident, Nimbus added a mandatory pre-deployment RF roaming verification checklist and increased the robot heartbeat disconnect grace period from 3 seconds to 8 seconds in firmware 4.1.2.
