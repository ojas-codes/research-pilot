# Incident Report IR-2025-07: Fleet outage at Lakeside General Hospital

Severity: critical. Status: closed.

## Summary

On 14 July 2025, all 11 Courier C3 robots at Lakeside General Hospital stopped accepting deliveries for 2 hours and 40 minutes, from 09:15 to 11:55 local time. No patients were harmed. Staff carried urgent deliveries by hand during the outage.

## Timeline

At 09:02 firmware 4.2.0 was installed on the entire Lakeside fleet at once. At 09:15 the first robot entered safe-stop after repeated elevator handshake failures. At 09:40 the hospital called Nimbus Pro support. At 10:05 the on-call engineer identified the firmware update as the likely cause. At 11:55 the last robot was rolled back to firmware 4.1.3 and resumed service.

## Root cause

Firmware 4.2.0 changed the elevator handshake to the NIM-2.1 format. The hospital's Otis Gen2 controllers, installed in 2014, only accept the older NIM-2 format and rejected every handshake. After 3 failed handshakes the robots entered safe-stop as designed.

## Customer impact and credits

The outage reduced Lakeside's fleet availability for July 2025 to 99.1 percent, below the 99.5 percent SLA commitment. Lakeside received the SLA service credit for the month for all 11 robots.

## Follow-up actions

Staged rollouts were introduced in August 2025. Elevator controller models are now recorded for every site. Firmware 4.2.1 added an automatic compatibility check.
