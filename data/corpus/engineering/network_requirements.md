# Site Network and Wi-Fi Deployment Guide

Reliable wireless handoff is mandatory for autonomous fleet dispatch, elevator coordination, and real-time telemetry.

## Wireless RF requirements

Customer sites must provide 5 GHz (or 6 GHz for C3 Pro) coverage with a minimum signal strength (RSSI) of -67 dBm along every delivery corridor and inside elevator lobbies. Access points must enable 802.11r, 802.11k, and 802.11v fast roaming so handoff latency stays under 150 ms. Authentication must use WPA3-Enterprise (802.1X with EAP-TLS client certificates) or WPA2-Enterprise; open guest networks and captive portals are unsupported.

## Firewall ports and addressing

Robots require outbound TLS 1.3 access on TCP port 443 to `fleet.nimbusrobotics.io` and UDP port 123 for NTP clock synchronization. No inbound firewall ports from the public internet are required. LiftLink elevator relays sit on an isolated local VLAN sized at least `/28` to support up to 12 relays per building.
