# Fleet API Changelog and Migration Notes

## v2.4 (15 January 2026)

Added `GET /v2/robots/{id}/telemetry` returning live lidar health, wheel odometer in kilometers, and ambient compartment temperatures. Extended `GET /v2/robots/{id}/status` to include the `battery_lot` string added after incident IR-2025-11.

## v2.3 (8 October 2025)

Introduced optional `Idempotency-Key` request headers on `POST /v2/deliveries` to prevent duplicate dispatches during client retries. Idempotency keys are retained for 24 hours; conflicting payloads with the same key return HTTP 409 Conflict.

## v2.2 (12 August 2025)

Added cryptographic webhook verification via the `X-Nimbus-Signature` header computed as HMAC-SHA256 over the raw request body using the per-endpoint `webhook_secret`. Legacy unsigned webhooks remain deprecated and will stop working on 1 July 2026.
