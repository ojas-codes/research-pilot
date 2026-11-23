# Fleet Management API Reference

The Fleet API lets customers integrate Nimbus robots with hospital information systems and building management software.

## Authentication

Requests are authenticated with OAuth 2.0 client credentials. Access tokens expire after 60 minutes. Each customer organization can create up to 10 API clients.

## Rate limits

The default limit is 600 requests per minute per API client. Burst traffic up to 50 requests per second is allowed for no more than 10 seconds. Requests over the limit receive HTTP 429 with a Retry-After header.

## Main endpoints

POST /v2/deliveries creates a delivery with a pickup point, a drop-off point and an optional priority between 1 and 5. GET /v2/robots/{id}/status returns battery level, location and current task. GET /v2/sites/{id}/availability returns the monthly availability figure used for SLA reporting.

## Webhooks

Webhooks notify customer systems when a delivery is picked up, delivered or fails. Failed webhook deliveries are retried 5 times with exponential backoff starting at 30 seconds.

## Versioning

Version v1 of the API was retired on 30 June 2025. Only v2 is supported.
