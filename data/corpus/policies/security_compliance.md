# Security and Compliance Policy

## Certifications

Nimbus Robotics holds a SOC 2 Type II report, renewed every 12 months. The current report covers the period from 1 April 2025 to 31 March 2026. Nimbus is also certified to ISO/IEC 27001:2022.

## Data handling

Robots do not record video. The stereo camera is used only for obstacle detection, and frames are discarded after processing on the robot. Delivery logs, which include sender, recipient, timestamps and route, are retained for 90 days and then deleted. Customers on the Pro plan can request a retention period of up to 365 days.

## Encryption

Data is encrypted in transit with TLS 1.3 and at rest with AES-256. Encryption keys are rotated every 90 days.

## Vulnerability management

Critical vulnerabilities in robot firmware must be patched within 14 days of discovery. High-severity vulnerabilities must be patched within 30 days. Nimbus runs an external penetration test every 6 months.

## Healthcare customers

Nimbus signs a Business Associate Agreement with US healthcare customers, because delivery logs may contain protected health information.
