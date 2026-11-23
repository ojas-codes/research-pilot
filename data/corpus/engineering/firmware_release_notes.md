# Courier Firmware Release Notes

## 4.3.0 (released 3 October 2025)

Adds multi-floor route planning, which lets a single delivery visit up to four floors in one trip. Reduces average battery use per delivery by 9 percent through smoother acceleration. Requires LiftLink, so it is only available on the C3 and on C2 units with the LiftLink module.

## 4.2.1 (released 21 July 2025)

Restores the original elevator handshake message format that was changed in 4.2.0. Adds a pre-install compatibility check that compares the site's recorded elevator controller model against a tested list and blocks the update if the controller is not on the list.

## 4.2.0 (released 10 July 2025)

Moves the LiftLink elevator handshake to the NIM-2.1 message format. Adds compartment temperature logging for the C3. This release was withdrawn on 14 July 2025, see incident report IR-2025-07.

## 4.1.3 (released 2 May 2025)

Fixes a bug where the robot occasionally reported a full compartment as empty. Last release that supports the C2 without the LiftLink module for every feature.

## Rollout policy

Since August 2025, every firmware release is rolled out in stages. It goes to 5 percent of a site's fleet first, and the rest of the fleet updates only after 24 hours without a critical alert.
