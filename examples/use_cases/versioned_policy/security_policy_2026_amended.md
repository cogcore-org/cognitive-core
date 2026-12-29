# Enterprise Information Security & Data Governance Policy — Version 2026.2 (Amended)

**Effective Date:** April 15, 2026  
**Supersedes:** Version 2025.1 in its entirety.  
**Owner:** Chief Information Security Officer (CISO)

## 1. Security Incident & Breach Notification
Under the amended regulatory mandate, all confirmed security incidents involving customer personal data must be reported to the Privacy & Legal Office and affected regulators within **24 hours** of confirmation.

## 2. API Key & Service Credential Rotation
Production API keys, service account tokens, and database credentials must be rotated at least once every **90 days**. Automated secret-expiry alerts fire 14 days prior to rotation deadline.

## 3. Multi-Factor Authentication (MFA) Grace Period
The MFA grace period for production engineering accounts is **0 days (immediate enforcement)**. Hardware MFA keys must be enrolled prior to receiving production credentials.

## 4. Audit Log Retention
Immutable authentication logs, API access traces, and administrative change records must be retained in encrypted append-only storage for **5 years** from the event date.

## 5. Approved Primary Cloud Region
Customer production workloads and primary relational databases must be hosted exclusively inside the approved EU-sovereign cloud region **eu-central-1**.
