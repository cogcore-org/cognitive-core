# Enterprise Information Security & Data Governance Policy — Version 2025.1

**Effective Date:** January 1, 2025  
**Owner:** Chief Information Security Officer (CISO)  
**Scope:** All production systems, engineering repositories, and customer-facing services.

## 1. Security Incident & Breach Notification
All confirmed security incidents involving customer personal data must be reported to the Privacy & Legal Office and affected enterprise regulators within **72 hours** of confirmation.

## 2. API Key & Service Credential Rotation
Production API keys, service account tokens, and database credentials must be rotated at least once every **180 days**. Emergency rotation must complete within 24 hours of suspected exposure.

## 3. Multi-Factor Authentication (MFA) Grace Period
Newly provisioned production engineering accounts are granted a **14 days** onboarding grace period to enroll hardware MFA security keys before access is suspended.

## 4. Audit Log Retention
Immutable authentication logs, API access traces, and administrative change records must be retained in encrypted cold storage for **1 year** from the event date.

## 5. Approved Primary Cloud Region
Customer production workloads and primary relational databases must be hosted exclusively inside the approved cloud region **us-east-1** unless a written executive exception is granted.
