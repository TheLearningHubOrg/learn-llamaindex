# Access Control Standard

Every employee signs in with single sign-on and a hardware security key.
SMS codes are not accepted as a second factor.

Production database access is granted just in time through the access broker,
for at most 4 hours per request, and every session is recorded. Standing
access to production data is not allowed for any role.

Access reviews run every quarter. Managers confirm or revoke each permission
of their direct reports; permissions that are not confirmed within 14 days are
removed automatically.
