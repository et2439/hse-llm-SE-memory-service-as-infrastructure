"""Issue a bearer token for one scope of the HTTP service (kt4/api.py). Prints shell exports.

    eval "$(python -m app.grant --user alice)"
    eval "$(python -m app.grant --user bob --append)"    # several clients: grants accumulate

The service stores only SHA-256 of tokens (MEMSVC_GRANTS); the token itself is shown once, here.
"""
import argparse
import hashlib
import json
import os
import secrets
import shlex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--tenant", default="local")
    ap.add_argument("--namespace", default="assistant")
    ap.add_argument("--append", action="store_true", help="add to the grants already in MEMSVC_GRANTS")
    args = ap.parse_args()
    token = secrets.token_urlsafe(24)
    grants = json.loads(os.environ.get("MEMSVC_GRANTS", "{}")) if args.append else {}
    grants[hashlib.sha256(token.encode()).hexdigest()] = dict(tenant=args.tenant, subject=args.user,
                                                              namespace=args.namespace)
    print(f"export MEMSVC_GRANTS={shlex.quote(json.dumps(grants))}")
    print(f"export MEMSVC_TOKEN={shlex.quote(token)}")


if __name__ == "__main__":
    main()
