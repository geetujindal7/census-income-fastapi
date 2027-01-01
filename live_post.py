"""Send one POST request to the deployed Census API using requests."""

import argparse
import os
from urllib.parse import urlparse

import requests

from starter.examples import HIGH_INCOME_EXAMPLE


def main() -> None:
    """Require the real hosted URL, send a request, and print its result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base_url", nargs="?", default=os.environ.get("LIVE_API_URL"),
        help="Deployed service root URL (or set LIVE_API_URL).",
    )
    args = parser.parse_args()
    if not args.base_url:
        parser.error("Provide the deployed HTTPS service root URL.")
    parsed = urlparse(args.base_url)
    if (parsed.scheme != "https" or not parsed.hostname
            or parsed.hostname in {"localhost", "0.0.0.0", "127.0.0.1", "::1"}
            or parsed.username or parsed.password
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        parser.error("Use the public HTTPS root URL of the deployed service.")
    url = f"{args.base_url.rstrip('/')}/model"
    print(f"POST {url}", flush=True)
    response = requests.post(url, json=HIGH_INCOME_EXAMPLE, timeout=120)
    print(f"HTTP status code: {response.status_code}")
    response.raise_for_status()
    result = response.json()
    print(f"Model inference: {result}")
    if result not in {"<=50K", ">50K"}:
        raise ValueError("Unexpected prediction response.")


if __name__ == "__main__":
    main()
