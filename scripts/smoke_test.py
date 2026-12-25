"""Minimal post-deployment API smoke test."""

import os
import sys
import time

import requests


def main():
    base_url = os.getenv("SMOKE_TEST_URL", "").rstrip("/")
    api_key = os.getenv("SMOKE_TEST_API_KEY", "")
    if not base_url or not api_key:
        if os.getenv("REQUIRE_SMOKE_TEST", "false").lower() == "true":
            print("Smoke test configuration is required but missing.")
            return 1
        print("Smoke test skipped: SMOKE_TEST_URL or SMOKE_TEST_API_KEY is empty.")
        return 0

    headers = {"X-API-Key": api_key}
    retries = max(1, int(os.getenv("SMOKE_TEST_RETRIES", "1")))
    delay_seconds = max(0, int(os.getenv("SMOKE_TEST_RETRY_DELAY", "10")))
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            health = requests.get(f"{base_url}/health", timeout=30)
            health.raise_for_status()
            registry = requests.get(
                f"{base_url}/model-registry", headers=headers, timeout=30
            )
            registry.raise_for_status()
            print("Smoke test passed: health and model registry endpoints are available.")
            return 0
        except requests.RequestException as error:
            last_error = error
            if attempt < retries:
                print(f"Smoke test attempt {attempt}/{retries} failed; retrying...")
                time.sleep(delay_seconds)

    print(f"Smoke test failed after {retries} attempt(s): {last_error}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
