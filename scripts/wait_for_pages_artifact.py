"""Wait for the exact uploaded Pages artifact before deploying (no writes)."""
import json
import os
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def wait_for_artifact(fetch, artifact_id, name, run_id, sleep=time.sleep,
                      attempts=12, interval=5, grace=10):
    """Bounded read-only visibility check; never select an older artifact."""
    if not artifact_id or not name or not run_id:
        raise ValueError("Expected artifact ID, name and run ID are required")
    for attempt in range(attempts):
        try:
            artifact = fetch()
            if (
                str(artifact.get("id")) == artifact_id
                and artifact.get("name") == name
                and str((artifact.get("workflow_run") or {}).get("id")) == run_id
                and artifact.get("expired") is False
                and artifact.get("size_in_bytes", 0) > 0
            ):
                # REST visibility is not proof of internal deploy service visibility.
                sleep(grace)
                return
        except (URLError, TimeoutError, ValueError):
            pass
        if attempt + 1 < attempts:
            sleep(interval)
    raise RuntimeError("Pages artifact was not visible with expected metadata")


def main():
    artifact_id = os.environ["ARTIFACT_ID"]
    name = os.environ["ARTIFACT_NAME"]
    run_id = os.environ["GITHUB_RUN_ID"]
    url = (f'{os.environ["GITHUB_API_URL"]}/repos/'
           f'{os.environ["GITHUB_REPOSITORY"]}/actions/artifacts/{artifact_id}')
    request = Request(url, headers={
        "Authorization": f'Bearer {os.environ["GH_TOKEN"]}',
        "Accept": "application/vnd.github+json",
    })

    def fetch():
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    wait_for_artifact(fetch, artifact_id, name, run_id)
    print(f"Confirmed current run artifact: {name} ({artifact_id})")


if __name__ == "__main__":
    main()
