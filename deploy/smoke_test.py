"""End-to-end check of a running VidFuse backend (standard library only).

    python deploy/smoke_test.py https://your-backend.example path/to/english-video.mp4

Registers a throwaway user, uploads the video, waits for media processing and the AI
analysis, then fetches the transcript, summary, highlight stream and every download.
Exits non-zero at the first failure. Optional: --origin https://frontend.example also
checks that CORS allows that browser origin.
"""

import argparse
import json
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "/api/v1"


def call(base, method, path, token=None, body=None, headers=None, raw=False, timeout=60):
    hdrs = dict(headers or {})
    data = None
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    if isinstance(body, (dict, list)):
        data = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    elif body is not None:
        data = body
    req = urllib.request.Request(base + path, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            return resp.status, resp.headers, (payload if raw else json.loads(payload or b"null"))
    except urllib.error.HTTPError as err:
        payload = err.read()
        try:
            return err.code, err.headers, json.loads(payload)
        except ValueError:
            return err.code, err.headers, payload[:300]


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("video", type=Path)
    ap.add_argument("--origin")
    ap.add_argument("--wait", type=int, default=3600, help="seconds to wait for the analysis")
    a = ap.parse_args()
    base = a.base.rstrip("/")

    s, _, h = call(base, "GET", f"{API}/health")
    check("health + database", s == 200 and h.get("database") == "ok", json.dumps(h))

    if a.origin:
        req = urllib.request.Request(base + f"{API}/auth/login", method="OPTIONS", headers={
            "Origin": a.origin, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,authorization"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            allowed = resp.headers.get("access-control-allow-origin")
        check("CORS preflight allows " + a.origin, allowed == a.origin, f"got {allowed}")

    email = f"smoke-{secrets.token_hex(4)}@example.com"
    password = "Smoke" + secrets.token_hex(8) + "9"
    s, _, user = call(base, "POST", f"{API}/auth/register",
                      body={"name": "Smoke Test", "email": email, "password": password})
    check("register", s == 201, f"HTTP {s}")
    s, _, _ = call(base, "POST", f"{API}/auth/register",
                   body={"name": "Smoke Test", "email": email, "password": password})
    check("duplicate register rejected", s in (400, 409), f"HTTP {s}")
    s, _, bad = call(base, "POST", f"{API}/auth/login", body={"email": email, "password": "wrong-pass-1"})
    check("wrong password rejected", s == 401, f"HTTP {s}")
    s, _, tok = call(base, "POST", f"{API}/auth/login", body={"email": email, "password": password})
    check("login returns JWT", s == 200 and tok.get("access_token"), f"HTTP {s}")
    token = tok["access_token"]
    s, _, me = call(base, "GET", f"{API}/auth/me", token=token)
    check("authenticated /me", s == 200 and me.get("email") == email, f"HTTP {s}")
    s, _, caps = call(base, "GET", f"{API}/analysis/capabilities", token=token)
    check("AI analysis available on server", s == 200 and caps.get("libraries_installed"),
          json.dumps(caps))
    s, _, _ = call(base, "GET", f"{API}/auth/me", token=token[:-4] + "abcd")
    check("tampered JWT rejected", s == 401, f"HTTP {s}")
    s, _, _ = call(base, "GET", f"{API}/jobs")
    check("unauthenticated jobs list rejected", s == 401, f"HTTP {s}")

    s, _, _ = call(base, "POST", f"{API}/videos", token=token, body=b"not a video",
                   headers={"Content-Type": "video/mp4", "X-Filename": "fake.mp4"})
    check("invalid upload rejected", s in (400, 415, 422), f"HTTP {s}")

    data = a.video.read_bytes()
    t0 = time.time()
    s, _, job = call(base, "POST", f"{API}/videos", token=token, body=data, timeout=600, headers={
        "Content-Type": "video/mp4", "X-Filename": urllib.parse.quote(a.video.name)})
    check("video upload", s == 201, f"HTTP {s}, {len(data) / 1e6:.1f} MB in {time.time() - t0:.0f}s")
    job_id, video_id = job["id"], job["video"]["id"]

    deadline = time.time() + a.wait
    last = None
    while time.time() < deadline:
        try:
            s, _, job = call(base, "GET", f"{API}/jobs/{job_id}", token=token)
        except OSError as err:  # brief network blip while polling: try again
            print("      (poll error, retrying:", type(err).__name__ + ")", flush=True)
            time.sleep(5)
            continue
        an = job.get("analysis") or {}
        state = (job["status"], job.get("stage"), an.get("status"), an.get("stage"))
        if state != last:
            print(f"      job={state[0]}/{state[1]} analysis={state[2]}/{state[3]} "
                  f"t={time.time() - t0:.0f}s", flush=True)
            last = state
        if job["status"] == "failed" or an.get("status") == "failed":
            check("processing", False, job.get("error_message") or an.get("error_message") or "failed")
        if job["status"] == "completed" and an.get("status") == "completed":
            break
        time.sleep(5)
    else:
        check("processing finished in time", False, f"last state {last}")
    check("background worker: media + analysis completed", True, f"{time.time() - t0:.0f}s")

    s, _, media = call(base, "GET", f"{API}/jobs/{job_id}/media", token=token)
    check("media result (scenes/keyframes)", s == 200, f"duration={media.get('duration_seconds')}s")
    s, _, res = call(base, "GET", f"{API}/jobs/{job_id}/analysis", token=token)
    check("analysis result", s == 200, f"scoring={res.get('scoring_method')}")
    s, _, tr = call(base, "GET", f"{API}/jobs/{job_id}/analysis/transcript", token=token)
    segs = tr.get("segments") or []
    check("transcript generated", s == 200 and res.get("transcript_status") == "ok" and segs,
          f"{len(segs)} segments, language={res.get('transcript_language')}")
    print("      transcript start:", " ".join(x["text"] for x in segs[:2])[:160])
    check("summary generated", bool(res.get("summary_text")), f"{len(res.get('summary_text') or '')} chars")
    print("      summary start:", (res.get("summary_text") or "")[:200])
    check("highlights detected", len(res.get("moments") or []) > 0, f"{len(res['moments'])} moments")
    check("highlight video rendered", res.get("has_highlight") is True)

    other = call(base, "POST", f"{API}/auth/register", body={
        "name": "Other", "email": f"other-{secrets.token_hex(4)}@example.com", "password": password})
    s2, _, tok2 = call(base, "POST", f"{API}/auth/login",
                       body={"email": other[2]["email"], "password": password})
    s, _, _ = call(base, "GET", f"{API}/jobs/{job_id}", token=tok2["access_token"])
    check("other user cannot see this job", s == 404, f"HTTP {s}")

    s, _, at = call(base, "POST", f"{API}/videos/{video_id}/access-token", token=token)
    check("asset access token", s == 200 and at.get("token"), f"HTTP {s}")
    q = "?token=" + urllib.parse.quote(at["token"])
    for path, label in [("highlight", "highlight video playback"), ("stream", "original stream"),
                        ("download/highlight", "highlight download"),
                        ("download/transcript", "transcript download"),
                        ("download/summary", "summary download"),
                        ("download/original", "original download")]:
        s, hd, body = call(base, "GET", f"{API}/videos/{video_id}/{path}{q}", raw=True, timeout=300)
        check(label, s == 200 and len(body) > 0,
              f"{hd.get('content-type')}, {len(body) / 1e3:.0f} kB")
    s, _, _ = call(base, "GET", f"{API}/videos/{video_id}/highlight?token=invalid", raw=True)
    check("asset with invalid token rejected", s in (401, 403), f"HTTP {s}")

    print(f"\nALL CHECKS PASSED  (test user {email})")


if __name__ == "__main__":
    main()
