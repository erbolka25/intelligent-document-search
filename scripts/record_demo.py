"""Record the README demo with Playwright: docs/demo/demo.mp4, demo.gif and screenshots.

    python scripts/record_demo.py                 # real run: Gemini answers (3 LLM calls)
    python scripts/record_demo.py --no-llm --out-dir tmp/demo   # free dry run

The script starts the app on a free local port with a temporary password and an empty,
temporary DATA_DIR, then drives the UI in Chromium:

1. sign in, upload a Russian and a Kyrgyz sample plus a PDF without a text layer
   (it fails with a status, which is part of the demo);
2. ask a Russian question and click a citation;
3. ask a Kyrgyz question about the Russian document (answer in Kyrgyz);
4. ask a question the documents do not answer (refusal);
5. switch the UI language to English.

Long waits (model loading, LLM latency) are cut from the video afterwards. Finally it
deletes exactly the documents it uploaded (by content hash).

With ``--backend postgres`` (default) it uses DATABASE_URL from .env and refuses to run
if that database already holds documents, so it never mixes with or deletes real data.

Needs: ``pip install playwright imageio-ffmpeg`` and ``python -m playwright install chromium``.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

from document_search.ingestion import compute_doc_id

SAMPLES = [
    ROOT / "data/samples/komandirovki.txt",
    ROOT / "data/samples_ky/otpusk_i_rabochee_vremya_ky.txt",
]
BLANK_PDF_NAME = "scan_without_text.pdf"
QUESTION_RU = "Сколько платят суточные за границей?"
QUESTION_KY = "Чет өлкөгө иш сапарында суткалык акы канча?"  # about the Russian document
QUESTION_NONE = "Компенсирует ли компания абонемент в спортзал?"  # not in the documents

VIEWPORT = {"width": 1280, "height": 720}
TYPE_DELAY_MS = 55
LONG_WAIT_S = 300

# A visible cursor: Playwright's video does not draw the mouse pointer.
CURSOR_JS = """
(() => {
  const install = () => {
    if (document.getElementById("__demo_cursor")) return;
    const c = document.createElement("div");
    c.id = "__demo_cursor";
    Object.assign(c.style, {
      position: "fixed", left: "640px", top: "360px", width: "20px", height: "20px",
      borderRadius: "50%", background: "rgba(47,91,234,.30)", border: "2px solid rgba(47,91,234,.95)",
      zIndex: "2147483647", pointerEvents: "none", transform: "translate(-50%,-50%)",
      transition: "left .2s ease-out, top .2s ease-out, background .1s",
    });
    document.body.appendChild(c);
    document.addEventListener("mousemove", (e) => {
      c.style.left = e.clientX + "px"; c.style.top = e.clientY + "px";
    }, true);
    document.addEventListener("mousedown", () => { c.style.background = "rgba(47,91,234,.85)"; }, true);
    document.addEventListener("mouseup", () => { c.style.background = "rgba(47,91,234,.30)"; }, true);
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", install);
  else install();
})();
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def blank_pdf(path: Path) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()  # a page with no text layer, like a scan without OCR
    data = doc.tobytes()
    path.write_bytes(data)
    return data


class Recorder:
    """Keeps the timeline: which stretches of the raw video to cut out."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.cuts: list[tuple[float, float]] = []

    def now(self) -> float:
        return time.monotonic() - self.t0

    def cut(self, start: float, end: float) -> None:
        if end - start > 0.3:
            self.cuts.append((start, end))


def start_server(args, data_dir: Path, password: str, port: int, log_path: Path):
    env = dict(os.environ)
    env.update(
        STORAGE_BACKEND=args.backend,
        DATA_DIR=str(data_dir),
        APP_PASSWORD=password,
        SESSION_SECRET=secrets.token_urlsafe(32),
        COOKIE_SECURE="false",
        LOG_LEVEL="WARNING",
        INDEX_BACKEND="numpy",
    )
    if args.no_llm:
        env["LLM_PROVIDER"] = "none"
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "document_search.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"The app exited early; see {log_path}")
        try:
            health = httpx.get(f"{base}/api/v1/health", timeout=5)
            if health.status_code == 200:
                return proc, base, health.json()
        except httpx.HTTPError:
            pass
        time.sleep(1)
    proc.terminate()
    raise SystemExit("The app did not become healthy in time")


def api_client(base: str, password: str) -> httpx.Client:
    client = httpx.Client(base_url=base, timeout=60)
    client.post("/auth/login", json={"password": password}).raise_for_status()
    return client


def glide(page, locator, click: bool = True) -> None:
    """Move the visible cursor to an element, then click it."""
    box = locator.bounding_box()
    if box:
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=12)
        page.wait_for_timeout(250)
    if click:
        locator.click()


def show_query_card(page) -> None:
    page.evaluate(
        "document.querySelectorAll('section.card')[1]"
        ".scrollIntoView({behavior: 'smooth', block: 'start'})"
    )
    page.wait_for_timeout(1000)


def shot(locator, path: Path) -> None:
    """Element screenshot without the demo cursor."""
    page = locator.page
    page.evaluate("document.getElementById('__demo_cursor').style.display = 'none'")
    locator.screenshot(path=str(path))
    page.evaluate("document.getElementById('__demo_cursor').style.display = ''")


def wait_for_answer(page, rec: Recorder) -> None:
    page.wait_for_timeout(1500)  # show the "thinking" message briefly
    start = rec.now()
    page.wait_for_function(
        "() => !document.getElementById('go').disabled", timeout=LONG_WAIT_S * 1000
    )
    rec.cut(start, rec.now() - 0.2)
    page.wait_for_timeout(300)
    show_query_card(page)


def ask(page, rec: Recorder, question: str) -> None:
    show_query_card(page)
    box = page.locator("#query")
    glide(page, box)
    box.fill("")
    box.press_sequentially(question, delay=TYPE_DELAY_MS)
    page.wait_for_timeout(400)
    glide(page, page.locator("#go"))
    wait_for_answer(page, rec)


def run(args) -> dict:
    from playwright.sync_api import sync_playwright

    out_dir = Path(args.out_dir).resolve()
    shots_dir = Path(args.screenshots_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="documind-demo-"))
    data_dir, raw_dir = work / "data", work / "raw"
    data_dir.mkdir()
    password = secrets.token_urlsafe(18)
    pdf_path = work / BLANK_PDF_NAME
    uploads = [p.read_bytes() for p in SAMPLES] + [blank_pdf(pdf_path)]
    our_ids = [compute_doc_id(data) for data in uploads]

    proc, base, health = start_server(args, data_dir, password, free_port(), work / "server.log")
    print("app:", health)
    client = api_client(base, password)
    asks = 0
    try:
        existing = client.get("/api/v1/documents").json()
        if existing and not args.allow_existing:
            raise SystemExit(
                f"The {args.backend} store already holds {len(existing)} documents; "
                "refusing to record over real data (use --allow-existing to override)."
            )

        with sync_playwright() as p:
            browser = p.chromium.launch()
            context = browser.new_context(
                viewport=VIEWPORT,
                record_video_dir=str(raw_dir),
                record_video_size=VIEWPORT,
                locale="ru-RU",
                color_scheme="light",
                bypass_csp=True,  # only for the injected cursor overlay
            )
            context.add_init_script(CURSOR_JS)
            page = context.new_page()
            rec = Recorder()

            # 1. Sign in.
            page.goto(f"{base}/login?lang=ru")
            page.wait_for_timeout(800)
            field = page.locator("input[type=password]")
            glide(page, field)
            field.press_sequentially(password, delay=30)
            glide(page, page.locator("button[type=submit]"))
            page.wait_for_url(f"{base}/", timeout=30000)
            page.wait_for_selector("#status .pill:not([data-i18n])", timeout=30000)
            page.wait_for_timeout(1200)

            # 2. Upload a Russian and a Kyrgyz document, plus a PDF without text.
            with page.expect_file_chooser() as chooser:
                glide(page, page.locator("#drop"))
            chooser.value.set_files([str(p) for p in SAMPLES] + [str(pdf_path)])
            page.wait_for_timeout(1200)
            start = rec.now()
            page.wait_for_function(
                "() => document.querySelectorAll('#docs li.ready').length === 2"
                " && document.querySelectorAll('#docs li.failed').length === 1",
                timeout=LONG_WAIT_S * 1000,
            )
            rec.cut(start, rec.now() - 0.5)
            page.wait_for_timeout(2500)

            # 3. A Russian question; click the citation to jump to the source.
            ask(page, rec, QUESTION_RU)
            asks += 1
            page.wait_for_timeout(1500)
            citation = page.locator("#output .answer a").first
            if citation.count():
                glide(page, citation)
                page.wait_for_timeout(1500)
                shot(page.locator("section.card").nth(1), shots_dir / "answer_with_citations.png")
                page.wait_for_timeout(1000)

            # 4. A Kyrgyz question about the Russian document.
            ask(page, rec, QUESTION_KY)
            asks += 1
            page.wait_for_timeout(3000)
            shot(page.locator("section.card").nth(1), shots_dir / "kyrgyz_answer.png")

            # 5. A question the documents do not answer.
            ask(page, rec, QUESTION_NONE)
            asks += 1
            page.wait_for_timeout(3000)
            shot(page.locator("section.card").nth(1), shots_dir / "refusal.png")

            # 6. Switch the UI to English.
            page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
            page.wait_for_timeout(800)
            select = page.locator("#controls select").first
            glide(page, select, click=False)
            select.select_option("en")
            page.wait_for_timeout(1500)
            shot(page.locator("section.card").first, shots_dir / "documents.png")
            page.wait_for_timeout(2500)
            duration = rec.now()

            raw_video = Path(page.video.path())
            context.close()
            browser.close()
    finally:
        for doc_id in our_ids:
            try:
                client.delete(f"/api/v1/documents/{doc_id}")
            except httpx.HTTPError:
                pass
        left = [d["id"] for d in client.get("/api/v1/documents").json() if d["id"] in our_ids]
        client.close()
        proc.terminate()
        proc.wait(timeout=30)
        print("cleanup: our documents left in the store:", left)

    result = {
        "raw_video": str(raw_video),
        "raw_seconds": round(duration, 1),
        "cuts": [(round(a, 1), round(b, 1)) for a, b in rec.cuts],
        "questions_asked": asks,
        "llm": "none" if args.no_llm else "configured provider",
    }
    result.update(encode(raw_video, rec.cuts, out_dir, args))
    if not args.keep_raw:
        shutil.rmtree(work, ignore_errors=True)
    return result


def _segments(total: float, cuts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    keep, pos = [], 0.0
    for start, end in sorted(cuts):
        if start > pos:
            keep.append((pos, start))
        pos = max(pos, end)
    keep.append((pos, total))
    return [(a, b) for a, b in keep if b - a > 0.1]


def encode(raw: Path, cuts, out_dir: Path, args) -> dict:
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    _, total = imageio_ffmpeg.count_frames_and_secs(str(raw))
    keep = _segments(total, cuts)
    parts = "".join(
        f"[0:v]trim=start={a:.2f}:end={b:.2f},setpts=PTS-STARTPTS[v{i}];"
        for i, (a, b) in enumerate(keep)
    )
    concat = "".join(f"[v{i}]" for i in range(len(keep))) + f"concat=n={len(keep)}:v=1:a=0[out]"
    mp4 = out_dir / "demo.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw),
            "-filter_complex",
            parts + concat,
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-r",
            "25",
            str(mp4),
        ],
        check=True,
    )
    _, mp4_seconds = imageio_ffmpeg.count_frames_and_secs(str(mp4))

    gif = out_dir / "demo.gif"
    for width, fps in [(960, 8), (880, 7), (800, 6), (720, 6), (640, 5)]:
        palette = out_dir / "_palette.png"
        scale = f"fps={fps},scale={width}:-1:flags=lanczos"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4),
                "-vf",
                f"{scale},palettegen=max_colors=128:stats_mode=diff",
                str(palette),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4),
                "-i",
                str(palette),
                "-lavfi",
                f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                str(gif),
            ],
            check=True,
        )
        palette.unlink(missing_ok=True)
        if gif.stat().st_size <= args.max_gif_mb * 1024 * 1024:
            break
    return {
        "mp4": str(mp4),
        "mp4_mb": round(mp4.stat().st_size / 1e6, 2),
        "mp4_seconds": round(mp4_seconds, 1),
        "gif": str(gif),
        "gif_mb": round(gif.stat().st_size / 1e6, 2),
        "gif_width_fps": (width, fps),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", choices=["postgres", "file"], default="postgres")
    parser.add_argument("--no-llm", action="store_true", help="LLM_PROVIDER=none (free dry run)")
    parser.add_argument("--out-dir", default=str(ROOT / "docs/demo"))
    parser.add_argument("--screenshots-dir", default=str(ROOT / "docs/screenshots"))
    parser.add_argument("--max-gif-mb", type=float, default=7.5)
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--keep-raw", action="store_true", help="keep the raw video and logs")
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
