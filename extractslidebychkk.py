import os
import re
import time
import uuid
import shutil
import tempfile
from pathlib import Path

import cv2
import img2pdf
import numpy as np
import streamlit as st
import yt_dlp
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity as ssim

# -----------------------------------------------------------------------------
# ตั้งค่าหน้าเว็บ
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="YouTube to Study Sheet PDF",
    page_icon="📄",
    layout="wide",
)


# -----------------------------------------------------------------------------
# ฟังก์ชันจัดการไฟล์ พาธภาษาไทย และเวลา
# -----------------------------------------------------------------------------
def is_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def get_safe_work_dir() -> Path:
    """สร้างโฟลเดอร์พักไฟล์ที่เป็น ASCII ล้วน เพื่อให้ OpenCV เปิดวิดีโอได้เสมอ"""
    session_id = uuid.uuid4().hex[:10]
    candidates = [
        Path(tempfile.gettempdir()) / "yt2pdf_workspace",
        Path.cwd() / "_yt2pdf_cache",
    ]
    if os.name == "nt":
        drive = Path.cwd().drive or "C:"
        candidates.append(Path(f"{drive}\\yt2pdf_temp"))

    for root in candidates:
        if is_ascii(str(root)):
            try:
                base_dir = root / session_id
                base_dir.mkdir(parents=True, exist_ok=True)
                return base_dir
            except OSError:
                continue

    base_dir = Path(tempfile.gettempdir()) / "yt2pdf_workspace" / session_id
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def cleanup_dir(path_str: str | None) -> None:
    if path_str and os.path.exists(path_str):
        shutil.rmtree(path_str, ignore_errors=True)


def safe_unlink(path: Path | None) -> None:
    if path and path.exists():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def sanitize_filename(name: str, max_len: int = 80) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|\r\n]+', "_", name).strip()
    return cleaned[:max_len].strip() or "study_sheet"


def parse_time_to_sec(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 1:
        return max(0.0, nums[0])
    if len(nums) == 2:
        return max(0.0, nums[0] * 60 + nums[1])
    if len(nums) == 3:
        return max(0.0, nums[0] * 3600 + nums[1] * 60 + nums[2])
    return None


def format_sec(sec: float) -> str:
    sec_int = max(0, int(sec))
    h = sec_int // 3600
    m = (sec_int % 3600) // 60
    s = sec_int % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def save_bgr_image(path: Path, bgr: np.ndarray, quality: int = 95) -> None:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        path.write_bytes(buf.tobytes())


def load_bgr_image(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def verify_video_readable(video_path: Path) -> bool:
    """ทดสอบว่า OpenCV สามารถเปิดและอ่านเฟรมแรกของวิดีโอได้จริงหรือไม่"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return False
    ret, frame = cap.read()
    cap.release()
    return bool(ret and frame is not None)


# -----------------------------------------------------------------------------
# ขั้นที่ 1: ดาวน์โหลดวิดีโอ MP4 (H.264) พร้อมระบบสลับโหมดแก้ 403 อัตโนมัติ
# -----------------------------------------------------------------------------
def _run_ytdlp_download(
    url: str,
    work_dir: Path,
    fmt: str,
    progress_bar,
    status_box,
    label: str,
    cookie_path: Path | None = None,
    player_clients: list[str] | None = None,
) -> tuple[Path, str, float]:
    for old_file in work_dir.glob("source_video.*"):
        safe_unlink(old_file)

    last_update = [0.0]

    def progress_hook(d: dict) -> None:
        now = time.time()
        if d.get("status") == "downloading":
            if now - last_update[0] < 0.25:
                return
            last_update[0] = now
            downloaded = d.get("downloaded_bytes") or 0
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            speed = d.get("speed") or 0
            speed_mb = speed / (1024 * 1024)
            if total > 0:
                ratio = min(1.0, downloaded / total)
                progress_bar.progress(ratio)
                status_box.info(
                    f"{label} {ratio * 100:.1f}% "
                    f"({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB | {speed_mb:.1f} MB/s)"
                )
            else:
                status_box.info(
                    f"{label} {downloaded / 1e6:.1f} MB ({speed_mb:.1f} MB/s)"
                )
        elif d.get("status") == "finished":
            progress_bar.progress(1.0)
            status_box.info("ดาวน์โหลดเสร็จสิ้น กำลังตรวจสอบความสมบูรณ์ของไฟล์วิดีโอ...")

    ydl_opts: dict = {
        "format": fmt,
        "outtmpl": str(work_dir / "source_video.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "geo_bypass": True,
        "source_address": "0.0.0.0",  # บังคับ IPv4 ลดโอกาสโดน YouTube บล็อก 403 บนเซิร์ฟเวอร์คลาวด์
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            )
        },
        "progress_hooks": [progress_hook],
    }

    if player_clients:
        ydl_opts["extractor_args"] = {
            "youtube": {
                "player_client": player_clients,
            }
        }

    if cookie_path and cookie_path.exists():
        ydl_opts["cookiefile"] = str(cookie_path)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if not info:
            raise RuntimeError("ไม่สามารถดึงข้อมูลวิดีโอจากลิงก์นี้ได้")
        title = info.get("title") or "YouTube_Lecture"
        duration = float(info.get("duration") or 0.0)

    candidates = [
        p
        for p in work_dir.glob("source_video.*")
        if p.suffix.lower() not in {".part", ".ytdl", ".temp"}
    ]
    if not candidates:
        raise FileNotFoundError("ไม่พบไฟล์วิดีโอหลังจากดาวน์โหลด กรุณาตรวจสอบลิงก์อีกครั้ง")

    return candidates[0], title, duration


def download_youtube_video(
    url: str,
    work_dir: Path,
    max_height: int,
    progress_bar,
    status_box,
    cookie_path: Path | None = None,
) -> tuple[Path, str, float]:
    fmt_primary = (
        f"bestvideo[height<={max_height}][ext=mp4][vcodec^=avc1]/"
        f"best[height<={max_height}][ext=mp4][vcodec^=avc1]/"
        f"bestvideo[height<={max_height}][vcodec^=avc1]/"
        f"bestvideo[height<={max_height}][ext=mp4][vcodec!^=av01]/"
        f"best[height<={max_height}][ext=mp4]/"
        f"best[ext=mp4]"
    )
    fmt_fallback = "best[ext=mp4][vcodec^=avc1]/18/best[ext=mp4]/best"

    # เลือกลำดับไคลเอนต์ที่เข้ากันได้ดีกับกรณีมี/ไม่มี cookies.txt
    if cookie_path and cookie_path.exists():
        profiles = [
            ("กำลังดาวน์โหลดวิดีโอ (TV/Web + Cookies)...", ["tv", "web"]),
            ("กำลังลองโหมดสำรอง (MWeb + Cookies)...", ["mweb", "web"]),
            ("กำลังลองโหมดมาตรฐาน...", None),
        ]
    else:
        profiles = [
            ("กำลังดาวน์โหลดวิดีโอ (TV/Android)...", ["tv", "android", "web"]),
            ("กำลังลองโหมดสำรอง (MWeb/iOS)...", ["mweb", "ios"]),
            ("กำลังลองโหมดมาตรฐาน...", None),
        ]

    last_error: Exception | None = None
    video_path: Path | None = None
    title = "YouTube_Lecture"
    duration = 0.0
    working_clients: list[str] | None = None

    for idx, (label, clients) in enumerate(profiles):
        try:
            if idx > 0:
                progress_bar.progress(0.0)
                status_box.warning(f"โหมดก่อนหน้าติดบล็อก YouTube {label}")
            video_path, title, duration = _run_ytdlp_download(
                url=url,
                work_dir=work_dir,
                fmt=fmt_primary,
                progress_bar=progress_bar,
                status_box=status_box,
                label=label,
                cookie_path=cookie_path,
                player_clients=clients,
            )
            working_clients = clients
            break
        except yt_dlp.utils.DownloadError as e:
            last_error = e
            continue

    if video_path is None:
        if last_error is not None:
            raise last_error
        raise RuntimeError("ไม่สามารถดาวน์โหลดวิดีโอจากลิงก์นี้ได้")

    if verify_video_readable(video_path):
        return video_path, title, duration

    status_box.warning("ไฟล์วิดีโอรอบแรกไม่รองรับการสแกน กำลังสลับไปโหลดไฟล์ MP4 มาตรฐานให้อัตโนมัติ...")
    progress_bar.progress(0.0)
    safe_unlink(video_path)

    video_path, title, duration = _run_ytdlp_download(
        url=url,
        work_dir=work_dir,
        fmt=fmt_fallback,
        progress_bar=progress_bar,
        status_box=status_box,
        label="กำลังดาวน์โหลดวิดีโอโหมดมาตรฐาน...",
        cookie_path=cookie_path,
        player_clients=working_clients,
    )

    if not verify_video_readable(video_path):
        raise RuntimeError(
            f"ไม่สามารถเปิดอ่านไฟล์วิดีโอได้ ({video_path.name}) "
            "กรุณาลองใหม่อีกครั้งหรือปรับความละเอียดเป็น 720p"
        )

    return video_path, title, duration


# -----------------------------------------------------------------------------
# ขั้นที่ 2: สแกนข้ามเฟรมและคัดแยกหน้าจอที่ไม่ซ้ำ (รองรับคลิปยาวหลายชั่วโมง)
# -----------------------------------------------------------------------------
def to_small_gray(bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def is_blank_screen(gray: np.ndarray) -> bool:
    return float(np.std(gray)) < 8.0


def sharpness_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def save_extracted_item(
    frames_dir: Path,
    thumbs_dir: Path,
    idx: int,
    bgr: np.ndarray,
    sec: float,
) -> dict:
    item_id = f"f_{idx:04d}"
    full_path = frames_dir / f"{item_id}.jpg"
    thumb_path = thumbs_dir / f"{item_id}.jpg"

    save_bgr_image(full_path, bgr, quality=95)

    h, w = bgr.shape[:2]
    thumb_w = 480
    thumb_h = max(1, int(h * (thumb_w / w)))
    thumb = cv2.resize(bgr, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
    save_bgr_image(thumb_path, thumb, quality=80)

    return {
        "id": item_id,
        "full_path": str(full_path),
        "thumb_path": str(thumb_path),
        "time_sec": sec,
        "time_str": format_sec(sec),
    }


def extract_unique_frames(
    video_path: Path,
    work_dir: Path,
    fallback_duration: float,
    interval_sec: float,
    similarity_threshold: float,
    capture_mode: str,
    start_sec: float | None,
    end_sec: float | None,
    max_frames: int,
    progress_bar,
    status_box,
) -> tuple[list[dict], bool]:
    frames_dir = work_dir / "frames"
    thumbs_dir = work_dir / "thumbs"
    frames_dir.mkdir(exist_ok=True)
    thumbs_dir.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"ไม่สามารถเปิดไฟล์วิดีโอเพื่อสแกนได้: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if total_frames > 0 else fallback_duration
    if duration <= 0:
        cap.release()
        raise RuntimeError("ไม่สามารถอ่านความยาวของวิดีโอได้")

    scan_start = max(0.0, start_sec if start_sec is not None else 0.0)
    scan_end = min(duration, end_sec if end_sec is not None else duration)
    if scan_end <= scan_start:
        scan_end = duration

    total_span = max(1.0, scan_end - scan_start)
    dedup_threshold = min(0.96, similarity_threshold + 0.03)

    slides: list[dict] = []
    reached_limit = False

    last_saved_small: np.ndarray | None = None
    candidate_bgr: np.ndarray | None = None
    candidate_small: np.ndarray | None = None
    candidate_time: float = 0.0
    candidate_sharp: float = 0.0
    scene_anchor_small: np.ndarray | None = None

    t = scan_start
    fail_streak = 0
    last_ui_update = 0.0

    try:
        while t <= scan_end:
            target_frame = int(t * fps)
            if total_frames > 0 and target_frame >= total_frames:
                break

            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame = cap.read()

            if not ret or frame is None:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ret, frame = cap.read()

            if not ret or frame is None:
                fail_streak += 1
                if fail_streak >= 8:
                    break
                t += interval_sec
                continue
            fail_streak = 0

            small_gray = to_small_gray(frame)
            if not is_blank_screen(small_gray):
                sharp = sharpness_score(small_gray)

                if capture_mode == "smart":
                    if candidate_bgr is None:
                        candidate_bgr = frame.copy()
                        candidate_small = small_gray
                        candidate_time = t
                        candidate_sharp = sharp
                        scene_anchor_small = small_gray
                    else:
                        step_sim = float(ssim(candidate_small, small_gray, data_range=255))
                        drift_sim = float(ssim(scene_anchor_small, small_gray, data_range=255))

                        if step_sim < similarity_threshold:
                            should_save = (
                                last_saved_small is None
                                or float(ssim(last_saved_small, candidate_small, data_range=255)) < dedup_threshold
                            )
                            if should_save:
                                slides.append(
                                    save_extracted_item(
                                        frames_dir, thumbs_dir, len(slides) + 1, candidate_bgr, candidate_time
                                    )
                                )
                                last_saved_small = candidate_small

                            candidate_bgr = frame.copy()
                            candidate_small = small_gray
                            candidate_time = t
                            candidate_sharp = sharp
                            scene_anchor_small = small_gray

                        elif drift_sim < max(0.50, similarity_threshold - 0.12) and step_sim >= 0.94:
                            should_save = (
                                last_saved_small is None
                                or float(ssim(last_saved_small, candidate_small, data_range=255)) < dedup_threshold
                            )
                            if should_save:
                                slides.append(
                                    save_extracted_item(
                                        frames_dir, thumbs_dir, len(slides) + 1, candidate_bgr, candidate_time
                                    )
                                )
                                last_saved_small = candidate_small
                            scene_anchor_small = small_gray
                            candidate_bgr = frame.copy()
                            candidate_small = small_gray
                            candidate_time = t
                            candidate_sharp = sharp
                        else:
                            if sharp >= candidate_sharp * 0.80:
                                candidate_bgr = frame.copy()
                                candidate_small = small_gray
                                candidate_time = t
                                candidate_sharp = sharp
                else:
                    if last_saved_small is None:
                        slides.append(
                            save_extracted_item(frames_dir, thumbs_dir, len(slides) + 1, frame, t)
                        )
                        last_saved_small = small_gray
                    else:
                        sim = float(ssim(last_saved_small, small_gray, data_range=255))
                        if sim < similarity_threshold:
                            slides.append(
                                save_extracted_item(frames_dir, thumbs_dir, len(slides) + 1, frame, t)
                            )
                            last_saved_small = small_gray

            if len(slides) >= max_frames:
                reached_limit = True
                break

            now = time.time()
            if now - last_ui_update >= 0.25:
                last_ui_update = now
                ratio = min(1.0, (t - scan_start) / total_span)
                progress_bar.progress(ratio)
                status_box.info(
                    f"กำลังสแกนคลิป {format_sec(t)} / {format_sec(scan_end)} | แคปได้แล้ว {len(slides)} หน้า"
                )

            t += interval_sec

        if capture_mode == "smart" and candidate_bgr is not None and not reached_limit:
            should_save = (
                last_saved_small is None
                or float(ssim(last_saved_small, candidate_small, data_range=255)) < dedup_threshold
            )
            if should_save:
                slides.append(
                    save_extracted_item(frames_dir, thumbs_dir, len(slides) + 1, candidate_bgr, candidate_time)
                )

    finally:
        cap.release()

    progress_bar.progress(1.0)
    return slides, reached_limit


# -----------------------------------------------------------------------------
# ขั้นที่ 3: ปรับภาพคมชัดและโหมดพื้นดำเป็นพื้นขาว (รักษาสีปากกาไฮไลต์)
# -----------------------------------------------------------------------------
def enhance_bgr_image(
    bgr: np.ndarray,
    invert_mode: str,
    auto_contrast: bool,
    sharpen: bool,
) -> np.ndarray:
    img = bgr.copy()

    do_invert = False
    if invert_mode == "always":
        do_invert = True
    elif invert_mode == "auto":
        gray_mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        do_invert = gray_mean < 110.0

    if do_invert:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.bitwise_not(l_ch)
        img = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    if auto_contrast:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    if sharpen:
        blurred = cv2.GaussianBlur(img, (0, 0), 1.4)
        img = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)

    return img


def draw_timestamp_badge(bgr: np.ndarray, time_str: str) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, w / 1920.0 * 0.8)
    thickness = max(1, int(scale * 2))
    (tw, th), _ = cv2.getTextSize(time_str, font, scale, thickness)

    pad_x, pad_y = 12, 8
    x2 = w - 16
    y2 = h - 16
    x1 = max(0, x2 - tw - pad_x * 2)
    y1 = max(0, y2 - th - pad_y * 2)

    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)
    cv2.putText(
        out,
        time_str,
        (x1 + pad_x, y2 - pad_y),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return out


# -----------------------------------------------------------------------------
# ขั้นที่ 4: จัดหน้าและส่งออกเป็น PDF พร้อมเก็บภาพหน้าที่ทำเสร็จแล้วไว้ตรวจเช็ก
# -----------------------------------------------------------------------------
def paste_fit_pil(canvas: Image.Image, img: Image.Image, box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    ratio = min(box_w / img.width, box_h / img.height)
    new_w = max(1, int(img.width * ratio))
    new_h = max(1, int(img.height * ratio))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    px = x1 + (box_w - new_w) // 2
    py = y1 + (box_h - new_h) // 2
    canvas.paste(resized, (px, py))


def build_pdf(
    selected_slides: list[dict],
    work_dir: Path,
    layout_mode: str,
    invert_mode: str,
    auto_contrast: bool,
    sharpen: bool,
    add_timestamp: bool,
    progress_bar,
) -> tuple[bytes, list[str]]:
    pdf_pages_dir = work_dir / "finished_pages"
    if pdf_pages_dir.exists():
        shutil.rmtree(pdf_pages_dir, ignore_errors=True)
    pdf_pages_dir.mkdir(exist_ok=True)

    page_paths: list[str] = []
    total = len(selected_slides)

    def get_processed_pil(item: dict) -> Image.Image:
        bgr = load_bgr_image(Path(item["full_path"]))
        if bgr is None:
            raise RuntimeError(f"ไม่พบไฟล์ภาพ {item['id']}")
        bgr = enhance_bgr_image(bgr, invert_mode, auto_contrast, sharpen)
        if add_timestamp:
            bgr = draw_timestamp_badge(bgr, item["time_str"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    if layout_mode == "full":
        for i, item in enumerate(selected_slides):
            pil_img = get_processed_pil(item)
            out_path = pdf_pages_dir / f"page_{i:04d}.jpg"
            pil_img.save(out_path, "JPEG", quality=92, optimize=True)
            page_paths.append(str(out_path))
            progress_bar.progress((i + 1) / total)

    elif layout_mode == "a4_landscape_1":
        W, H, M = 2339, 1654, 70
        for i, item in enumerate(selected_slides):
            pil_img = get_processed_pil(item)
            canvas = Image.new("RGB", (W, H), (255, 255, 255))
            paste_fit_pil(canvas, pil_img, (M, M, W - M, H - M))
            out_path = pdf_pages_dir / f"page_{i:04d}.jpg"
            canvas.save(out_path, "JPEG", quality=92, optimize=True)
            page_paths.append(str(out_path))
            progress_bar.progress((i + 1) / total)

    elif layout_mode == "a4_portrait_2":
        W, H, M, GAP = 1654, 2339, 75, 60
        half_h = (H - 2 * M - GAP) // 2
        boxes = [
            (M, M, W - M, M + half_h),
            (M, M + half_h + GAP, W - M, H - M),
        ]
        page_idx = 0
        for i in range(0, total, 2):
            canvas = Image.new("RGB", (W, H), (255, 255, 255))
            for slot in range(2):
                if i + slot < total:
                    pil_img = get_processed_pil(selected_slides[i + slot])
                    paste_fit_pil(canvas, pil_img, boxes[slot])
                    progress_bar.progress(min(1.0, (i + slot + 1) / total))
            out_path = pdf_pages_dir / f"page_{page_idx:04d}.jpg"
            canvas.save(out_path, "JPEG", quality=92, optimize=True)
            page_paths.append(str(out_path))
            page_idx += 1

    elif layout_mode == "a4_portrait_notes":
        W, H, M = 1654, 2339, 80
        slide_bottom = int(H * 0.48)
        for i, item in enumerate(selected_slides):
            pil_img = get_processed_pil(item)
            canvas = Image.new("RGB", (W, H), (255, 255, 255))
            paste_fit_pil(canvas, pil_img, (M, M, W - M, slide_bottom))

            draw = ImageDraw.Draw(canvas)
            y = slide_bottom + 75
            while y < H - M:
                draw.line([(M, y), (W - M, y)], fill=(215, 215, 215), width=2)
                y += 72

            out_path = pdf_pages_dir / f"page_{i:04d}.jpg"
            canvas.save(out_path, "JPEG", quality=92, optimize=True)
            page_paths.append(str(out_path))
            progress_bar.progress((i + 1) / total)

    pdf_bytes = img2pdf.convert(page_paths)
    return pdf_bytes, page_paths


# -----------------------------------------------------------------------------
# ส่วนติดต่อผู้ใช้ (Streamlit UI) — ใช้ st.session_state["..."] ป้องกันชื่อชน
# -----------------------------------------------------------------------------
if "work_dir" not in st.session_state:
    st.session_state["work_dir"] = None
if "extracted_slides" not in st.session_state:
    st.session_state["extracted_slides"] = []
if "video_title" not in st.session_state:
    st.session_state["video_title"] = ""
if "pdf_bytes" not in st.session_state:
    st.session_state["pdf_bytes"] = None
if "finished_preview_paths" not in st.session_state:
    st.session_state["finished_preview_paths"] = []

st.title("📄 YouTube to Study Sheet PDF")
st.caption("วางลิงก์คลิปติว YouTube ดึงหน้าสไลด์/กระดานคมชัด คัดรูปที่ไม่ต้องการออก แล้วส่งออกเป็นไฟล์ PDF ฟรี 100%")

# --- แถบตั้งค่าด้านข้าง ---
with st.sidebar:
    st.header("⚙️ ตั้งค่าการดึงภาพ")

    max_height = st.selectbox(
        "ความละเอียดวิดีโอสูงสุด",
        options=[720, 1080],
        index=0,
        help="แนะนำ 720p สำหรับใช้งานผ่านเว็บ Streamlit Cloud เพื่อความไวและไม่กิน RAM เกินกำหนด (รันในคอมเลือก 1080p ได้เต็มที่)",
    )

    capture_mode_label = st.radio(
        "รูปแบบคลิปติว",
        options=[
            "เขียนสด / iPad / สไลด์มีอนิเมชัน (แนะนำ)",
            "สไลด์เปลี่ยนหน้าชัดเจน",
        ],
        index=0,
        help="โหมดแนะนำจะรอเก็บเฟรมที่เขียนเสร็จก่อนเปลี่ยนหน้า เพื่อไม่ให้ได้รูปตอนเพิ่งเขียนครึ่งหน้า",
    )
    capture_mode = "smart" if "แนะนำ" in capture_mode_label else "slide"

    interval_sec = st.slider(
        "ระยะห่างการสแกน (วินาที)",
        min_value=1.0,
        max_value=10.0,
        value=3.0,
        step=0.5,
        help="คลิปยาว 2-3 ชม. แนะนำ 3-5 วินาที จะสแกนจบไวมาก",
    )

    similarity_threshold = st.slider(
        "ความไวในการจับเปลี่ยนหน้า",
        min_value=0.70,
        max_value=0.96,
        value=0.88,
        step=0.01,
        help="ค่ายิ่งสูง ยิ่งจับความเปลี่ยนแปลงเล็กๆ ได้ไว (ถ้าได้รูปซ้ำเยอะให้ลดค่านี้ลง)",
    )

    max_frames = st.number_input(
        "จำนวนหน้าสูงสุดที่อนุญาต (กันไฟล์ล้น)",
        min_value=20,
        max_value=600,
        value=250,
        step=10,
    )

    st.divider()
    st.subheader("⏱️ กำหนดช่วงเวลา (ไม่บังคับ)")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        start_time_str = st.text_input("เริ่ม (เช่น 05:00)", value="")
    with col_t2:
        end_time_str = st.text_input("จบ (เช่น 01:30:00)", value="")

    with st.expander("🍪 cookies.txt (แนะนำสำหรับใช้งานบนเว็บ)"):
        cookie_file = st.file_uploader("อัปโหลด cookies.txt", type=["txt"])

    st.divider()
    if st.button("🗑️ ล้างข้อมูลทั้งหมด / เริ่มใหม่", use_container_width=True):
        cleanup_dir(st.session_state["work_dir"])
        st.session_state["work_dir"] = None
        st.session_state["extracted_slides"] = []
        st.session_state["video_title"] = ""
        st.session_state["pdf_bytes"] = None
        st.session_state["finished_preview_paths"] = []
        for k in list(st.session_state.keys()):
            if k.startswith("sel_"):
                del st.session_state[k]
        st.rerun()

# --- ช่องใส่ลิงก์ YouTube ---
url_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
with url_col:
    yt_url = st.text_input(
        "วางลิงก์ YouTube ที่นี่",
        placeholder="https://www.youtube.com/watch?v=...",
    )
with btn_col:
    start_btn = st.button("🚀 เริ่มดึงสไลด์", type="primary", use_container_width=True)

if start_btn:
    if not yt_url.strip():
        st.warning("กรุณาวางลิงก์ YouTube ก่อนครับ")
    else:
        cleanup_dir(st.session_state["work_dir"])
        for k in list(st.session_state.keys()):
            if k.startswith("sel_"):
                del st.session_state[k]
        st.session_state["extracted_slides"] = []
        st.session_state["pdf_bytes"] = None
        st.session_state["finished_preview_paths"] = []

        work_dir = get_safe_work_dir()
        st.session_state["work_dir"] = str(work_dir)

        progress_bar = st.progress(0.0)
        status_box = st.empty()
        video_path: Path | None = None
        cookie_path: Path | None = None

        try:
            start_s = parse_time_to_sec(start_time_str)
            end_s = parse_time_to_sec(end_time_str)

            if cookie_file is not None:
                cookie_path = work_dir / "cookies.txt"
                cookie_path.write_bytes(cookie_file.getvalue())

            video_path, title, duration = download_youtube_video(
                url=yt_url.strip(),
                work_dir=work_dir,
                max_height=max_height,
                progress_bar=progress_bar,
                status_box=status_box,
                cookie_path=cookie_path,
            )

            progress_bar.progress(0.0)
            slides, reached_limit = extract_unique_frames(
                video_path=video_path,
                work_dir=work_dir,
                fallback_duration=duration,
                interval_sec=interval_sec,
                similarity_threshold=similarity_threshold,
                capture_mode=capture_mode,
                start_sec=start_s,
                end_sec=end_s,
                max_frames=int(max_frames),
                progress_bar=progress_bar,
                status_box=status_box,
            )

            safe_unlink(video_path)
            safe_unlink(cookie_path)

            st.session_state["video_title"] = title
            st.session_state["extracted_slides"] = slides
            for slide in slides:
                st.session_state[f"sel_{slide['id']}"] = True

            status_box.success(f"สแกนเสร็จสมบูรณ์! ดึงภาพได้ทั้งหมด {len(slides)} หน้าจากคลิป: {title}")
            if reached_limit:
                st.warning(
                    f"หยุดสแกนอัตโนมัติเนื่องจากครบเพดาน {max_frames} หน้า "
                    "(หากได้ภาพซ้ำเยอะ ให้ลดค่า 'ความไวในการจับเปลี่ยนหน้า' แล้วลองใหม่)"
                )

        except yt_dlp.utils.DownloadError as e:
            cleanup_dir(str(work_dir))
            st.session_state["work_dir"] = None
            status_box.error(
                "ดาวน์โหลดวิดีโอไม่สำเร็จ (YouTube บล็อก IP เซิร์ฟเวอร์ หรือคลิปติดจำกัดสิทธิ์ "
                "แนะนำให้อัปโหลดไฟล์ cookies.txt สดใหม่ที่แถบด้านซ้ายแล้วลองอีกครั้ง)"
            )
            st.exception(e)
        except Exception as e:
            safe_unlink(video_path)
            safe_unlink(cookie_path)
            status_box.error(f"เกิดข้อผิดพลาด: {e}")


# -----------------------------------------------------------------------------
# ส่วนที่ 1: แสดงภาพทั้งหมดที่สแกนได้ เพื่อให้คัดเลือกหน้าเอกสาร
# -----------------------------------------------------------------------------
slides_list = st.session_state["extracted_slides"]
if slides_list:
    selected_slides = [
        sl for sl in slides_list if st.session_state.get(f"sel_{sl['id']}", True)
    ]

    st.divider()
    st.subheader(f"🖼️ 1. ตรวจเช็กและคัดเลือกสไลด์ ({len(selected_slides)} / {len(slides_list)} หน้าที่เลือก)")
    st.caption("ติ๊กถูกออกสำหรับหน้าที่ไม่ต้องการ (เช่น หน้าพูดคุย หรือรูปซ้ำ)")

    ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 3])
    with ctrl1:
        if st.button("✅ เลือกทั้งหมด", use_container_width=True):
            for sl in slides_list:
                st.session_state[f"sel_{sl['id']}"] = True
            st.session_state["pdf_bytes"] = None
            st.session_state["finished_preview_paths"] = []
            st.rerun()
    with ctrl2:
        if st.button("⬜ ยกเลิกทั้งหมด", use_container_width=True):
            for sl in slides_list:
                st.session_state[f"sel_{sl['id']}"] = False
            st.session_state["pdf_bytes"] = None
            st.session_state["finished_preview_paths"] = []
            st.rerun()

    per_page = 24
    total_pages = max(1, (len(slides_list) + per_page - 1) // per_page)
    with ctrl3:
        if total_pages > 1:
            current_page = st.number_input(
                f"ชุดหน้าที่แสดง (ทั้งหมด {total_pages} ชุด)",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
            )
        else:
            current_page = 1

    start_idx = (current_page - 1) * per_page
    page_slides = slides_list[start_idx : start_idx + per_page]

    cols = st.columns(4)
    for idx, slide in enumerate(page_slides):
        with cols[idx % 4]:
            st.image(slide["thumb_path"], use_container_width=True)
            chk_key = f"sel_{slide['id']}"
            if chk_key not in st.session_state:
                st.session_state[chk_key] = True
            st.checkbox(
                f"สไลด์ที่ {start_idx + idx + 1} ({slide['time_str']})",
                key=chk_key,
            )

    # -------------------------------------------------------------------------
    # ส่วนที่ 2: ตั้งค่าความคมชัดและจัดหน้า PDF
    # -------------------------------------------------------------------------
    st.divider()
    st.subheader("📑 2. ตั้งค่าความคมชัดและจัดหน้า PDF")

    opt1, opt2 = st.columns(2)
    with opt1:
        layout_label = st.selectbox(
            "รูปแบบหน้ากระดาษ PDF",
            options=[
                "เต็มหน้าพอดีภาพ (เหมาะอ่านบน iPad/จอ)",
                "A4 แนวนอน (1 สไลด์/หน้า)",
                "A4 แนวตั้ง (2 สไลด์/หน้า พร้อมปริ้นท์)",
                "A4 แนวตั้ง (1 สไลด์ + เส้นจดโน้ตด้านล่าง)",
            ],
            index=0,
        )
        layout_map = {
            "เต็มหน้าพอดีภาพ (เหมาะอ่านบน iPad/จอ)": "full",
            "A4 แนวนอน (1 สไลด์/หน้า)": "a4_landscape_1",
            "A4 แนวตั้ง (2 สไลด์/หน้า พร้อมปริ้นท์)": "a4_portrait_2",
            "A4 แนวตั้ง (1 สไลด์ + เส้นจดโน้ตด้านล่าง)": "a4_portrait_notes",
        }
        layout_mode = layout_map[layout_label]

        invert_label = st.selectbox(
            "โหมดสไลด์พื้นดำ / กระดานดำ (ประหยัดหมึก)",
            options=[
                "ไม่สลับสี (ใช้สีต้นฉบับ)",
                "สลับอัตโนมัติเฉพาะหน้าพื้นดำเป็นพื้นขาว",
                "สลับเป็นพื้นขาวทุกหน้า",
            ],
            index=0,
        )
        invert_map = {
            "ไม่สลับสี (ใช้สีต้นฉบับ)": "none",
            "สลับอัตโนมัติเฉพาะหน้าพื้นดำเป็นพื้นขาว": "auto",
            "สลับเป็นพื้นขาวทุกหน้า": "always",
        }
        invert_mode = invert_map[invert_label]

    with opt2:
        auto_contrast = st.checkbox("ปรับ Contrast ให้ตัวหนังสือชัดขึ้น (CLAHE)", value=True)
        sharpen = st.checkbox("เร่งความคมขอบตัวอักษร (Unsharp Mask)", value=True)
        add_timestamp = st.checkbox("แปะเวลาคลิป (Timestamp) มุมขวาล่างทุกหน้า", value=True)

    # พรีวิวเปรียบเทียบก่อน-หลังปรับภาพ (เลือกดูสไลด์ไหนก็ได้)
    if selected_slides:
        with st.expander("🔍 ดูตัวอย่างภาพก่อน–หลังปรับความคมชัด (เลือกดูได้ทุกสไลด์)", expanded=True):
            sample_idx = st.slider(
                "เลือกสไลด์ที่ต้องการดูตัวอย่าง",
                min_value=1,
                max_value=len(selected_slides),
                value=1,
                step=1,
            )
            sample_item = selected_slides[sample_idx - 1]
            raw_bgr = load_bgr_image(Path(sample_item["full_path"]))
            if raw_bgr is not None:
                enh_bgr = enhance_bgr_image(raw_bgr, invert_mode, auto_contrast, sharpen)
                if add_timestamp:
                    enh_bgr = draw_timestamp_badge(enh_bgr, sample_item["time_str"])
                p1, p2 = st.columns(2)
                with p1:
                    st.caption(f"ต้นฉบับจากคลิป (เวลา {sample_item['time_str']})")
                    st.image(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
                with p2:
                    st.caption("หลังปรับแต่งความคมชัด")
                    st.image(cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    if st.button(
        f"⚡ สร้างเอกสาร PDF ({len(selected_slides)} สไลด์ที่เลือก)",
        type="primary",
        use_container_width=True,
        disabled=(len(selected_slides) == 0),
    ):
        pdf_prog = st.progress(0.0)
        with st.spinner("กำลังปรับความคมชัดและจัดหน้า PDF..."):
            pdf_bytes, finished_paths = build_pdf(
                selected_slides=selected_slides,
                work_dir=Path(st.session_state["work_dir"]),
                layout_mode=layout_mode,
                invert_mode=invert_mode,
                auto_contrast=auto_contrast,
                sharpen=sharpen,
                add_timestamp=add_timestamp,
                progress_bar=pdf_prog,
            )
            st.session_state["pdf_bytes"] = pdf_bytes
            st.session_state["finished_preview_paths"] = finished_paths
        st.success(f"สร้างไฟล์ PDF เสร็จสมบูรณ์! (ทั้งหมด {len(finished_paths)} หน้ากระดาษ)")

    # -------------------------------------------------------------------------
    # ส่วนที่ 3: แสดงหน้าที่จัดทำเสร็จแล้วให้ตรวจเช็ก + ปุ่มดาวน์โหลด PDF
    # -------------------------------------------------------------------------
    finished_paths = st.session_state["finished_preview_paths"]
    if st.session_state["pdf_bytes"] and finished_paths:
        st.divider()
        st.subheader(f"✅ 3. ตรวจเช็กหน้าที่ทำเสร็จแล้ว ({len(finished_paths)} หน้าพร้อมลง PDF)")
        st.caption("ภาพด้านล่างคือหน้าตาจริงของเอกสาร PDF หลังจัดหน้าและปรับความคมชัดแล้ว หากต้องการแก้ไขให้ปรับตั้งค่าด้านบนแล้วกดสร้างใหม่")

        safe_name = sanitize_filename(st.session_state["video_title"]) + ".pdf"
        st.download_button(
            label=f"⬇️ ดาวน์โหลดไฟล์ {safe_name} ({len(finished_paths)} หน้า)",
            data=st.session_state["pdf_bytes"],
            file_name=safe_name,
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

        fin_per_page = 12
        fin_total_sets = max(1, (len(finished_paths) + fin_per_page - 1) // fin_per_page)
        if fin_total_sets > 1:
            fin_set = st.number_input(
                f"เลือกชุดหน้าเอกสารที่ต้องการตรวจเช็ก (ทั้งหมด {fin_total_sets} ชุด)",
                min_value=1,
                max_value=fin_total_sets,
                value=1,
                step=1,
            )
        else:
            fin_set = 1

        fin_start = (fin_set - 1) * fin_per_page
        fin_slice = finished_paths[fin_start : fin_start + fin_per_page]

        fin_cols = st.columns(3)
        for idx, p_str in enumerate(fin_slice):
            if os.path.exists(p_str):
                with fin_cols[idx % 3]:
                    st.image(
                        p_str,
                        caption=f"หน้าที่ {fin_start + idx + 1} / {len(finished_paths)}",
                        use_container_width=True,
                    )
