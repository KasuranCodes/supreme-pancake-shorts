#!/usr/bin/env python3
"""
Story Studio - four-stage story-to-video workflow in a Qt (PySide6) desktop UI.
Stages: story generation (GGUF LLM), local neural text-to-speech (Pocket TTS),
image generation (Diffusers / Stable Diffusion), and FFmpeg MP4 assembly.

Optional workflow dependencies:
    pip install pocket-tts
    Optional online fallback: pip install edge-tts
    Install FFmpeg and make the ffmpeg executable available on PATH.
Image generation additionally uses the existing torch / diffusers stack.

MODELS YOU CAN USE
------------------
Language model : any chat-capable .gguf (Browse… -> Load). Empty path = download Qwen3-8B-Q4_K_M.
Image model    : pick one of
   * a preset / any Hugging Face diffusers repo id / local diffusers folder   (Model ID box)
   * a local .safetensors / .ckpt  SD 1.5 or SDXL checkpoint                  (Local file box)
   * a local .gguf image model, loaded with one of two backends:
        - "Diffusers"             Flux / SD3 / Qwen-Image / other *transformer* models.
                                  Needs a BASE REPO in the Model ID box (it supplies the text
                                  encoders + VAE), e.g. black-forest-labs/FLUX.1-schnell.
        - "stable-diffusion.cpp"  SD 1.x / SDXL / SD3 / Flux GGUFs. For Flux-style files also
                                  fill in the VAE / CLIP-L / T5-XXL extras.

Settings (paths, presets, etc.) are remembered between runs.
"""

import asyncio
import gc
import inspect
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSizePolicy, QSpinBox, QSplitter, QTextEdit,
    QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)
try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
except ImportError:  # Qt Multimedia is optional; audio can still be opened externally.
    QAudioOutput = QMediaPlayer = None

LLM_REPO = "Qwen/Qwen3-8B-GGUF"
LLM_FILE = "Qwen3-8B-Q4_K_M.gguf"

CUSTOM = "Custom"
# name -> (hf model id, steps, guidance, size)
IMAGE_PRESETS = {
    "SDXL-Turbo (fast)": ("stabilityai/sdxl-turbo", 4, 0.0, 512),
    "SD 1.5": ("stable-diffusion-v1-5/stable-diffusion-v1-5", 25, 7.5, 512),
    "SDXL 1.0 base (high quality)": ("stabilityai/stable-diffusion-xl-base-1.0", 30, 7.0, 1024),
    "FLUX.1-schnell (diffusers repo, heavy)": ("black-forest-labs/FLUX.1-schnell", 4, 0.0, 1024),
}

BACKEND_DIFFUSERS = "Diffusers"
BACKEND_SDCPP = "stable-diffusion.cpp"

GENRES = ["Fantasy", "Science fiction", "Mystery", "Horror", "Romance",
          "Adventure", "Fairy tale", "Cyberpunk", "Historical", "Comedy"]
LENGTHS = {"Flash (~300 words)": 300, "Short (~800 words)": 800, "Long (~1500 words)": 1500}

IMG_FILTER = "Image models (*.gguf *.safetensors *.ckpt);;All files (*)"
THINK_CLOSED = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def clean_think(text: str) -> str:
    """Strip Qwen3 <think> blocks (closed, or still open while streaming)."""
    text = THINK_CLOSED.sub("", text)
    i = text.find("<think>")
    if i != -1:
        text = text[:i]
    return text


def free_gpu_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #
class LLMLoader(QThread):
    status = Signal(str)
    path_resolved = Signal(str)
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, path, n_ctx, n_gpu_layers):
        super().__init__()
        self.path, self.n_ctx, self.n_gpu_layers = path, n_ctx, n_gpu_layers

    def run(self):
        try:
            from llama_cpp import Llama
            path = self.path
            if not path:
                self.status.emit(f"Downloading {LLM_FILE} (~5 GB, first run only)...")
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(repo_id=LLM_REPO, filename=LLM_FILE)
                self.path_resolved.emit(path)
            elif not os.path.isfile(path):
                raise FileNotFoundError(f"GGUF file not found: {path}")
            self.status.emit("Loading language model into memory...")
            llm = Llama(model_path=path, n_ctx=self.n_ctx,
                        n_gpu_layers=self.n_gpu_layers, verbose=False)
            self.loaded.emit(llm)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class StoryWorker(QThread):
    token = Signal(str)
    done = Signal()
    failed = Signal(str)

    def __init__(self, llm, messages, max_tokens, temperature, top_p, top_k):
        super().__init__()
        self.llm, self.messages = llm, messages
        self.max_tokens, self.temperature = max_tokens, temperature
        self.top_p, self.top_k = top_p, top_k
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def run(self):
        try:
            stream = self.llm.create_chat_completion(
                messages=self.messages, max_tokens=self.max_tokens,
                temperature=self.temperature, top_p=self.top_p, top_k=self.top_k,
                min_p=0.0, repeat_penalty=1.05, stream=True)
            for chunk in stream:
                if self._stop or self.isInterruptionRequested():
                    break
                piece = chunk["choices"][0]["delta"].get("content")
                if piece:
                    self.token.emit(piece)
            self.done.emit()
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class ImagePromptWorker(QThread):
    result = Signal(str)
    failed = Signal(str)

    def __init__(self, llm, story, style, no_think):
        super().__init__()
        self.llm, self.story, self.style, self.no_think = llm, story, style, no_think

    def run(self):
        try:
            excerpt = self.story[-3500:]
            msgs = [
                {"role": "system", "content":
                    "You write prompts for text-to-image models. Reply with ONE line only: "
                    "comma-separated visual descriptors (subject, setting, lighting, mood, "
                    "composition, art style). Max 60 words. No names, no quotes, no preamble."},
                {"role": "user", "content":
                    f"Write an image prompt illustrating the key scene of this story. "
                    f"Preferred style: {self.style}\n\nSTORY:\n{excerpt}{self.no_think}"},
            ]
            out = self.llm.create_chat_completion(
                messages=msgs, max_tokens=200, temperature=0.7, top_p=0.8, top_k=20)
            text = clean_think(out["choices"][0]["message"]["content"]).strip()
            text = text.strip('"\'` \n').replace("\n", " ")
            self.result.emit(text)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class ImageWorker(QThread):
    status = Signal(str)
    progress = Signal(int, int)
    image_ready = Signal(object, int, str)  # PIL image, seed, orientation
    failed = Signal(str)

    def __init__(self, holder, spec, prompt, negative, steps, guidance, width, height, seed, orientation="landscape"):
        """spec: dict(model_id, file, backend, low_vram, vae, clip_l, t5xxl)"""
        super().__init__()
        self.holder, self.spec = holder, spec
        self.prompt, self.negative = prompt, negative
        self.steps, self.guidance = steps, guidance
        self.width, self.height, self.seed = width, height, seed
        self.orientation = orientation

    # ---- loading -------------------------------------------------------- #
    @staticmethod
    def _device_dtype():
        import torch
        if torch.cuda.is_available():
            return "cuda", torch.float16
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", torch.float16
        return "cpu", torch.float32

    def _place(self, pipe, device):
        if self.spec["low_vram"] and device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _load_hf(self):
        import torch
        from diffusers import AutoPipelineForText2Image
        device, dtype = self._device_dtype()
        mid = self.spec["model_id"]
        self.status.emit(f"Loading {mid} (downloads on first use)...")
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(
                mid, torch_dtype=dtype, variant="fp16" if dtype == torch.float16 else None)
        except Exception:  # noqa: BLE001  (no fp16 variant in repo)
            pipe = AutoPipelineForText2Image.from_pretrained(mid, torch_dtype=dtype)
        return self._place(pipe, device)

    @staticmethod
    def _is_sdxl(path):
        try:
            from safetensors import safe_open
            with safe_open(path, "pt") as sf:
                return any(k.startswith("conditioner.embedders") for k in sf.keys())
        except Exception:  # noqa: BLE001
            return os.path.getsize(path) > 5.5e9

    def _load_single_file(self):
        from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
        device, dtype = self._device_dtype()
        path = self.spec["file"]
        sdxl = self._is_sdxl(path)
        self.status.emit(f"Loading {'SDXL' if sdxl else 'SD 1.x'} checkpoint {os.path.basename(path)}...")
        cls = StableDiffusionXLPipeline if sdxl else StableDiffusionPipeline
        pipe = cls.from_single_file(path, torch_dtype=dtype)
        return self._place(pipe, device)

    def _load_gguf_diffusers(self):
        import torch
        import diffusers
        from diffusers import AutoPipelineForText2Image, DiffusionPipeline, GGUFQuantizationConfig

        base = self.spec["model_id"]
        if not base:
            raise ValueError(
                "Diffusers + GGUF needs a base repo in the 'Model ID / base repo' box "
                "(it provides the text encoders and VAE), e.g. black-forest-labs/FLUX.1-schnell.\n\n"
                "For SD 1.5 / SDXL GGUFs choose the stable-diffusion.cpp backend instead.")
        device, dtype = self._device_dtype()
        if device == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16

        self.status.emit(f"Reading config of {base}...")
        cfg = DiffusionPipeline.load_config(base)
        comp = cfg.get("transformer")
        if not comp:
            raise ValueError(
                f"{base} is not a transformer-based pipeline (it has no 'transformer' part), so "
                "diffusers can't load a GGUF for it. SD 1.5 / SDXL GGUFs need the "
                "stable-diffusion.cpp backend.")
        cls = getattr(diffusers, comp[1])

        gguf_path = self.spec["file"]
        self.status.emit(f"Loading GGUF {os.path.basename(gguf_path)}...")
        transformer = cls.from_single_file(
            gguf_path, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            torch_dtype=dtype, config=base, subfolder="transformer")

        self.status.emit(f"Loading text encoders / VAE from {base}...")
        pipe = AutoPipelineForText2Image.from_pretrained(
            base, transformer=transformer, torch_dtype=dtype)
        # GGUF image models are big: offload whenever the user asked for low VRAM
        return self._place(pipe, device)

    def _load_sdcpp(self):
        try:
            from stable_diffusion_cpp import StableDiffusion
        except ImportError as e:
            raise ImportError(
                "stable-diffusion-cpp-python is not installed. Run the installer again "
                "(without --skip-sdcpp) or:  pip install stable-diffusion-cpp-python") from e
        s = self.spec
        kwargs = {}
        extras = {"vae_path": s["vae"], "clip_l_path": s["clip_l"], "t5xxl_path": s["t5xxl"]}
        kwargs.update({k: v for k, v in extras.items() if v})
        # Flux-style models ship only the diffusion model and take encoders separately
        key = "diffusion_model_path" if kwargs else "model_path"
        kwargs[key] = s["file"]
        self.status.emit(f"Loading {os.path.basename(s['file'])} with stable-diffusion.cpp...")
        return StableDiffusion(**kwargs)

    def _load_pipeline(self):
        key = tuple(sorted(self.spec.items()))
        if self.holder.get("key") == key:
            return self.holder["pipe"], self.holder["kind"]

        self.holder.clear()          # drop the previous model first
        free_gpu_memory()

        f = self.spec["file"]
        if f and f.lower().endswith(".gguf"):
            if self.spec["backend"] == BACKEND_SDCPP:
                pipe, kind = self._load_sdcpp(), "sdcpp"
            else:
                pipe, kind = self._load_gguf_diffusers(), "diffusers"
        elif f:
            pipe, kind = self._load_single_file(), "diffusers"
        else:
            if not self.spec["model_id"]:
                raise ValueError("Choose a preset, enter a Model ID, or pick a local model file.")
            pipe, kind = self._load_hf(), "diffusers"

        self.holder.update(key=key, pipe=pipe, kind=kind)
        return pipe, kind

    # ---- generation ----------------------------------------------------- #
    def run(self):
        try:
            pipe, kind = self._load_pipeline()
            seed = self.seed if self.seed >= 0 else random.randint(0, 2**31 - 1)
            self.status.emit("Generating image...")

            if kind == "sdcpp":
                out = pipe.generate_image(
                    prompt=self.prompt, negative_prompt=self.negative or "",
                    width=self.width, height=self.height,
                    sample_steps=self.steps, cfg_scale=self.guidance, seed=seed)
                img = out[0] if isinstance(out, (list, tuple)) else out
            else:
                import torch
                total = self.steps

                def cb(_pipe, step, _t, kwargs):
                    self.progress.emit(step + 1, total)
                    return kwargs

                accepted = inspect.signature(pipe.__call__).parameters
                args = dict(prompt=self.prompt, num_inference_steps=self.steps,
                            width=self.width, height=self.height,
                            generator=torch.Generator("cpu").manual_seed(seed))
                if "guidance_scale" in accepted:
                    args["guidance_scale"] = self.guidance
                if "negative_prompt" in accepted and self.negative:
                    args["negative_prompt"] = self.negative
                if "callback_on_step_end" in accepted:
                    args["callback_on_step_end"] = cb
                img = pipe(**args).images[0]

            self.image_ready.emit(img, seed, self.orientation)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class SpeechWorker(QThread):
    """Generate narration locally with Pocket TTS, or online with Edge TTS."""
    status = Signal(str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, text, engine, voice, rate, output_path):
        super().__init__()
        self.text, self.engine, self.voice, self.rate = text, engine, voice, rate
        self.output_path = output_path

    def run(self):
        try:
            rate_value = int(self.rate.replace('%', '').replace('+', '')) / 100.0
            speed = max(0.5, min(1.5, 1.0 + rate_value))
            if self.engine.startswith('Pocket'):
                try:
                    import scipy.io.wavfile
                    from pocket_tts import TTSModel
                except ImportError as exc:
                    raise ImportError(
                        "Pocket TTS dependencies are missing. Install with: "
                        "python -m pip install pocket-tts") from exc

                voice = self.voice or 'alba'
                self.status.emit(f"Loading Pocket TTS model and voice ({voice})...")
                model = TTSModel.load_model()
                voice_state = model.get_state_for_audio_prompt(voice)
                self.status.emit(f"Generating narration locally with Pocket TTS ({voice})...")
                audio = model.generate_audio(voice_state, self.text)
                audio_array = audio.detach().cpu().numpy()
                scipy.io.wavfile.write(self.output_path, model.sample_rate, audio_array)
            else:
                try:
                    import edge_tts
                except ImportError as exc:
                    raise ImportError("Optional Edge TTS is not installed. Run: pip install edge-tts") from exc
                self.status.emit(f"Creating online Microsoft narration with {self.voice}...")
                async def render():
                    communicator = edge_tts.Communicate(self.text, self.voice, rate=self.rate)
                    await communicator.save(self.output_path)
                asyncio.run(render())

            if not os.path.isfile(self.output_path) or os.path.getsize(self.output_path) == 0:
                raise RuntimeError("The speech engine did not create an audio file.")
            self.done.emit(self.output_path)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class VideoWorker(QThread):
    """Assemble still-image narration videos using a local FFmpeg executable."""
    status = Signal(str)
    progress = Signal(int, int)
    done = Signal(list)
    failed = Signal(str)

    def __init__(self, ffmpeg, audio_path, jobs):
        super().__init__()
        self.ffmpeg, self.audio_path, self.jobs = ffmpeg, audio_path, jobs

    def run(self):
        outputs = []
        try:
            for index, job in enumerate(self.jobs, start=1):
                self.status.emit(f"Rendering {job['label']} ({index}/{len(self.jobs)})...")
                width, height = job["width"], job["height"]
                vf = (
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
                    "setsar=1,format=yuv420p"
                )
                cmd = [
                    self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-loop", "1", "-framerate", "30", "-i", job["image"],
                    "-i", self.audio_path,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-vf", vf,
                    "-c:v", "libx264", "-tune", "stillimage", "-preset", "medium",
                    "-crf", "20", "-r", "30", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", job["output"],
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if result.returncode != 0:
                    detail = (result.stderr or result.stdout or "Unknown FFmpeg error").strip()
                    raise RuntimeError(f"{job['label']} export failed:\n{detail[-3000:]}")
                if not os.path.isfile(job["output"]) or os.path.getsize(job["output"]) == 0:
                    raise RuntimeError(f"FFmpeg did not create {job['output']}.")
                outputs.append(job["output"])
                self.progress.emit(index, len(self.jobs))
            self.done.emit(outputs)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
class ImageLabel(QLabel):
    """QLabel that keeps its pixmap scaled to fit while preserving aspect ratio."""

    def __init__(self):
        super().__init__("No image yet")
        self._pix = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("border: 1px dashed #888; border-radius: 6px;")

    def set_original(self, pix: QPixmap):
        self._pix = pix
        self._rescale()

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self._pix:
            self.setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio,
                                            Qt.SmoothTransformation))


def pil_to_pixmap(img) -> QPixmap:
    img = img.convert("RGB")
    w, h = img.size
    qimg = QImage(img.tobytes("raw", "RGB"), w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def file_row(placeholder, parent, file_filter=IMG_FILTER, folder=False):
    """Line edit + Browse button. Returns (layout, lineedit)."""
    edit = QLineEdit()
    edit.setPlaceholderText(placeholder)
    btn = QPushButton("Folder…" if folder else "Browse…")

    def pick():
        if folder:
            p = QFileDialog.getExistingDirectory(parent, "Select folder")
        else:
            p, _ = QFileDialog.getOpenFileName(parent, "Select file", "", file_filter)
        if p:
            edit.setText(p)

    btn.clicked.connect(pick)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(edit, 1)
    row.addWidget(btn)
    return row, edit


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Story Studio — Story to Video")
        self.resize(1400, 900)

        self.llm = None
        self.is_qwen3 = True
        self._pending_name = LLM_FILE.lower()
        self.pipe_holder = {}
        self.current_pil = None
        self.history = []          # chat history for "Continue"
        self.committed = ""        # story text already finalised
        self.raw = ""              # raw stream of the current generation
        self.threads = set()
        self.story_worker = None
        self.speech_worker = None
        self.video_worker = None
        self.pending_image_jobs = []
        self.generated_images = {}   # orientation -> saved image path
        self.audio_path = None
        self.media_player = None
        self.audio_output = None
        self.stage_completed = [False, False, False, False]
        self.workspace_dir = os.path.join(
            os.path.expanduser("~"), "StoryStudio", "Projects",
            time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.workspace_dir, exist_ok=True)

        self._build_ui()
        self.setStyleSheet("""
            /* Deep green-black is the dominant canvas; forest green is a restrained
               decorative accent, while sage is reserved for essential actions. */
            QWidget { background: #000000; color: #e4e9e4; }
            QMainWindow, QTabWidget::pane { background: #000000; border: 1px solid #26342b; }
            QTabBar::tab { background: #121915; color: #bfc8c1; padding: 10px 16px; margin-right: 3px; border: 1px solid #26342b; border-bottom: 0; }
            QTabBar::tab:selected { background: #18231c; color: #f0f4ef; border-top: 2px solid #36523d; }
            QGroupBox { background: #101713; border: 1px solid #2b4031; border-radius: 8px; margin-top: 12px; padding: 12px; font-weight: 600; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #9eae9f; }
            QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #000000; color: #e4e9e4; border: 1px solid #303a33; border-radius: 5px; padding: 6px; selection-background-color: #36523d; }
            QComboBox QAbstractItemView { background: #151c17; color: #e4e9e4; selection-background-color: #293b2e; }
            QLabel { color: #d7dfd7; }
            QCheckBox { spacing: 8px; }
            QProgressBar { background: #000000; border: 1px solid #303a33; border-radius: 5px; text-align: center; min-height: 12px; }
            QProgressBar::chunk { background: #36523d; border-radius: 4px; }
            /* Ordinary utility buttons stay neutral charcoal, never green. */
            QPushButton { background: #202522; color: #dce3dd; border: 1px solid #39413b; border-radius: 5px; padding: 8px 12px; }
            QPushButton:hover { background: #2a302c; border-color: #505a52; }
            QPushButton:pressed { background: #171c19; }
            QPushButton:disabled { color: #737d75; background: #171c19; border-color: #2a312c; }
            /* Sage green is limited to the essential workflow actions. */
            QPushButton#primaryAction { background: #a8c6a0; color: #172019; font-weight: 700; border: 0; border-radius: 6px; padding: 10px 18px; }
            QPushButton#primaryAction:hover { background: #bdd6b5; }
            QPushButton#primaryAction:disabled { background: #465548; color: #a5b1a6; }
            QStatusBar { background: #000000; color: #aeb9b0; }
        """)
        for action in (self.load_btn, self.gen_btn, self.next_story_btn,
                       self.next_tts_btn, self.next_image_btn,
                       self.tts_btn, self.img_btn, self.video_btn):
            action.setObjectName("primaryAction")
        self.load_btn.setText("Load model")
        self.load_btn.setObjectName("primaryAction")
        self.load_btn.setStyleSheet(
            "QPushButton { background-color: #a8c6a0; color: #172019; "
            "font-weight: 700; border: 0; border-radius: 6px; padding: 10px 18px; } "
            "QPushButton:hover { background-color: #bdd6b5; } "
            "QPushButton:disabled { background-color: #465548; color: #a5b1a6; }")
        self.video_btn.setText("Prepare video")
        self._load_settings()
        self._update_backend_enabled()
        self._refresh_stage_access()
        self._set_busy(False)

    # ------------------------------------------------------------------ UI --
    def _build_ui(self):
        root = QWidget()
        outer = QVBoxLayout(root)

        self.tabs = QTabWidget()
        self.story_tab = QWidget()
        story_layout = QVBoxLayout(self.story_tab)

        # Language model controls belong to the first stage.
        bar = QGroupBox("Story language model (chat-capable GGUF — default Qwen3 8B Q4_K_M)")
        bl = QHBoxLayout(bar)
        self.model_path = QLineEdit()
        self.model_path.setPlaceholderText(f"Path to a .gguf  (empty = download {LLM_FILE})")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_model)
        self.n_ctx = QSpinBox(); self.n_ctx.setRange(2048, 131072); self.n_ctx.setSingleStep(1024)
        self.n_ctx.setValue(8192)
        self.gpu_layers = QSpinBox(); self.gpu_layers.setRange(-1, 999); self.gpu_layers.setValue(-1)
        self.gpu_layers.setToolTip("-1 = offload everything, 0 = CPU only")
        self.load_btn = QPushButton("Load / reload")
        self.load_btn.clicked.connect(self._load_llm)
        self.unload_btn = QPushButton("Unload")
        self.unload_btn.setToolTip("Free the LLM's memory (e.g. before generating a big image)")
        self.unload_btn.clicked.connect(self._unload_llm)
        self.llm_state = QLabel("● not loaded")
        for widget in (self.model_path, browse, QLabel("Context:"), self.n_ctx,
                       QLabel("GPU layers:"), self.gpu_layers, self.load_btn,
                       self.unload_btn, self.llm_state):
            bl.addWidget(widget)
        bl.setStretch(0, 1)
        story_layout.addWidget(bar)
        story_scroll = QScrollArea()
        story_scroll.setWidgetResizable(True)
        story_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        story_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        story_scroll.setWidget(self._build_story_panel())
        story_layout.addWidget(story_scroll, 1)

        self.tts_tab = QWidget()
        self.image_tab = QWidget()
        self.video_tab = QWidget()
        self._build_tts_tab()
        self._build_image_tab()
        self._build_video_tab()

        self.tabs.addTab(self.story_tab, "1 · Story generation")
        self.tabs.addTab(self.tts_tab, "2 · Text to speech")
        self.tabs.addTab(self.image_tab, "3 · Image generation")
        self.tabs.addTab(self.video_tab, "4 · Final video")
        for index in (1, 2, 3):
            self.tabs.setTabEnabled(index, False)

        outer.addWidget(self.tabs, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Load the language model to begin.")

    def _build_tts_tab(self):
        layout = QVBoxLayout(self.tts_tab)
        intro = QLabel(
            "Create narration from the completed story. Pocket TTS runs locally on your CPU; "
            "Edge neural TTS remains available as an optional online fallback.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        box = QGroupBox("Text-to-speech model")
        form = QFormLayout(box)
        self.tts_engine = QComboBox()
        self.tts_engine.addItems(["Pocket TTS (local)", "Microsoft Edge Neural TTS (online)"])
        self.tts_voice = QComboBox()
        self.tts_voice.addItems([
            "alba", "anna", "azelma", "cosette", "eponine", "eve", "fantine",
            "george", "jane", "jean", "javert", "marius", "mary", "michael", "paul", "vera",
            "en-GB-SoniaNeural", "en-GB-RyanNeural", "en-GB-LibbyNeural",
            "en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural",
            "en-AU-NatashaNeural", "en-AU-WilliamNeural",
        ])
        self.tts_engine.currentTextChanged.connect(self._update_tts_voices)
        self.tts_rate = QComboBox()
        self.tts_rate.addItems(["-15%", "-10%", "-5%", "+0%", "+5%", "+10%", "+15%"])
        self.tts_rate.setCurrentText("+0%")
        form.addRow("Engine:", self.tts_engine)
        form.addRow("Voice:", self.tts_voice)
        self.tts_engine.setToolTip("Pocket TTS runs locally after its model is downloaded. Edge requires internet access.")
        self._update_tts_voices(self.tts_engine.currentText())
        self.tts_rate.setToolTip("Speaking rate is available with Edge Neural TTS; Pocket TTS uses its model's natural pace.")
        self.tts_engine.currentTextChanged.connect(
            lambda engine: self.tts_rate.setEnabled(not engine.startswith("Pocket")))
        self.tts_rate.setEnabled(False)
        form.addRow("Speaking rate:", self.tts_rate)
        layout.addWidget(box)

        row = QHBoxLayout()
        self.tts_btn = QPushButton("Generate audio")
        self.tts_btn.clicked.connect(self._generate_speech)
        self.save_audio_btn = QPushButton("Save audio as…")
        self.save_audio_btn.clicked.connect(self._save_audio_copy)
        self.load_audio_btn = QPushButton("Load audio…")
        self.load_audio_btn.clicked.connect(self._load_audio)
        self.save_audio_btn.setEnabled(False)
        row.addWidget(self.tts_btn)
        row.addWidget(self.load_audio_btn)
        row.addWidget(self.save_audio_btn)
        self.play_audio_btn = QPushButton("Play audio")
        self.play_audio_btn.setEnabled(False)
        self.play_audio_btn.clicked.connect(self._toggle_audio_preview)
        row.addWidget(self.play_audio_btn)
        self.stop_audio_btn = QPushButton("Stop audio")
        self.stop_audio_btn.setEnabled(False)
        self.stop_audio_btn.clicked.connect(self._stop_audio_preview)
        row.addWidget(self.stop_audio_btn)
        row.addStretch(1)
        layout.addLayout(row)

        self.tts_progress = QProgressBar()
        self.tts_progress.setVisible(False)
        layout.addWidget(self.tts_progress)
        self.tts_status = QLabel("Complete step 1 to enable narration.")
        self.tts_status.setWordWrap(True)
        layout.addWidget(self.tts_status)
        layout.addStretch(1)
        nav = QHBoxLayout(); nav.addStretch(1)
        self.next_tts_btn = QPushButton("Next: Image generation →")
        self.next_tts_btn.setObjectName("primaryAction")
        self.next_tts_btn.clicked.connect(self._go_next_from_tts)
        nav.addWidget(self.next_tts_btn); layout.addLayout(nav)

    def _update_tts_voices(self, engine):
        if not hasattr(self, "tts_voice"):
            return
        current = self.tts_voice.currentText()
        voices = (["alba", "anna", "azelma", "cosette", "eponine", "eve", "fantine",
                   "george", "jane", "jean", "javert", "marius", "mary", "michael", "paul", "vera"]
                  if engine.startswith("Pocket") else
                  ["en-GB-SoniaNeural", "en-GB-RyanNeural", "en-GB-LibbyNeural",
                   "en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural",
                   "en-AU-NatashaNeural", "en-AU-WilliamNeural"])
        self.tts_voice.blockSignals(True)
        self.tts_voice.clear()
        self.tts_voice.addItems(voices)
        if current in voices:
            self.tts_voice.setCurrentText(current)
        self.tts_voice.blockSignals(False)

    def _build_image_tab(self):
        layout = QVBoxLayout(self.image_tab)
        intro = QLabel(
            "Generate artwork for the finished narration. Choose either or both aspect ratios; "
            "the results are saved into this project's workspace for the video stage.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        image_scroll = QScrollArea()
        image_scroll.setWidgetResizable(True)
        image_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        image_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        image_scroll.setWidget(self._build_image_panel())
        layout.addWidget(image_scroll, 1)
        nav = QHBoxLayout(); nav.addStretch(1)
        self.next_image_btn = QPushButton("Next: Final video →")
        self.next_image_btn.setObjectName("primaryAction")
        self.next_image_btn.clicked.connect(self._go_next_from_images)
        nav.addWidget(self.next_image_btn); layout.addLayout(nav)

    def _build_video_tab(self):
        layout = QVBoxLayout(self.video_tab)
        intro = QLabel(
            "Build upload-ready MP4 videos from the narration and matching generated still image. "
            "Short-form export is 1080 × 1920 (9:16); long-form export is 1920 × 1080 (16:9).")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        box = QGroupBox("Video export")
        form = QFormLayout(box)
        self.video_vertical_check = QCheckBox(
            "Short-form vertical — Instagram Reels, TikTok and YouTube Shorts (9:16)")
        self.video_vertical_check.setChecked(True)
        self.video_landscape_check = QCheckBox("Long-form landscape — YouTube (16:9)")
        self.video_landscape_check.setChecked(True)
        form.addRow("Formats:", self.video_vertical_check)
        form.addRow("", self.video_landscape_check)

        ffmpeg_row = QHBoxLayout()
        self.ffmpeg_path = QLineEdit(shutil.which("ffmpeg") or "ffmpeg")
        self.ffmpeg_path.setPlaceholderText("ffmpeg executable path")
        ffmpeg_browse = QPushButton("Browse…")
        ffmpeg_browse.clicked.connect(self._browse_ffmpeg)
        ffmpeg_row.addWidget(self.ffmpeg_path, 1)
        ffmpeg_row.addWidget(ffmpeg_browse)
        form.addRow("FFmpeg:", ffmpeg_row)

        output_row = QHBoxLayout()
        self.video_output_dir = QLineEdit(self.workspace_dir)
        output_browse = QPushButton("Browse…")
        output_browse.clicked.connect(self._browse_video_output)
        output_row.addWidget(self.video_output_dir, 1)
        output_row.addWidget(output_browse)
        form.addRow("Output folder:", output_row)
        layout.addWidget(box)

        row = QHBoxLayout()
        self.video_btn = QPushButton("Create upload-ready video(s)")
        self.video_btn.clicked.connect(self._create_videos)
        row.addWidget(self.video_btn)
        row.addStretch(1)
        layout.addLayout(row)

        self.video_progress = QProgressBar()
        self.video_progress.setVisible(False)
        layout.addWidget(self.video_progress)
        self.video_status = QLabel("Complete steps 1–3 to enable video export.")
        self.video_status.setWordWrap(True)
        layout.addWidget(self.video_status)
        layout.addStretch(1)
        nav = QHBoxLayout(); nav.addStretch(1)

    def _build_story_panel(self):
        box = QGroupBox("Story")
        lay = QVBoxLayout(box)

        # A vertical splitter lets the user allocate more room to the final story.
        splitter = QSplitter(Qt.Vertical)
        setup = QWidget()
        setup_layout = QVBoxLayout(setup)
        setup_layout.setContentsMargins(0, 0, 0, 0)
        # Two-column setup: story controls on the left, reusable prompts on the right.
        columns = QHBoxLayout()
        options_box = QGroupBox("Story options")
        options_form = QFormLayout(options_box)
        self.genre = QComboBox(); self.genre.addItems(GENRES); self.genre.setEditable(True)
        self.length = QComboBox(); self.length.addItems(list(LENGTHS))
        self.length.setCurrentIndex(1)
        self.temp = QDoubleSpinBox(); self.temp.setRange(0.1, 1.5); self.temp.setSingleStep(0.05)
        self.temp.setValue(0.8)
        self.max_tokens = QSpinBox(); self.max_tokens.setRange(128, 16384); self.max_tokens.setValue(2048)
        self.think = QCheckBox("Thinking mode (Qwen3 only)")
        options_form.addRow("Genre:", self.genre)
        options_form.addRow("Length:", self.length)
        options_form.addRow("Temperature:", self.temp)
        options_form.addRow("Max new tokens:", self.max_tokens)
        options_form.addRow("", self.think)
        columns.addWidget(options_box, 1)

        prompt_box = QGroupBox("Story prompts")
        prompt_layout = QVBoxLayout(prompt_box)
        prompt_layout.addWidget(QLabel("Prompt (sent after the default prompt):"))
        self.premise = QTextEdit()
        self.premise.setPlaceholderText("Describe the story, characters, setting, plot, tone, or other instructions…")
        self.premise.setMinimumHeight(105)
        prompt_layout.addWidget(self.premise, 2)
        prompt_actions = QHBoxLayout()
        self.save_story_prompt_btn = QPushButton("Save prompt…")
        self.load_story_prompt_btn = QPushButton("Load prompt…")
        self.save_story_prompt_btn.clicked.connect(self._save_story_prompt)
        self.load_story_prompt_btn.clicked.connect(self._load_story_prompt)
        prompt_actions.addWidget(self.save_story_prompt_btn)
        prompt_actions.addWidget(self.load_story_prompt_btn)
        prompt_actions.addStretch(1)
        prompt_layout.addLayout(prompt_actions)
        prompt_layout.addWidget(QLabel("Default prompt (automatically saved and prepended):"))
        self.default_story_prompt = QTextEdit()
        self.default_story_prompt.setPlaceholderText("Persistent instructions applied before every story prompt…")
        self.default_story_prompt.setFixedHeight(72)
        prompt_layout.addWidget(self.default_story_prompt)
        columns.addWidget(prompt_box, 2)
        setup_layout.addLayout(columns)
        splitter.addWidget(setup)

        # Output controls sit immediately above the editable final-story area.
        output_area = QWidget()
        output_layout = QVBoxLayout(output_area)
        output_layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        self.gen_btn = QPushButton("Generate story")
        self.cont_btn = QPushButton("Continue")
        self.stop_btn = QPushButton("Stop generating")
        self.clear_btn = QPushButton("Clear")
        self.save_story_btn = QPushButton("Save story…")
        self.load_story_btn = QPushButton("Load story…")
        self.strip_ai_markup_btn = QPushButton("Purge formatting")
        self.strip_ai_markup_btn.setToolTip("Remove common AI formatting and any optional custom strings listed alongside this button.")
        self.purge_chars = QLineEdit()
        self.purge_chars.setPlaceholderText("Extra characters / strings to remove (comma-separated)")
        self.purge_chars.setMinimumWidth(180)
        self.remove_blank_lines_btn = QPushButton("Remove extra lines")
        self.complete_story_btn = QPushButton("Use story for next step")
        self.complete_story_btn.setToolTip("Unlock text-to-speech after pasting or editing a story manually.")
        self.complete_story_btn.clicked.connect(self._complete_story_stage)
        self.complete_story_btn.hide()
        self.gen_btn.clicked.connect(lambda: self._generate_story(False))
        self.cont_btn.clicked.connect(lambda: self._generate_story(True))
        self.stop_btn.clicked.connect(self._stop_story)
        self.clear_btn.clicked.connect(self._clear_story)
        self.save_story_btn.clicked.connect(self._save_story)
        self.load_story_btn.clicked.connect(self._load_story)
        self.remove_blank_lines_btn.clicked.connect(self._remove_story_blank_lines)
        self.strip_ai_markup_btn.clicked.connect(self._purge_story_markup)
        for b in (self.gen_btn, self.cont_btn, self.stop_btn, self.clear_btn,
                  self.save_story_btn, self.load_story_btn, self.strip_ai_markup_btn):
            controls.addWidget(b)
        controls.addWidget(self.purge_chars, 1)
        controls.addWidget(self.remove_blank_lines_btn)
        output_layout.addLayout(controls)

        self.story_view = QTextEdit()
        self.story_view.setPlaceholderText("Your story appears here (you can edit it).")
        self.story_view.setStyleSheet("font-size: 14px;")
        self.story_view.setMinimumHeight(220)
        self.story_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.story_view.textChanged.connect(self._on_story_edited)
        output_layout.addWidget(self.story_view, 1)
        splitter.addWidget(output_area)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([260, 620])
        lay.addWidget(splitter, 1)

        nav = QHBoxLayout(); nav.addStretch(1)
        self.next_story_btn = QPushButton("Next: Text to speech →")
        self.next_story_btn.setObjectName("primaryAction")
        self.next_story_btn.clicked.connect(self._go_next_from_story)
        nav.addWidget(self.next_story_btn); lay.addLayout(nav)
        return box

    def _build_image_panel(self):
        box = QGroupBox("Image generation")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(16, 18, 16, 16)
        lay.setSpacing(14)

        model_box = QGroupBox("Image model")
        model_form = QFormLayout(model_box)
        self.preset = QComboBox()
        self.preset.addItems([CUSTOM] + list(IMAGE_PRESETS))
        self.preset.setCurrentIndex(1)
        id_row = QHBoxLayout(); id_row.setContentsMargins(0, 0, 0, 0)
        self.model_id = QLineEdit()
        self.model_id.setPlaceholderText("Hugging Face repo ID or local Diffusers folder")
        self.model_id.setToolTip("For Diffusers+GGUF, this is the base repo providing text encoders and the VAE.")
        id_folder = QPushButton("Browse…")
        id_folder.clicked.connect(self._browse_model_folder)
        id_row.addWidget(self.model_id, 1); id_row.addWidget(id_folder)
        file_lay, self.model_file = file_row("Local model file", self)
        self.model_file.setToolTip("Optional .gguf, .safetensors or .ckpt model file")
        self.model_file.textChanged.connect(self._on_file_changed)
        self.backend = QComboBox()
        self.backend.addItems([BACKEND_DIFFUSERS, BACKEND_SDCPP])
        self.backend.setToolTip("Backend used for GGUF files")
        self.backend.currentTextChanged.connect(lambda _: self._update_backend_enabled())
        model_form.addRow("Preset", self.preset)
        model_form.addRow("Model ID / base repo", id_row)
        model_form.addRow("Local model file", file_lay)
        model_form.addRow("GGUF backend", self.backend)
        lay.addWidget(model_box)

        columns = QHBoxLayout(); columns.setSpacing(18)
        settings_box = QGroupBox("Generation settings")
        settings_form = QFormLayout(settings_box)
        settings_form.setHorizontalSpacing(16)
        settings_form.setVerticalSpacing(14)
        settings_form.setContentsMargins(16, 20, 16, 16)
        self.style = QLineEdit("digital painting, cinematic lighting, highly detailed")
        self.style.setMinimumHeight(36)
        self.steps = QSpinBox(); self.steps.setRange(1, 150); self.steps.setMinimumHeight(36)
        self.guidance = QDoubleSpinBox(); self.guidance.setRange(0.0, 20.0); self.guidance.setMinimumHeight(36)
        self.guidance.setSingleStep(0.5)
        self.guidance.setToolTip("SD 1.5/SDXL ≈ 7 · Turbo/schnell = 0 · Flux-dev ≈ 3.5")
        self.size = QComboBox(); self.size.addItems(["512", "640", "768", "1024", "1280"]); self.size.setMinimumHeight(36)
        self.seed = QSpinBox(); self.seed.setRange(-1, 2**31 - 1); self.seed.setValue(-1); self.seed.setMinimumHeight(36)
        self.seed.setToolTip("-1 = random seed")
        self.landscape_check = QCheckBox("Landscape (16:9)"); self.landscape_check.setChecked(True)
        self.portrait_check = QCheckBox("Portrait (9:16)"); self.portrait_check.setChecked(True)
        self.image_formats = QComboBox()
        self.image_formats.addItems(["Landscape + portrait", "Landscape only", "Portrait only"])
        self.image_formats.setMinimumHeight(36)
        self.image_formats.currentIndexChanged.connect(self._set_image_formats)
        settings_form.addRow("Style hint", self.style)
        settings_form.addRow("Steps", self.steps)
        settings_form.addRow("Guidance", self.guidance)
        settings_form.addRow("Base resolution", self.size)
        settings_form.addRow("Output formats", self.image_formats)
        settings_form.addRow("Seed", self.seed)
        advanced = QGroupBox("Advanced model options")
        advanced.setCheckable(True); advanced.setChecked(False)
        advanced_form = QFormLayout(advanced)
        vae_lay, self.vae_file = file_row("VAE file", self)
        clip_lay, self.clip_file = file_row("CLIP-L file", self)
        t5_lay, self.t5_file = file_row("T5-XXL file", self)
        self.low_vram = QCheckBox("Enable CPU offload (low VRAM)")
        advanced_form.addRow("VAE", vae_lay)
        advanced_form.addRow("CLIP-L", clip_lay)
        advanced_form.addRow("T5-XXL", t5_lay)
        advanced_form.addRow("Memory", self.low_vram)
        settings_form.addRow(advanced)
        columns.addWidget(settings_box, 1)

        prompt_box = QGroupBox("Image prompts")
        prompt_lay = QVBoxLayout(prompt_box)
        prompt_lay.setContentsMargins(16, 20, 16, 16)
        prompt_lay.setSpacing(12)
        prompt_lay.addWidget(QLabel("Default prompt prefix — automatically prepended"))
        self.default_prompt = QTextEdit(); self.default_prompt.setMinimumHeight(100); self.default_prompt.setMaximumHeight(150)
        self.default_prompt.setPlaceholderText("Reusable visual direction applied to every image prompt…")
        prompt_lay.addWidget(self.default_prompt)
        prompt_lay.addWidget(QLabel("Image prompt"))
        self.img_prompt = QTextEdit(); self.img_prompt.setMinimumHeight(190)
        self.img_prompt.setPlaceholderText("Describe the scene, or create a prompt from the story…")
        prompt_lay.addWidget(self.img_prompt, 1)
        prompt_lay.addWidget(QLabel("Negative prompt (optional)"))
        self.neg_prompt = QLineEdit("blurry, low quality, deformed, text, watermark")
        self.neg_prompt.setMinimumHeight(36)
        self.neg_prompt.setPlaceholderText("Things to avoid in the image…")
        self.neg_prompt.setToolTip("Ignored by models that do not support negative prompts")
        prompt_lay.addWidget(self.neg_prompt)
        prompt_buttons = QHBoxLayout()
        self.pfs_btn = QPushButton("Prompt from story")
        self.save_prompt_btn = QPushButton("Save prompt…")
        self.load_prompt_btn = QPushButton("Load prompt…")
        self.save_prompt_btn.clicked.connect(self._save_prompt)
        self.load_prompt_btn.clicked.connect(self._load_prompt)
        self.pfs_btn.clicked.connect(self._prompt_from_story)
        prompt_buttons.addWidget(self.pfs_btn); prompt_buttons.addStretch(1)
        prompt_buttons.addWidget(self.save_prompt_btn); prompt_buttons.addWidget(self.load_prompt_btn)
        prompt_lay.addLayout(prompt_buttons)
        columns.addWidget(prompt_box, 1)
        columns.setStretch(0, 1)
        columns.setStretch(1, 1)
        lay.addLayout(columns, 1)

        # Keep the existing pipeline flags, but replace the two visible checkboxes
        # with a single compact format selector.
        self.landscape_check.hide(); self.portrait_check.hide()
        self.preset.currentTextChanged.connect(self._apply_preset)
        self._apply_preset(self.preset.currentText())

        actions = QHBoxLayout()
        self.img_btn = QPushButton("Generate images")
        self.img_btn.setObjectName("primaryAction")
        self.img_btn.setStyleSheet("QPushButton { background-color: #a8c6a0; color: #172019; font-weight: 700; border: 0; border-radius: 6px; padding: 10px 18px; } QPushButton:hover { background-color: #bdd6b5; } QPushButton:disabled { background-color: #465548; color: #a5b1a6; }")
        self.load_img_btn = QPushButton("Load image…")
        self.save_img_btn = QPushButton("Save image…")
        self.free_img_btn = QPushButton("Unload image model")
        self.load_img_btn.clicked.connect(self._load_image)
        self.img_btn.clicked.connect(self._generate_image)
        self.save_img_btn.clicked.connect(self._save_image)
        self.free_img_btn.clicked.connect(self._unload_image_model)
        actions.addWidget(self.img_btn); actions.addWidget(self.load_img_btn)
        actions.addWidget(self.save_img_btn); actions.addWidget(self.free_img_btn)
        actions.addStretch(1); lay.addLayout(actions)
        self.progress = QProgressBar(); self.progress.setVisible(False)
        lay.addWidget(self.progress)
        self.image_label = ImageLabel(); lay.addWidget(self.image_label, 2)
        return box

    def _set_image_formats(self, index):
        self.landscape_check.setChecked(index in (0, 1))
        self.portrait_check.setChecked(index in (0, 2))

    # ------------------------------------------------------------ settings --
    def _settings_widgets(self):
        # order matters: preset first so explicit values below override its defaults
        return {
            "preset": self.preset, "model_path": self.model_path, "n_ctx": self.n_ctx,
            "gpu_layers": self.gpu_layers, "model_id": self.model_id,
            "model_file": self.model_file, "backend": self.backend,
            "vae": self.vae_file, "clip_l": self.clip_file, "t5xxl": self.t5_file,
            "style": self.style, "default_prompt": self.default_prompt, "steps": self.steps, "guidance": self.guidance,
            "size": self.size, "image_formats": self.image_formats, "low_vram": self.low_vram, "neg": self.neg_prompt,
            "genre": self.genre, "length": self.length, "temp": self.temp,
            "max_tokens": self.max_tokens, "think": self.think,
            "story_prompt": self.premise,
            "default_story_prompt": self.default_story_prompt,
            "tts_engine": self.tts_engine, "tts_voice": self.tts_voice, "tts_rate": self.tts_rate,
            "ffmpeg_path": self.ffmpeg_path,
            "video_vertical_check": self.video_vertical_check,
            "video_landscape_check": self.video_landscape_check,
        }

    def _load_settings(self):
        s = QSettings("StoryStudio", "StoryStudio")
        for key, w in self._settings_widgets().items():
            v = s.value(key)
            if v is None:
                continue
            try:
                if isinstance(w, QTextEdit):
                    w.setPlainText(str(v))
                elif isinstance(w, QLineEdit):
                    w.setText(str(v))
                elif isinstance(w, QSpinBox):
                    w.setValue(int(v))
                elif isinstance(w, QDoubleSpinBox):
                    w.setValue(float(v))
                elif isinstance(w, QComboBox):
                    w.setCurrentText(str(v))
                elif isinstance(w, QCheckBox):
                    w.setChecked(str(v).lower() == "true")
            except (ValueError, TypeError):
                pass

    def _save_settings(self):
        s = QSettings("StoryStudio", "StoryStudio")
        for key, w in self._settings_widgets().items():
            if isinstance(w, QTextEdit):
                s.setValue(key, w.toPlainText())
            elif isinstance(w, QLineEdit):
                s.setValue(key, w.text())
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                s.setValue(key, w.value())
            elif isinstance(w, QComboBox):
                s.setValue(key, w.currentText())
            elif isinstance(w, QCheckBox):
                s.setValue(key, w.isChecked())

    # ------------------------------------------------------------- helpers --
    def _story_base_name(self):
        title = self.story_view.toPlainText().strip().splitlines()[0] if self.story_view.toPlainText().strip() else "Untitled Story"
        title = re.sub(r"^\s*[#>*_`]+\s*", "", title).strip().strip('"\'')
        title = re.sub(r"[^A-Za-z0-9._ -]+", "", title).strip(" ._- ")
        title = re.sub(r"\s+", "_", title)
        return (title[:90] or "Untitled_Story")

    @staticmethod
    def _clean_story_text(text, remove_gaps=True, strip_markup=True):
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = re.sub(r"<\|[^|]+\|>", "", text)
        if strip_markup:
            text = text.replace("—", "").replace("–", "")
            text = re.sub(r"\*{1,3}", "", text)
            text = text.replace("`", "").replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
            text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"[ \t]+", " ", text)
        if remove_gaps:
            text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
            text = re.sub(r"\n[ \t]*\n", "\n", text)
        return text.strip()

    def _track(self, thread: QThread):
        self.threads.add(thread)
        thread.finished.connect(lambda t=thread: self.threads.discard(t))
        return thread

    def _set_busy(self, busy: bool):
        self.tabs.setEnabled(True)  # Keep Stop reachable while a worker is running.
        have_llm = self.llm is not None
        self.load_btn.setEnabled(not busy)
        self.unload_btn.setEnabled(not busy and have_llm)
        self.gen_btn.setEnabled(not busy and have_llm)
        self.cont_btn.setEnabled(not busy and have_llm and bool(self.history))
        self.pfs_btn.setEnabled(not busy and have_llm)
        self.img_btn.setEnabled(not busy)
        self.free_img_btn.setEnabled(not busy)
        self.clear_btn.setEnabled(not busy)
        self.complete_story_btn.setEnabled(
            not busy and not self.stage_completed[0]
            and bool(self.story_view.toPlainText().strip()))
        self.tts_btn.setEnabled(not busy and self.stage_completed[0])
        self.video_btn.setEnabled(not busy and self.stage_completed[2]
                                  and bool(self.audio_path))
        self.stop_btn.setEnabled(busy and self.story_worker is not None)

    def _refresh_stage_access(self):
        self.tabs.setTabEnabled(1, self.stage_completed[0])
        self.tabs.setTabEnabled(2, self.stage_completed[1])
        self.tabs.setTabEnabled(3, self.stage_completed[2])
        if hasattr(self, "next_story_btn"):
            self.next_story_btn.setEnabled(self.stage_completed[0] or bool(self.story_view.toPlainText().strip()))
            self.next_tts_btn.setEnabled(self.stage_completed[1])
            self.next_image_btn.setEnabled(self.stage_completed[2])
        if self.tabs.currentIndex() > 0 and not self.tabs.isTabEnabled(self.tabs.currentIndex()):
            self.tabs.setCurrentIndex(0)
        if hasattr(self, "tts_status"):
            if self.stage_completed[0]:
                self.tts_status.setText("Story complete. Generate narration to unlock image generation.")
            else:
                self.tts_status.setText("Complete step 1 to enable narration.")
        if hasattr(self, "video_status") and not self.stage_completed[2]:
            self.video_status.setText("Complete steps 1–3 to enable video export.")
        self._set_busy(False)

    def _reset_downstream_stages(self):
        self.stage_completed = [False, False, False, False]
        self.audio_path = None
        self.generated_images = {}
        self.current_pil = None
        self.pending_image_jobs = []
        self.save_audio_btn.setEnabled(False)
        self.play_audio_btn.setEnabled(False)
        if self.media_player is not None:
            self.media_player.stop()
        self.tts_status.setText("Story changed. Generate a new narration.")
        self.video_status.setText("Complete steps 1–3 to enable video export.")
        self.image_label._pix = None
        self.image_label.setText("No image yet")
        self.progress.setVisible(False)
        self.video_vertical_check.setChecked(False)
        self.video_landscape_check.setChecked(False)
        self.video_vertical_check.setEnabled(False)
        self.video_landscape_check.setEnabled(False)
        self._refresh_stage_access()

    def _complete_story_stage(self):
        if not self.story_view.toPlainText().strip():
            QMessageBox.information(self, "No story", "Generate or paste a story first.")
            return
        self._reset_downstream_stages()
        self.stage_completed[0] = True
        self._refresh_stage_access()
        self.statusBar().showMessage("Story marked complete — text-to-speech is now available.")

    def _on_story_edited(self):
        # Streaming output is read-only; once a completed story is edited, its
        # narration and visuals must be regenerated before video export.
        if (hasattr(self, "stage_completed") and self.stage_completed[0]
                and not self.story_view.isReadOnly()):
            self.stage_completed[0] = False
            self._reset_downstream_stages()
            self.statusBar().showMessage("Story edited — downstream stages have been reset.")

    def _go_next_from_story(self):
        if not self.stage_completed[0]:
            self._complete_story_stage()
        if self.stage_completed[0]:
            self.tabs.setCurrentIndex(1)

    def _go_next_from_tts(self):
        if not self.stage_completed[1] or not self.audio_path:
            QMessageBox.information(self, "Narration not ready", "Generate or load narration before continuing.")
            return
        self.tabs.setCurrentIndex(2)

    def _go_next_from_images(self):
        if not self.stage_completed[2] or not self.generated_images:
            QMessageBox.information(self, "Images not ready", "Generate or load at least one image before continuing.")
            return
        self.tabs.setCurrentIndex(3)

    def _load_story(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load story", "", "Text / Markdown (*.txt *.md);;All files (*)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.story_view.setPlainText(f.read())
            self.history = []
            self._complete_story_stage()
            self.statusBar().showMessage(f"Loaded story: {path}")
        except Exception as exc:
            self._error(f"Could not load story: {exc}")

    def _load_audio(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load narration audio", "", "Audio (*.wav *.mp3 *.m4a *.aac *.ogg *.flac);;All files (*)")
        if not path:
            return
        self.audio_path = path
        self.stage_completed[1] = True
        self.stage_completed[2] = bool(self.generated_images) and bool(self.audio_path)
        self.save_audio_btn.setEnabled(True)
        self.play_audio_btn.setEnabled(QMediaPlayer is not None)
        self.stop_audio_btn.setEnabled(False)
        self.tts_status.setText(f"Loaded audio: {path}")
        self._refresh_stage_access()
        self.tabs.setCurrentIndex(2)

    def _load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load illustration", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All files (*)")
        if not path:
            return
        try:
            from PIL import Image
            img = Image.open(path).convert("RGB")
            orientation = "portrait" if img.height > img.width else "landscape"
            target = os.path.join(self.workspace_dir, f"{self._story_base_name()}_{orientation}{os.path.splitext(path)[1] or '.png'}")
            if os.path.abspath(path) != os.path.abspath(target):
                shutil.copy2(path, target)
            self.generated_images[orientation] = target
            self.current_pil = img
            self.image_label.set_original(QPixmap(path))
            self.image_label.setText("")
            self.stage_completed[2] = bool(self.generated_images) and bool(self.audio_path)
            self.video_status.setText(f"Loaded {orientation} image: {path}")
            self._refresh_stage_access()
        except Exception as exc:
            self._error(f"Could not load image: {exc}")

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select language model", "", "GGUF (*.gguf)")
        if path:
            self.model_path.setText(path)

    def _browse_model_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select diffusers model folder")
        if path:
            self.model_id.setText(path)
            self.preset.setCurrentText(CUSTOM)

    def _apply_preset(self, name):
        if name == CUSTOM or name not in IMAGE_PRESETS:
            return
        mid, steps, guidance, size = IMAGE_PRESETS[name]
        self.model_id.setText(mid)
        self.steps.setValue(steps)
        self.guidance.setValue(guidance)
        self.size.setCurrentText(str(size))

    def _on_file_changed(self, text):
        self._update_backend_enabled()
        if text.strip() and self.preset.currentText() != CUSTOM:
            self.preset.blockSignals(True)
            self.preset.setCurrentText(CUSTOM)
            self.preset.blockSignals(False)

    def _update_backend_enabled(self):
        is_gguf = self.model_file.text().strip().lower().endswith(".gguf")
        self.backend.setEnabled(is_gguf)
        sdcpp = is_gguf and self.backend.currentText() == BACKEND_SDCPP
        for w in (self.vae_file, self.clip_file, self.t5_file):
            w.setEnabled(sdcpp)
        self.low_vram.setEnabled(not sdcpp)

    def _error(self, msg):
        self.progress.setVisible(False)
        self.tts_progress.setVisible(False)
        self.video_progress.setVisible(False)
        self.pending_image_jobs = []
        self._set_busy(False)
        self.statusBar().showMessage("Error")
        QMessageBox.critical(self, "Error", msg)

    # ----------------------------------------------------------------- LLM --
    def _unload_llm(self):
        if self.llm is not None:
            try:
                self.llm.close()
            except Exception:  # noqa: BLE001
                pass
        self.llm = None
        free_gpu_memory()
        self.llm_state.setText("● not loaded")
        self.statusBar().showMessage("Language model unloaded.")
        self._set_busy(False)

    def _load_llm(self):
        path = self.model_path.text().strip()
        self._unload_llm()  # free the old model before loading a new one
        self._pending_name = os.path.basename(path or LLM_FILE).lower()
        self._set_busy(True)
        self.llm_state.setText("● loading…")
        w = self._track(LLMLoader(path, self.n_ctx.value(), self.gpu_layers.value()))
        w.status.connect(self.statusBar().showMessage)
        w.path_resolved.connect(self.model_path.setText)
        w.loaded.connect(self._on_llm_loaded)
        w.failed.connect(lambda m: (self.llm_state.setText("● failed"), self._error(m)))
        w.start()

    def _on_llm_loaded(self, llm):
        self.llm = llm
        self.is_qwen3 = "qwen3" in self._pending_name
        self.think.setEnabled(self.is_qwen3)
        self.llm_state.setText("● ready")
        self.statusBar().showMessage(f"Loaded {self._pending_name}.")
        self._set_busy(False)

    def _no_think_suffix(self):
        if self.is_qwen3 and not self.think.isChecked():
            return "\n\n/no_think"
        return ""

    def _generate_story(self, continuing: bool):
        if self.llm is None:
            return
        self._reset_downstream_stages()
        no_think = self._no_think_suffix()

        if continuing:
            self.history.append({"role": "user", "content":
                                 "Continue the story from exactly where it left off. "
                                 "Do not repeat earlier text." + no_think})
            self.committed = self.story_view.toPlainText().rstrip() + "\n\n"
        else:
            premise = self.premise.toPlainText().strip() or "Surprise me."
            default_prompt = self.default_story_prompt.toPlainText().strip()
            if default_prompt:
                premise = default_prompt + "\n\n" + premise
            words = LENGTHS[self.length.currentText()]
            system = ("You are a gifted fiction author. Write vivid, well-paced prose with "
                      "strong imagery and natural dialogue. Output only the story, starting "
                      "with a title on the first line.")
            user = (f"Write a {self.genre.currentText()} story of about {words} words.\n"
                    f"Premise: {premise}{no_think}")
            self.history = [{"role": "system", "content": system},
                            {"role": "user", "content": user}]
            self.committed = ""

        self.raw = ""
        self.story_view.setPlainText(self.committed)
        self.story_view.setReadOnly(True)

        thinking = self.is_qwen3 and self.think.isChecked()
        w = self._track(StoryWorker(
            self.llm, list(self.history), self.max_tokens.value() + (2048 if thinking else 0),
            self.temp.value() if not thinking else min(self.temp.value(), 0.6),
            0.95 if thinking else 0.8, 20))
        self.story_worker = w
        w.token.connect(self._on_token)
        w.done.connect(self._on_story_done)
        w.failed.connect(self._on_story_failed)
        self._set_busy(True)
        self.statusBar().showMessage("Writing…")
        w.start()

    def _on_token(self, piece):
        self.raw += piece
        self.story_view.setPlainText(self.committed + clean_think(self.raw))
        sb = self.story_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_story_done(self):
        text = clean_think(self.raw).strip()
        self.history.append({"role": "assistant", "content": text})
        final_text = self.committed + text
        self.story_view.setPlainText(final_text)
        self.story_view.setReadOnly(False)
        self.story_worker = None
        self.stage_completed[0] = bool(self.story_view.toPlainText().strip())
        self._refresh_stage_access()
        self._set_busy(False)
        self.statusBar().showMessage("Story finished — text-to-speech is now available.")

    def _on_story_failed(self, message):
        self.story_view.setReadOnly(False)
        self.story_worker = None
        self._set_busy(False)
        self._error(message)

    def _stop_story(self):
        if self.story_worker is not None:
            self.story_worker.stop()
            self.stop_btn.setEnabled(False)
            self.statusBar().showMessage("Stopping generation…")

    def _apply_story_cleanup(self, remove_gaps=False, strip_markup=False):
        current = self.story_view.toPlainText()
        if not current.strip():
            QMessageBox.information(self, "No story", "Generate or load a story first.")
            return
        cleaned = self._clean_story_text(current, remove_gaps=remove_gaps,
                                         strip_markup=strip_markup)
        if strip_markup:
            custom_items = [item.strip() for item in self.purge_chars.text().split(",") if item.strip()]
            for item in custom_items:
                cleaned = cleaned.replace(item, "")
        cursor = self.story_view.textCursor()
        position = cursor.position()
        self.story_view.blockSignals(True)
        self.story_view.setPlainText(cleaned)
        cursor = self.story_view.textCursor()
        cursor.setPosition(min(position, len(cleaned)))
        self.story_view.setTextCursor(cursor)
        self.story_view.blockSignals(False)
        self._on_story_edited()
        self.statusBar().showMessage("Final story updated.")

    def _remove_story_blank_lines(self):
        self._apply_story_cleanup(remove_gaps=True)

    def _purge_story_markup(self):
        self._apply_story_cleanup(strip_markup=True)

    def _clear_story(self):
        self.history, self.committed, self.raw = [], "", ""
        self._reset_downstream_stages()
        self.story_view.clear()
        self._set_busy(False)

    def _prompt_from_story(self):
        story = self.story_view.toPlainText().strip()
        if not story:
            QMessageBox.information(self, "No story", "Generate or paste a story first.")
            return
        self._set_busy(True)
        self.statusBar().showMessage("Writing image prompt…")
        w = self._track(ImagePromptWorker(self.llm, story, self.style.text(),
                                          self._no_think_suffix()))
        w.result.connect(self._on_prompt_ready)
        w.failed.connect(self._error)
        w.start()

    def _on_prompt_ready(self, text):
        self.img_prompt.setPlainText(text)
        self._set_busy(False)
        self.statusBar().showMessage("Image prompt ready — edit it if you like, then generate.")

    # --------------------------------------------------------------- image --
    def _image_spec(self):
        return {
            "model_id": self.model_id.text().strip(),
            "file": self.model_file.text().strip(),
            "backend": self.backend.currentText(),
            "low_vram": True,
            "vae": self.vae_file.text().strip(),
            "clip_l": self.clip_file.text().strip(),
            "t5xxl": self.t5_file.text().strip(),
        }

    def _generate_image(self):
        prompt = self.img_prompt.toPlainText().strip()
        prefix = self.default_prompt.toPlainText().strip()
        if prefix:
            prompt = f"{prefix}, {prompt}" if prompt else prefix
        if not prompt:
            QMessageBox.information(self, "No prompt", "Enter an image prompt first.")
            return
        orientations = []
        if self.landscape_check.isChecked():
            orientations.append("landscape")
        if self.portrait_check.isChecked():
            orientations.append("portrait")
        if not orientations:
            QMessageBox.information(
                self, "Choose a format", "Tick landscape, portrait, or both before generating.")
            return
        spec = self._image_spec()
        if spec["file"] and not os.path.isfile(spec["file"]):
            QMessageBox.warning(self, "File not found", f"Model file not found:\n{spec['file']}")
            return
        base = int(self.size.currentText())
        wide_height = max(8, int(round((base * 9 / 16) / 8) * 8))
        # A new image pass replaces the previous set so the final stage cannot
        # accidentally combine images created from different prompts.
        self.generated_images = {}
        self.video_vertical_check.setChecked(False)
        self.video_landscape_check.setChecked(False)
        self.video_vertical_check.setEnabled(False)
        self.video_landscape_check.setEnabled(False)
        self.stage_completed[2] = False
        self.stage_completed[3] = False
        self._refresh_stage_access()
        for orientation in orientations:
            if orientation == "landscape":
                width, height = base, wide_height
            else:
                width, height = wide_height, base
            self.pending_image_jobs.append({
                "orientation": orientation, "width": width, "height": height,
                "spec": dict(spec), "prompt": prompt,
            })
        self._set_busy(True)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self._start_next_image_job()

    def _start_next_image_job(self):
        if not self.pending_image_jobs:
            self.progress.setVisible(False)
            self._set_busy(False)
            self.stage_completed[2] = bool(self.generated_images) and bool(self.audio_path)
            self._refresh_stage_access()
            self.statusBar().showMessage(
                "Image generation finished — final video export is now available.")
            return
        job = self.pending_image_jobs.pop(0)
        orientation = job["orientation"]
        self.statusBar().showMessage(f"Generating {orientation} image ({job['width']} × {job['height']})...")
        worker = self._track(ImageWorker(
            self.pipe_holder, job["spec"], job["prompt"], self.neg_prompt.text().strip(),
            self.steps.value(), self.guidance.value(), job["width"], job["height"],
            self.seed.value(), orientation))
        worker.status.connect(self.statusBar().showMessage)
        worker.progress.connect(self._on_img_progress)
        worker.image_ready.connect(self._on_image_ready)
        worker.failed.connect(self._error)
        worker.start()

    def _on_img_progress(self, step, total):
        self.progress.setRange(0, total)
        self.progress.setValue(step)

    def _on_image_ready(self, img, seed, orientation):
        self.current_pil = img
        image_path = os.path.join(self.workspace_dir, f"{self._story_base_name()}_{orientation}.png")
        img.save(image_path, format="PNG")
        self.generated_images[orientation] = image_path
        self.video_vertical_check.setEnabled("portrait" in self.generated_images)
        self.video_landscape_check.setEnabled("landscape" in self.generated_images)
        self.video_vertical_check.setChecked("portrait" in self.generated_images)
        self.video_landscape_check.setChecked("landscape" in self.generated_images)
        self.image_label.set_original(pil_to_pixmap(img))
        self.statusBar().showMessage(
            f"{orientation.title()} image saved (seed {seed}): {image_path}")
        self._start_next_image_job()

    def _generate_speech(self):
        story = self.story_view.toPlainText().strip()
        if not story or not self.stage_completed[0]:
            QMessageBox.information(self, "Story not ready", "Complete step 1 first.")
            return
        output_path = os.path.join(self.workspace_dir, self._story_base_name() + (".wav" if self.tts_engine.currentText().startswith("Pocket") else ".mp3"))
        # Re-running narration invalidates the previous final export until the
        # new audio is complete; already-generated images can still be reused.
        self.stage_completed[1] = False
        self.stage_completed[2] = False
        self.stage_completed[3] = False
        self.audio_path = None
        self._refresh_stage_access()
        self.save_audio_btn.setEnabled(False)
        self.play_audio_btn.setEnabled(False)
        self._set_busy(True)
        self.tts_progress.setVisible(True)
        self.tts_progress.setRange(0, 0)
        rate = self.tts_rate.currentText()
        self.speech_worker = self._track(SpeechWorker(
            story, self.tts_engine.currentText(), self.tts_voice.currentText(), rate, output_path))
        self.speech_worker.status.connect(self.statusBar().showMessage)
        self.speech_worker.done.connect(self._on_speech_done)
        self.speech_worker.failed.connect(self._error)
        self.speech_worker.start()

    def _on_speech_done(self, path):
        self.audio_path = path
        self.tts_progress.setVisible(False)
        self.save_audio_btn.setEnabled(True)
        self.play_audio_btn.setEnabled(QMediaPlayer is not None)
        self.stop_audio_btn.setEnabled(False)
        self.tts_status.setText(f"Narration ready: {path}")
        self.stage_completed[1] = True
        self.stage_completed[2] = bool(self.generated_images) and bool(self.audio_path)
        self._refresh_stage_access()
        if self.stage_completed[2]:
            self.video_status.setText("Narration and images ready. Create upload-ready videos.")
        self.statusBar().showMessage("Narration complete — image generation is now available.")

    def _toggle_audio_preview(self):
        if QMediaPlayer is None or not self.audio_path:
            QMessageBox.information(self, "Audio preview unavailable", "Install/enable PySide6 Qt Multimedia to play audio inside the app.")
            return
        from PySide6.QtCore import QUrl
        if self.media_player is None:
            self.media_player = QMediaPlayer(self)
            self.audio_output = QAudioOutput(self)
            self.media_player.setAudioOutput(self.audio_output)
            self.media_player.playbackStateChanged.connect(self._on_audio_playback_state)
        if self.media_player.source().toLocalFile() != os.path.abspath(self.audio_path):
            self.media_player.setSource(QUrl.fromLocalFile(os.path.abspath(self.audio_path)))
        if self.media_player.playbackState() == QMediaPlayer.PlayingState:
            self.media_player.pause()
            self.play_audio_btn.setText("Play audio")
            self.stop_audio_btn.setEnabled(False)
        else:
            self.media_player.play()
            self.play_audio_btn.setText("Pause audio")
            self.stop_audio_btn.setEnabled(True)

    def _stop_audio_preview(self):
        if self.media_player is not None:
            self.media_player.stop()
        self.play_audio_btn.setText("Play audio")
        self.stop_audio_btn.setEnabled(False)

    def _on_audio_playback_state(self, state):
        if QMediaPlayer is not None and state == QMediaPlayer.PlayingState:
            self.play_audio_btn.setText("Pause audio")
            self.stop_audio_btn.setEnabled(True)
        else:
            self.play_audio_btn.setText("Play audio")
            self.stop_audio_btn.setEnabled(False)

    def _save_story_prompt(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save story prompt", "story_prompt.txt", "Text (*.txt);;Markdown (*.md)")
        if path:
            try:
                Path(path).write_text(self.premise.toPlainText(), encoding="utf-8")
                self.statusBar().showMessage(f"Story prompt saved: {path}")
            except OSError as exc:
                self._error(f"Could not save story prompt: {exc}")

    def _load_story_prompt(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load story prompt", "", "Text (*.txt *.md);;All files (*)")
        if path:
            try:
                self.premise.setPlainText(Path(path).read_text(encoding="utf-8"))
            except OSError as exc:
                self._error(f"Could not load story prompt: {exc}")

    def _save_prompt(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save image prompt", self._story_base_name() + "_prompt.txt", "Text (*.txt);;All files (*)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(self.img_prompt.toPlainText())
                self.statusBar().showMessage(f"Prompt saved: {path}")
            except OSError as exc:
                self._error(f"Could not save prompt: {exc}")

    def _load_prompt(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load image prompt", "", "Text (*.txt *.md);;All files (*)")
        if path:
            try:
                self.img_prompt.setPlainText(Path(path).read_text(encoding="utf-8"))
            except Exception as exc:
                self._error(f"Could not load prompt: {exc}")

    def _save_audio_copy(self):
        if not self.audio_path or not os.path.isfile(self.audio_path):
            return
        audio_ext = os.path.splitext(self.audio_path)[1].lower()
        audio_filter = "WAV audio (*.wav)" if audio_ext == ".wav" else "MP3 audio (*.mp3)"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save narration", self._story_base_name() + audio_ext, audio_filter)
        if path:
            try:
                shutil.copy2(self.audio_path, path)
                self.tts_status.setText(f"Narration saved to: {path}")
            except OSError as exc:
                self._error(f"Could not save audio: {exc}")

    def _browse_ffmpeg(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select FFmpeg executable")
        if path:
            self.ffmpeg_path.setText(path)

    def _browse_video_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select video output folder")
        if path:
            self.video_output_dir.setText(path)

    def _create_videos(self):
        if not self.audio_path or not os.path.isfile(self.audio_path):
            QMessageBox.information(self, "Narration missing", "Complete step 2 first.")
            return
        jobs = []
        output_dir = self.video_output_dir.text().strip() or self.workspace_dir
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError as exc:
            self._error(f"Cannot create output folder: {exc}")
            return

        if self.video_vertical_check.isChecked():
            image = self.generated_images.get("portrait")
            if not image or not os.path.isfile(image):
                QMessageBox.information(
                    self, "Portrait image missing",
                    "Generate the portrait image in step 3, or untick the short-form export.")
                return
            jobs.append({
                "label": "Short-form vertical (Instagram / TikTok / YouTube Shorts)",
                "image": image,
                "output": os.path.join(output_dir, self._story_base_name() + "_short_form_9x16.mp4"),
                "width": 1080, "height": 1920,
            })
        if self.video_landscape_check.isChecked():
            image = self.generated_images.get("landscape")
            if not image or not os.path.isfile(image):
                QMessageBox.information(
                    self, "Landscape image missing",
                    "Generate the landscape image in step 3, or untick the long-form export.")
                return
            jobs.append({
                "label": "Long-form landscape (YouTube)",
                "image": image,
                "output": os.path.join(output_dir, self._story_base_name() + "_long_form_16x9.mp4"),
                "width": 1920, "height": 1080,
            })
        if not jobs:
            QMessageBox.information(self, "Choose a format", "Select at least one video format.")
            return

        ffmpeg = self.ffmpeg_path.text().strip() or "ffmpeg"
        resolved = ffmpeg if os.path.isfile(ffmpeg) else shutil.which(ffmpeg)
        if not resolved:
            QMessageBox.warning(
                self, "FFmpeg not found",
                "Install FFmpeg and add it to PATH, or browse to the ffmpeg executable.")
            return

        self._set_busy(True)
        self.video_progress.setVisible(True)
        self.video_progress.setRange(0, len(jobs))
        self.video_progress.setValue(0)
        self.video_worker = self._track(VideoWorker(resolved, self.audio_path, jobs))
        self.video_worker.status.connect(self.statusBar().showMessage)
        self.video_worker.progress.connect(self._on_video_progress)
        self.video_worker.done.connect(self._on_videos_done)
        self.video_worker.failed.connect(self._error)
        self.video_worker.start()

    def _on_video_progress(self, done, total):
        self.video_progress.setRange(0, total)
        self.video_progress.setValue(done)

    def _on_videos_done(self, paths):
        self.video_progress.setVisible(False)
        self.video_status.setText("Video export complete:\n" + "\n".join(paths))
        self.stage_completed[3] = True
        self._set_busy(False)
        self.statusBar().showMessage("Upload-ready MP4 export(s) created.")

    def _unload_image_model(self):
        self.pipe_holder.clear()
        free_gpu_memory()
        self.statusBar().showMessage("Image model unloaded.")

    # ---------------------------------------------------------------- save --
    def _save_story(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save story", self._story_base_name() + ".txt",
                                              "Text (*.txt);;Markdown (*.md)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.story_view.toPlainText())

    def _save_image(self):
        if self.current_pil is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save image", self._story_base_name() + ".png",
                                              "PNG (*.png);;JPEG (*.jpg)")
        if path:
            self.current_pil.save(path)

    def closeEvent(self, e):  # noqa: N802
        self._save_settings()
        if self.story_worker:
            self.story_worker.stop()
        for t in list(self.threads):
            t.wait(3000)
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
