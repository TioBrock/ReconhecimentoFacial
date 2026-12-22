
import os
from math import atan2, degrees
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from app.config import settings
from app.engine.illumination import (
    BRIGHT_DET_THRESHOLD,
    BRIGHT_FACE_THRESHOLD,
    DARK_DET_THRESHOLD,
    DARK_FACE_THRESHOLD,
    adaptive_gamma_lab,
    enhance_aligned_face,
)

os.environ.setdefault("DEEPFACE_HOME", settings.deepface_home)


class FaceEngine:
    """Local Dlib or OpenCV SFace/YuNet engine with optional FasNet liveness."""

    @property
    def name(self) -> str:
        if settings.face_model.lower() == "sface":
            return "opencv-sface-yunet"
        if settings.face_model.lower() == "auraface":
            return "onnx-auraface-v1-yunet"
        return f"deepface-{settings.face_model.lower()}"

    @property
    def model_version(self) -> str:
        if settings.face_model.lower() == "sface":
            return "SFace-YuNet-2026may"
        if settings.face_model.lower() == "auraface":
            return "AuraFace-v1-YuNet-2026may"
        return settings.face_model

    def __init__(self) -> None:
        self._model = None
        self._detector_model = None
        self._anti_spoof_model = None
        self._sface = None
        self._auraface = None
        self._yunet = None
        self._fasnet_v2 = None
        self._fasnet_v1se = None
        self._model_lock = Lock()

    def warmup(self) -> None:
        if settings.face_model.lower() in {"sface", "auraface"}:
            import onnxruntime as ort

            weights = Path(settings.deepface_home) / ".deepface" / "weights"
            sface_path = weights / ("glintr100.onnx" if settings.face_model.lower() == "auraface" else "face_recognition_sface_2021dec.onnx")
            yunet_path = weights / "face_detection_yunet_2026may.onnx"
            if not sface_path.is_file() or not yunet_path.is_file():
                raise RuntimeError("Pesos do engine/YuNet ausentes; execute scripts/download_models.py")
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = max(1, settings.ort_intra_op_threads)
            if settings.face_model.lower() == "sface":
                self._sface = cv2.FaceRecognizerSF_create(str(sface_path), "")
            else:
                self._auraface = ort.InferenceSession(str(sface_path), sess_options=options, providers=["CPUExecutionProvider"])
            self._yunet = cv2.FaceDetectorYN_create(
                str(yunet_path), "", (320, 320), 0.7, 0.3, 5000
            )
            if settings.require_anti_spoofing:
                self._fasnet_v2 = ort.InferenceSession(str(weights / "2.7_80x80_MiniFASNetV2.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
                self._fasnet_v1se = ort.InferenceSession(str(weights / "4_0_0_80x80_MiniFASNetV1SE.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
        else:
            from deepface.modules import modeling
            from deepface import DeepFace

            self._model = DeepFace.build_model(settings.face_model)
            self._detector_model = modeling.build_model(
                task="face_detector", model_name=settings.detector_backend
            )
        if settings.require_anti_spoofing and settings.face_model.lower() not in {"sface", "auraface"}:
            from deepface.modules import modeling
            self._detector_model = modeling.build_model(task="face_detector", model_name=settings.detector_backend)
            self._anti_spoof_model = modeling.build_model(task="spoofing", model_name="Fasnet")

    @property
    def ready(self) -> bool:
        if settings.face_model.lower() in {"sface", "auraface"}:
            model_ready = self._yunet is not None and (self._sface is not None or self._auraface is not None)
        else:
            model_ready = self._model is not None and self._detector_model is not None
        if settings.face_model.lower() in {"sface", "auraface"}:
            spoof_ready = not settings.require_anti_spoofing or (self._fasnet_v2 is not None and self._fasnet_v1se is not None)
        else:
            spoof_ready = not settings.require_anti_spoofing or (
            self._detector_model is not None and self._anti_spoof_model is not None
            )
        return model_ready and spoof_ready

    def embed(self, image_bytes: bytes) -> list[float]:
        return self.analyze(image_bytes).embedding

    def analyze(self, image_bytes: bytes, allow_background_faces: bool = False) -> "FaceAnalysis":
        # OpenCV's mutable detector input size and model sessions are shared by
        # request threads; serialize inference while leaving the HTTP loop free.
        with self._model_lock:
            return self._analyze_unlocked(image_bytes, allow_background_faces)

    def _analyze_unlocked(self, image_bytes: bytes, allow_background_faces: bool = False) -> "FaceAnalysis":
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Arquivo inválido; envie uma imagem JPEG ou PNG")
        if max(image.shape[:2]) > 1280:
            scale = 1280 / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if not self.ready:
            self.warmup()
        if settings.face_model.lower() in {"sface", "auraface"}:
            return self._analyze_sface(image, allow_background_faces)
        from deepface import DeepFace
        from deepface.modules import detection
        faces = detection.extract_faces(
            img_path=image,
            detector_backend=settings.detector_backend,
            enforce_detection=True,
            max_faces=4,
            anti_spoofing=settings.require_anti_spoofing,
            color_face="bgr",
            normalize_face=False,
        )
        if len(faces) != 1:
            raise ValueError("A captura deve conter exatamente um rosto")
        face_info = faces[0]
        if settings.require_anti_spoofing and not face_info.get("is_real", False):
            raise ValueError("A verificação anti-fraude rejeitou a captura")
        x, y, width, height = (int(face_info["facial_area"][key]) for key in ("x", "y", "w", "h"))
        if min(width, height) < 80:
            raise ValueError("Rosto muito pequeno; aproxime-se da câmera")
        face = image[max(y, 0):max(y, 0) + height, max(x, 0):max(x, 0) + width]
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if brightness < 35 or brightness > 220:
            raise ValueError("Iluminação inadequada; ajuste a luz e tente novamente")
        if sharpness < 35:
            raise ValueError("Imagem borrada; mantenha o rosto imóvel")
        results = DeepFace.represent(
            img_path=face_info["face"],
            model_name=settings.face_model,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            anti_spoofing=False,
        )
        if not results:
            raise ValueError("Não foi possível gerar o vetor facial")
        result = results[0]
        embedding = np.asarray(result["embedding"], dtype=np.float32)
        quality = min(1.0, max(0.0, min(sharpness / 150.0, face_info.get("confidence", 1.0))))
        return FaceAnalysis(
            embedding=[float(value) for value in embedding],
            quality=quality,
            anti_spoof_passed=bool(face_info.get("is_real", True)),
        )

    def _analyze_sface(self, image: np.ndarray, allow_background_faces: bool = False) -> "FaceAnalysis":
        assert self._yunet is not None and (self._sface is not None or self._auraface is not None)
        adaptive_on = settings.adaptive_illumination.lower() == "auto"
        self._yunet.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self._yunet.detect(image)
        if (faces is None or len(faces) == 0) and adaptive_on:
            det_image, det_mode = adaptive_gamma_lab(
                image, dark_threshold=DARK_DET_THRESHOLD, bright_threshold=BRIGHT_DET_THRESHOLD
            )
            if det_mode != "raw":
                self._yunet.setInputSize((det_image.shape[1], det_image.shape[0]))
                _, faces = self._yunet.detect(det_image)
        if faces is None or len(faces) == 0:
            raise ValueError("Rosto não detectado; centralize o rosto e ajuste a luz")
        if len(faces) != 1:
            if not allow_background_faces or len(faces) > 8:
                raise ValueError("A captura deve conter exatamente um rosto")
            ordered = sorted(faces, key=lambda row: float(row[2] * row[3]), reverse=True)
            primary_area = float(ordered[0][2] * ordered[0][3])
            if float(ordered[1][2] * ordered[1][3]) >= primary_area / 2.5:
                raise ValueError("Há mais de um rosto próximo ou ambíguo")
            face = ordered[0]
        else:
            face = faces[0]
        if min(float(face[2]), float(face[3])) < settings.min_face_size:
            raise ValueError("Rosto muito pequeno; aproxime-se da câmera")
        landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
        eye_delta = landmarks[1] - landmarks[0]
        eye_span = max(float(np.linalg.norm(eye_delta)), 1.0)
        roll = abs(degrees(atan2(float(eye_delta[1]), float(eye_delta[0]))))
        yaw = abs(float(landmarks[2, 0] - (landmarks[0, 0] + landmarks[1, 0]) / 2) / eye_span)
        if roll > settings.max_face_roll_degrees:
            raise ValueError("Mantenha a cabeça reta; reduza a inclinação")
        if yaw > settings.max_face_yaw_ratio:
            raise ValueError("Olhe mais de frente para a câmera")
        if settings.face_model.lower() == "sface":
            aligned_raw = self._sface.alignCrop(image, face)
        else:
            aligned_raw = self._align_auraface(image, face)

        raw_gray = cv2.cvtColor(aligned_raw, cv2.COLOR_BGR2GRAY)
        raw_inner = raw_gray[18:98, 22:90]
        raw_mean = float(raw_inner.mean())
        if adaptive_on:
            if raw_mean < 12.0 or raw_mean > 246.0:
                raise ValueError("Iluminação inadequada; ajuste a luz e tente novamente")
            aligned, illum_mode = enhance_aligned_face(aligned_raw)
        else:
            aligned, illum_mode = aligned_raw, "raw"

        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Measure clipping on the central face area so dark hair or bright wall
        # corners near the border of the 112x112 crop do not trigger false rejects.
        inner = gray[18:98, 22:90]
        clipped = float(np.mean((inner < 5) | (inner > 250)))
        if brightness < 35 or brightness > 220:
            raise ValueError("Iluminação inadequada; ajuste a luz e tente novamente")
        clip_limit = 0.18 if illum_mode != "raw" else 0.15
        if clipped > clip_limit:
            raise ValueError("Há áreas estouradas ou escuras; ajuste a iluminação")
        if sharpness < 35:
            raise ValueError("Imagem borrada; mantenha o rosto imóvel")
        if settings.require_anti_spoofing:
            # Never feed CLAHE/bilateral output to MiniFASNet (harms liveness cues).
            # When exposure is severely dark or overexposed, fall back to pure LAB gamma.
            if adaptive_on and illum_mode != "raw":
                spoof_image, _ = adaptive_gamma_lab(
                    image,
                    dark_threshold=DARK_FACE_THRESHOLD,
                    bright_threshold=BRIGHT_FACE_THRESHOLD,
                )
            else:
                spoof_image = image
            if not self._check_fasnet(spoof_image, face[:4]):
                raise ValueError("ANTI_SPOOF: A verificação anti-fraude rejeitou a captura")

        embedding = self._extract_normalized_embedding(aligned)
        if settings.enable_flip_tta:
            flipped = self._extract_normalized_embedding(cv2.flip(aligned, 1))
            embedding = embedding + flipped
            flip_norm = float(np.linalg.norm(embedding))
            if not np.isfinite(flip_norm) or flip_norm <= 1e-12:
                raise ValueError(f"O modelo {self.model_version} gerou um vetor inválido")
            embedding /= flip_norm
        detector_score = float(face[14])
        quality = min(1.0, max(0.0, min(sharpness / 150.0, detector_score)))
        return FaceAnalysis(
            embedding=[float(value) for value in embedding],
            quality=quality,
            anti_spoof_passed=True,
            illumination_mode=illum_mode,
        )

    def _extract_normalized_embedding(self, aligned: np.ndarray) -> np.ndarray:
        if settings.face_model.lower() == "sface":
            embedding = np.asarray(self._sface.feature(aligned), dtype=np.float32).reshape(-1)
        else:
            input_tensor = np.ascontiguousarray(
                np.transpose(aligned[:, :, ::-1].astype(np.float32) / 127.5 - 1.0, (2, 0, 1))[None, ...]
            )
            embedding = np.asarray(
                self._auraface.run(None, {self._auraface.get_inputs()[0].name: input_tensor})[0],
                dtype=np.float32,
            ).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"O modelo {self.model_version} gerou um vetor inválido")
        return embedding / norm

    def _align_auraface(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        # YuNet points are right-eye, left-eye, nose, right-mouth, left-mouth.
        target = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]], dtype=np.float32)
        source = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
        transform, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
        if transform is None:
            raise ValueError("Não foi possível alinhar o rosto")
        return cv2.warpAffine(image, transform, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def _check_fasnet(self, image: np.ndarray, bbox: tuple[float, ...] | np.ndarray) -> bool:
        label, score = self._fasnet_predict(image, bbox)
        return label == 1 and score >= settings.anti_spoof_min_score

    def _fasnet_predict(self, image: np.ndarray, bbox: tuple[float, ...] | np.ndarray) -> tuple[int, float]:
        try:
            h, w = image.shape[:2]
            x, y, bw, bh = [float(v) for v in bbox]
            def crop(scale: float) -> np.ndarray:
                scale = min((h - 1) / bh, (w - 1) / bw, scale)
                nw, nh = bw * scale, bh * scale
                cx, cy = bw / 2 + x, bh / 2 + y
                x1, y1, x2, y2 = cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2
                if x1 < 0: x2 -= x1; x1 = 0
                if y1 < 0: y2 -= y1; y1 = 0
                if x2 > w - 1: x1 -= x2 - w + 1; x2 = w - 1
                if y2 > h - 1: y1 -= y2 - h + 1; y2 = h - 1
                return cv2.resize(image[int(y1):int(y2)+1, int(x1):int(x2)+1], (80,80))
            def infer(session, frame):
                tensor = frame.astype(np.float32)[None, ...]
                return session.run(None, {session.get_inputs()[0].name: tensor})[0]
            p1 = infer(self._fasnet_v2, crop(2.7))
            p2 = infer(self._fasnet_v1se, crop(4.0))
            prediction = np.asarray(p1, dtype=np.float32) + np.asarray(p2, dtype=np.float32)
            label = int(np.argmax(prediction))
            score = float(prediction.reshape(-1)[label] / 2)
            return label, score
        except Exception as exc:
            raise RuntimeError("FasNet inference failed; rejecting capture") from exc


@dataclass(frozen=True)
class FaceAnalysis:
    embedding: list[float]
    quality: float
    anti_spoof_passed: bool
    illumination_mode: str = "raw"


face_engine = FaceEngine()

