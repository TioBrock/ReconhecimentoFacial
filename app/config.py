from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent.parent
SUPPORTED_FACE_MODELS = ("sface", "auraface")


class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str = f"sqlite:///{ROOT / 'data' / 'attendance.db'}"
    database_pool_pre_ping: bool = True
    database_pool_recycle_seconds: int = 1800
    database_connect_timeout_seconds: int = 10
    api_key: str = "change-me"
    default_school_id: str = "default"
    enable_admin_ui: bool = True
    enable_docs: bool = True
    embedding_encryption_key: str = ""
    weights_dir: str = str(ROOT / "data" / "weights")
    face_model: str = "SFace"
    allow_non_adult_biometrics: bool = False
    threshold_sface_adult: float = 0.50
    threshold_sface_teen: float = 0.48
    threshold_sface_child: float = 0.45
    threshold_auraface_adult: float = 0.55
    threshold_auraface_teen: float = 0.52
    threshold_auraface_child: float = 0.48
    match_margin_sface: float = 0.02
    match_margin_auraface: float = 0.02
    match_aggregation: str = "prototype"
    min_valid_frames: int = 3
    anti_spoof_min_score: float = 0.50
    min_face_size: int = 80
    allow_background_faces: bool = False
    adaptive_illumination: str = "auto"
    enable_flip_tta: bool = True
    multi_frame_fusion: str = "hybrid"
    ort_intra_op_threads: int = 4
    enrollment_min_templates: int = 5
    enrollment_max_intra_distance: float = 0.60
    enrollment_max_intra_distance_sface: float = 0.55
    enrollment_max_intra_distance_auraface: float = 0.60
    max_face_yaw_ratio: float = 0.55
    max_face_roll_degrees: float = 25.0
    require_anti_spoofing: bool = True
    max_image_bytes: int = 8 * 1024 * 1024
    max_images: int = 5

    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def face_model_key(self) -> str:
        key = self.face_model.strip().lower()
        if key not in SUPPORTED_FACE_MODELS:
            supported = ", ".join(SUPPORTED_FACE_MODELS)
            raise ValueError(f"FACE_MODEL deve ser um de [{supported}]; recebido: {self.face_model!r}")
        return key

    @property
    def weights_path(self) -> Path:
        path = Path(self.weights_dir).expanduser()
        return path if path.is_absolute() else ROOT / path


settings = Settings()
