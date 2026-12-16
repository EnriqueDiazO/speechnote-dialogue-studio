"""Persisted visual preferences; no TTS or media side effects."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields, replace

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
NATIVE_WAVE_STYLES = ("point", "line", "p2p", "cline")
WAVE_STYLES = (*NATIVE_WAVE_STYLES, "bars", "bars_symmetric", "continuous")
WAVE_STYLE_LABELS = {
    "point": "Puntos",
    "line": "Líneas",
    "p2p": "Puntos conectados",
    "cline": "Líneas centradas",
    "bars": "Barras",
    "bars_symmetric": "Barras simétricas",
    "continuous": "Onda continua",
}
AMPLITUDE_SCALES = ("lin", "sqrt", "cbrt", "log")
BACKGROUND_TYPES = {
    "solid": "Color sólido",
    "custom": "Video personalizado",
    "transparent": "Transparente",
}


def validate_color(value: str) -> None:
    if not HEX_COLOR.fullmatch(value):
        raise ValueError("El color debe tener formato #RRGGBB")


@dataclass(frozen=True)
class TextOverlaySettings:
    x_percent: int = 50
    y_percent: int = 10
    size_percent: int = 100
    opacity_percent: int = 100

    @classmethod
    def from_dict(cls, data: object, *, y_percent: int) -> TextOverlaySettings:
        default = cls(y_percent=y_percent)
        if not isinstance(data, dict):
            return default
        values = {key: value for key, value in data.items() if key in vars(default)}
        return replace(default, **values)

    def validate(self) -> None:
        if not 0 <= self.x_percent <= 100 or not 0 <= self.y_percent <= 100:
            raise ValueError("Posición del texto fuera de rango")
        if not 50 <= self.size_percent <= 200:
            raise ValueError("Tamaño del texto fuera de rango")
        if not 0 <= self.opacity_percent <= 100:
            raise ValueError("Opacidad del texto fuera de rango")


@dataclass
class VideoSettings:
    enabled: bool = False
    aspect: str = "16:9"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    background_color: str = "#000000"
    show_wave: bool = True
    wave_style: str = "line"
    wave_width_percent: int = 80
    wave_height_percent: int = 24
    wave_y_percent: int = 57
    wave_x_percent: int = 50
    wave_opacity: int = 100
    wave_color: str = "#FFFFFF"
    use_speaker_colors: bool = True
    wave_line_width: int = 1
    wave_point_size: int = 2
    wave_bar_width: int = 8
    wave_bar_gap: int = 6
    wave_amplitude_percent: int = 100
    wave_amplitude_scale: str = "lin"
    show_names: bool = True
    show_subtitles: bool = False
    show_background_video: bool = True
    video_fit: str = "contain"
    short_video: str = "loop"
    background_type: str | None = None
    name_layout: TextOverlaySettings = field(default_factory=TextOverlaySettings)
    subtitle_layout: TextOverlaySettings = field(
        default_factory=lambda: TextOverlaySettings(y_percent=92)
    )
    transparent_text_boxes: bool = False
    include_webm_audio: bool = True

    @classmethod
    def from_dict(cls, data: object) -> VideoSettings:
        if not isinstance(data, dict):
            return cls()
        fields = cls.__dataclass_fields__
        values = {key: value for key, value in data.items() if key in fields}
        values["name_layout"] = TextOverlaySettings.from_dict(data.get("name_layout"), y_percent=10)
        values["subtitle_layout"] = TextOverlaySettings.from_dict(
            data.get("subtitle_layout"), y_percent=92
        )
        return cls(**values)

    @property
    def effective_background_type(self) -> str:
        return self.background_type or ("custom" if self.show_background_video else "solid")

    def validate(self) -> None:
        if self.aspect not in {"16:9", "9:16"}:
            raise ValueError("Relación de aspecto no válida")
        if (self.width, self.height) not in {
            (1920, 1080),
            (1280, 720),
            (1080, 1920),
            (720, 1280),
            (640, 360),
            (360, 640),
        }:
            raise ValueError("Resolución de video no admitida")
        if (self.width > self.height) != (self.aspect == "16:9"):
            raise ValueError("La resolución no coincide con la orientación")
        if self.fps not in {24, 25, 30, 60}:
            raise ValueError("FPS no admitidos")
        validate_color(self.background_color)
        if self.wave_style not in WAVE_STYLES:
            raise ValueError("Estilo de onda no válido")
        if not 20 <= self.wave_width_percent <= 100:
            raise ValueError("Ancho de onda fuera de rango")
        if not 8 <= self.wave_height_percent <= 50:
            raise ValueError("Alto de onda fuera de rango")
        if not 0 <= self.wave_y_percent <= 100:
            raise ValueError("Posición de onda fuera de rango")
        if not 0 <= self.wave_x_percent <= 100:
            raise ValueError("Posición horizontal fuera de rango")
        if not 20 <= self.wave_opacity <= 100:
            raise ValueError("Opacidad de onda fuera de rango")
        validate_color(self.wave_color)
        if not 1 <= self.wave_line_width <= 6 or not 1 <= self.wave_point_size <= 8:
            raise ValueError("Grosor de línea o tamaño de punto fuera de rango")
        if not 2 <= self.wave_bar_width <= 30 or not 0 <= self.wave_bar_gap <= 30:
            raise ValueError("Ancho o separación de barras fuera de rango")
        if not 10 <= self.wave_amplitude_percent <= 100:
            raise ValueError("Altura máxima de amplitud fuera de rango")
        if self.wave_amplitude_scale not in AMPLITUDE_SCALES:
            raise ValueError("Escala de amplitud no válida")
        if self.video_fit not in {"contain", "cover"}:
            raise ValueError("Ajuste de video no válido")
        if self.short_video not in {"loop", "hold"}:
            raise ValueError("Política de video corto no válida")
        if self.background_type is not None and self.background_type not in BACKGROUND_TYPES:
            raise ValueError("Tipo de fondo no válido")
        self.name_layout.validate()
        self.subtitle_layout.validate()
        if not isinstance(self.transparent_text_boxes, bool):
            raise ValueError("La caja de texto debe ser booleana")
        if not isinstance(self.include_webm_audio, bool):
            raise ValueError("La selección de audio WebM debe ser booleana")


@dataclass(frozen=True)
class WaveOptions:
    style: str
    color: str
    width_percent: int
    height_percent: int
    x_percent: int
    y_percent: int
    opacity: int
    line_width: int
    point_size: int
    bar_width: int
    bar_gap: int
    amplitude_percent: int
    amplitude_scale: str

    @classmethod
    def from_settings(cls, settings: VideoSettings, color: str) -> WaveOptions:
        return cls(
            settings.wave_style,
            color,
            settings.wave_width_percent,
            settings.wave_height_percent,
            settings.wave_x_percent,
            settings.wave_y_percent,
            settings.wave_opacity,
            settings.wave_line_width,
            settings.wave_point_size,
            settings.wave_bar_width,
            settings.wave_bar_gap,
            settings.wave_amplitude_percent,
            settings.wave_amplitude_scale,
        )

    def validate(self) -> None:
        data = VideoSettings(
            wave_style=self.style,
            wave_color=self.color,
            wave_width_percent=self.width_percent,
            wave_height_percent=self.height_percent,
            wave_x_percent=self.x_percent,
            wave_y_percent=self.y_percent,
            wave_opacity=self.opacity,
            wave_line_width=self.line_width,
            wave_point_size=self.point_size,
            wave_bar_width=self.bar_width,
            wave_bar_gap=self.bar_gap,
            wave_amplitude_percent=self.amplitude_percent,
            wave_amplitude_scale=self.amplitude_scale,
        )
        data.validate()


@dataclass
class WaveOverride:
    """Only specified fields replace general or speaker defaults."""

    style: str | None = None
    color: str | None = None
    width_percent: int | None = None
    height_percent: int | None = None
    x_percent: int | None = None
    y_percent: int | None = None
    opacity: int | None = None
    line_width: int | None = None
    point_size: int | None = None
    bar_width: int | None = None
    bar_gap: int | None = None
    amplitude_percent: int | None = None
    amplitude_scale: str | None = None

    @classmethod
    def from_dict(cls, data: object) -> WaveOverride | None:
        if not isinstance(data, dict):
            return None
        names = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})

    def apply(self, base: WaveOptions) -> WaveOptions:
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        result = replace(base, **{key: value for key, value in values.items() if value is not None})
        result.validate()
        return result

    def validate(self) -> None:
        self.apply(WaveOptions.from_settings(VideoSettings(), "#FFFFFF"))


def visual_defaults_from_legacy(color_key: str) -> str:
    """Stable colors for projects that precede the visual controls."""
    return {
        "professor": "#2196F3",
        "student": "#4CAF50",
        "accent": "#2196F3",
        "blue": "#2196F3",
        "sage": "#4CAF50",
        "clay": "#FF9800",
    }.get(color_key, "#2196F3")
