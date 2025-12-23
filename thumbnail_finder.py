#!/usr/bin/env python3
"""
Thumbnail Finder - Encontra os melhores momentos de um vídeo para thumbnail.

Analisa vídeos MP4 para encontrar frames onde o rosto aparece em tela cheia
com expressões interessantes (sorriso, surpresa, concentração, etc).

Uso:
    python thumbnail_finder.py video.mp4
    python thumbnail_finder.py video.mp4 --output ./minhas_thumbs
    python thumbnail_finder.py video.mp4 --min-face-ratio 0.4 --fps 2
"""

import argparse
import sys
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
from fer.fer import FER
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn, TaskProgressColumn
from rich.table import Table
from rich.text import Text
from rich import box


console = Console()


@dataclass
class FrameAnalysis:
    """Resultado da análise de um frame."""
    timestamp_seconds: float
    frame: np.ndarray
    face_ratio: float
    expression: str
    confidence: float
    sharpness: float

    def score(self) -> float:
        """Calcula um score combinado para ranking."""
        return (self.face_ratio * 0.3) + (self.confidence * 0.5) + (min(self.sharpness, 500) / 500 * 0.2)


@dataclass
class ProcessingStats:
    """Estatísticas de processamento em tempo real."""
    frames_processed: int = 0
    frames_with_face: int = 0
    frames_sharp: int = 0
    frames_eyes_closed: int = 0
    candidates_found: int = 0
    current_timestamp: float = 0
    video_duration: float = 0
    expressions: dict = None

    def __post_init__(self):
        if self.expressions is None:
            self.expressions = {}


class ThumbnailFinder:
    """Encontra os melhores frames para thumbnail em um vídeo."""

    INTERESTING_EXPRESSIONS = {'happy', 'surprise', 'neutral', 'angry'}

    EXPRESSION_EMOJI = {
        'happy': '😊',
        'surprise': '😲',
        'neutral': '😐',
        'angry': '😠',
        'sad': '😢',
        'fear': '😨',
        'disgust': '🤢',
    }

    def __init__(
        self,
        min_face_ratio: float = 0.15,
        min_confidence: float = 0.4,
        min_sharpness: float = 100.0,
        sample_fps: float = 1.0,
        min_results: int = 5,
    ):
        self.min_face_ratio = min_face_ratio
        self.min_confidence = min_confidence
        self.min_sharpness = min_sharpness
        self.sample_fps = sample_fps
        self.min_results = min_results
        self.stats = ProcessingStats()

        # Usa Haar Cascade do OpenCV para detecção de rosto e olhos
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.expression_detector = FER(mtcnn=False)
        self.require_open_eyes = False

    def _format_timestamp(self, seconds: float) -> str:
        """Formata segundos como HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _calculate_sharpness(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def _get_face_ratio(self, frame: np.ndarray) -> tuple[float, tuple] | tuple[None, None]:
        """Detecta rosto usando Haar Cascade e retorna a proporção do maior rosto e sua bbox."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            return None, None

        # Pega o maior rosto
        frame_area = frame.shape[0] * frame.shape[1]
        max_ratio = 0
        best_face = None

        for (x, y, w, h) in faces:
            face_area = w * h
            ratio = face_area / frame_area
            if ratio > max_ratio:
                max_ratio = ratio
                best_face = (x, y, w, h)

        return max_ratio, best_face

    def _has_open_eyes(self, frame: np.ndarray, face_bbox: tuple) -> bool:
        """Verifica se os olhos estão abertos na região do rosto."""
        if face_bbox is None:
            return False

        x, y, w, h = face_bbox
        # Região superior do rosto (onde ficam os olhos)
        eye_region_y = y + int(h * 0.15)
        eye_region_h = int(h * 0.4)
        face_roi = frame[eye_region_y:eye_region_y + eye_region_h, x:x + w]

        if face_roi.size == 0:
            return False

        gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        eyes = self.eye_cascade.detectMultiScale(
            gray_roi,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(int(w * 0.1), int(w * 0.1))
        )

        # Precisa detectar pelo menos 1 olho (2 seria ideal, mas 1 já indica olhos abertos)
        return len(eyes) >= 1

    def _get_expression(self, frame: np.ndarray) -> tuple[str, float] | None:
        result = self.expression_detector.detect_emotions(frame)

        if not result:
            return None

        emotions = result[0]['emotions']
        filtered = {k: v for k, v in emotions.items() if k in self.INTERESTING_EXPRESSIONS}

        if not filtered:
            return None

        expression = max(filtered, key=filtered.get)
        confidence = filtered[expression]

        return expression, confidence

    def _get_video_info(self, video_path: Path) -> dict:
        """Obtém informações do vídeo."""
        cap = cv2.VideoCapture(str(video_path))
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        info['duration'] = info['total_frames'] / info['fps'] if info['fps'] > 0 else 0
        cap.release()
        return info

    def _create_stats_panel(self) -> Panel:
        """Cria painel de estatísticas em tempo real."""
        stats_text = Text()

        stats_text.append("📍 Posição: ", style="bold")
        stats_text.append(f"{self._format_timestamp(self.stats.current_timestamp)}", style="cyan")
        stats_text.append(f" / {self._format_timestamp(self.stats.video_duration)}\n")

        stats_text.append("\n📊 ", style="bold")
        stats_text.append("Processamento:\n", style="bold yellow")
        stats_text.append(f"   Frames analisados: ", style="dim")
        stats_text.append(f"{self.stats.frames_processed}\n", style="white")
        stats_text.append(f"   Com rosto grande:  ", style="dim")
        stats_text.append(f"{self.stats.frames_with_face}\n", style="green" if self.stats.frames_with_face > 0 else "white")
        stats_text.append(f"   Nítidos:           ", style="dim")
        stats_text.append(f"{self.stats.frames_sharp}\n", style="green" if self.stats.frames_sharp > 0 else "white")
        if self.stats.frames_eyes_closed > 0:
            stats_text.append(f"   Olhos fechados:    ", style="dim")
            stats_text.append(f"{self.stats.frames_eyes_closed} (pulados)\n", style="yellow")

        stats_text.append("\n🎯 ", style="bold")
        stats_text.append("Candidatos: ", style="bold green")
        stats_text.append(f"{self.stats.candidates_found}\n", style="bold white")

        if self.stats.expressions:
            stats_text.append("\n😊 ", style="bold")
            stats_text.append("Expressões:\n", style="bold magenta")
            for expr, count in sorted(self.stats.expressions.items(), key=lambda x: -x[1]):
                emoji = self.EXPRESSION_EMOJI.get(expr, '•')
                stats_text.append(f"   {emoji} {expr}: ", style="dim")
                stats_text.append(f"{count}\n", style="white")

        return Panel(stats_text, title="[bold blue]Estatísticas", border_style="blue", box=box.ROUNDED)

    def _create_config_panel(self, video_path: Path, video_info: dict, min_results: int = 5) -> Panel:
        """Cria painel de configuração."""
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Key", style="dim")
        table.add_column("Value", style="cyan")

        table.add_row("Vídeo", video_path.name)
        table.add_row("Resolução", f"{video_info['width']}x{video_info['height']}")
        table.add_row("Duração", self._format_timestamp(video_info['duration']))
        table.add_row("FPS Original", f"{video_info['fps']:.1f}")
        table.add_row("", "")
        table.add_row("Amostragem", f"{self.sample_fps} fps")
        table.add_row("Rosto mín.", f"{self.min_face_ratio:.0%} da tela")
        table.add_row("Confiança mín.", f"{self.min_confidence:.0%}")
        table.add_row("Nitidez mín.", f"{self.min_sharpness:.0f}")
        table.add_row("Mín. resultados", f"{min_results} (auto-ajusta)")
        table.add_row("Olhos abertos", "✓ Sim" if self.require_open_eyes else "Não")

        return Panel(table, title="[bold cyan]Configuração", border_style="cyan", box=box.ROUNDED)

    def analyze_video(self, video_path: Path) -> list[FrameAnalysis]:
        """Analisa o vídeo e retorna os melhores frames para thumbnail."""
        results = []
        video_info = self._get_video_info(video_path)

        self.stats = ProcessingStats()
        self.stats.video_duration = video_info['duration']

        frame_interval = int(video_info['fps'] / self.sample_fps)
        if frame_interval < 1:
            frame_interval = 1

        frames_to_process = video_info['total_frames'] // frame_interval

        console.print()
        console.print(Panel.fit(
            "[bold magenta]🎬 Thumbnail Finder[/bold magenta]\n"
            "[dim]Encontrando os melhores momentos para sua thumbnail...[/dim]",
            border_style="magenta"
        ))
        console.print()

        console.print(self._create_config_panel(video_path, video_info, self.min_results))
        console.print()

        cap = cv2.VideoCapture(str(video_path))

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=40),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            console=console,
            expand=False
        ) as progress:

            task = progress.add_task("Analisando vídeo...", total=frames_to_process)

            frame_count = 0
            processed_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % frame_interval == 0:
                    self.stats.frames_processed += 1
                    self.stats.current_timestamp = frame_count / video_info['fps']

                    # 1. Calcula nitidez
                    sharpness = self._calculate_sharpness(frame)
                    if sharpness >= self.min_sharpness:
                        self.stats.frames_sharp += 1

                    # 2. Detecta rosto (coleta TODOS com rosto, independente do tamanho)
                    face_ratio, face_bbox = self._get_face_ratio(frame)
                    if face_ratio is not None:
                        if face_ratio >= self.min_face_ratio:
                            self.stats.frames_with_face += 1

                        # 2.5. Verifica olhos abertos (se requisitado)
                        eyes_open = True
                        if self.require_open_eyes:
                            eyes_open = self._has_open_eyes(frame, face_bbox)
                            if not eyes_open:
                                self.stats.frames_eyes_closed += 1
                                processed_count += 1
                                progress.update(task, completed=processed_count)
                                frame_count += 1
                                continue  # Pula frames com olhos fechados

                        # 3. Detecta expressão (coleta TODAS, independente da confiança)
                        expression_result = self._get_expression(frame)
                        if expression_result is not None:
                            expression, confidence = expression_result
                            if confidence >= self.min_confidence and face_ratio >= self.min_face_ratio and sharpness >= self.min_sharpness:
                                self.stats.candidates_found += 1
                            self.stats.expressions[expression] = self.stats.expressions.get(expression, 0) + 1

                            # Guarda TODOS os frames com rosto e expressão detectados
                            results.append(FrameAnalysis(
                                timestamp_seconds=self.stats.current_timestamp,
                                frame=frame.copy(),
                                face_ratio=face_ratio,
                                expression=expression,
                                confidence=confidence,
                                sharpness=sharpness,
                            ))

                    processed_count += 1
                    progress.update(task, completed=processed_count)

                frame_count += 1

        cap.release()

        console.print()
        console.print(self._create_stats_panel())

        return results

    def filter_with_auto_adjust(
        self,
        results: list[FrameAnalysis],
        min_results: int = 5,
    ) -> tuple[list[FrameAnalysis], dict]:
        """
        Filtra resultados, relaxando critérios progressivamente se necessário.
        Retorna (resultados_filtrados, info_sobre_ajustes).
        """
        if not results:
            return [], {"adjusted": False, "message": "Nenhum frame com rosto detectado"}

        # Critérios iniciais
        face_ratio = self.min_face_ratio
        confidence = self.min_confidence
        sharpness = self.min_sharpness

        # Fatores de relaxamento progressivo
        adjustments = [
            {"face_ratio": 0.8, "confidence": 0.8, "sharpness": 0.7},  # -20%, -20%, -30%
            {"face_ratio": 0.6, "confidence": 0.6, "sharpness": 0.5},  # -40%, -40%, -50%
            {"face_ratio": 0.4, "confidence": 0.4, "sharpness": 0.3},  # -60%, -60%, -70%
            {"face_ratio": 0.2, "confidence": 0.2, "sharpness": 0.1},  # -80%, -80%, -90%
            {"face_ratio": 0.0, "confidence": 0.0, "sharpness": 0.0},  # sem limites
        ]

        # Tenta com critérios originais
        filtered = [
            r for r in results
            if r.face_ratio >= face_ratio
            and r.confidence >= confidence
            and r.sharpness >= sharpness
        ]

        if len(filtered) >= min_results:
            return sorted(filtered, key=lambda x: x.score(), reverse=True), {
                "adjusted": False,
                "final_criteria": {
                    "face_ratio": face_ratio,
                    "confidence": confidence,
                    "sharpness": sharpness,
                }
            }

        # Relaxa progressivamente
        for i, adj in enumerate(adjustments):
            new_face = self.min_face_ratio * adj["face_ratio"]
            new_conf = self.min_confidence * adj["confidence"]
            new_sharp = self.min_sharpness * adj["sharpness"]

            filtered = [
                r for r in results
                if r.face_ratio >= new_face
                and r.confidence >= new_conf
                and r.sharpness >= new_sharp
            ]

            if len(filtered) >= min_results or i == len(adjustments) - 1:
                # Se ainda não tem resultados suficientes, pega os melhores que tiver
                if len(filtered) < min_results:
                    filtered = sorted(results, key=lambda x: x.score(), reverse=True)[:min_results]

                return sorted(filtered, key=lambda x: x.score(), reverse=True), {
                    "adjusted": True,
                    "adjustment_level": i + 1,
                    "original_criteria": {
                        "face_ratio": self.min_face_ratio,
                        "confidence": self.min_confidence,
                        "sharpness": self.min_sharpness,
                    },
                    "final_criteria": {
                        "face_ratio": new_face,
                        "confidence": new_conf,
                        "sharpness": new_sharp,
                    }
                }

        # Fallback: retorna os melhores que tiver
        return sorted(results, key=lambda x: x.score(), reverse=True)[:min_results], {
            "adjusted": True,
            "message": "Usando melhores disponíveis"
        }

    def save_results(self, results: list[FrameAnalysis], output_dir: Path) -> None:
        """Salva os frames aprovados como imagens."""
        output_dir.mkdir(parents=True, exist_ok=True)

        console.print()

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold green]Salvando thumbnails..."),
            BarColumn(bar_width=40),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Salvando...", total=len(results))

            for analysis in results:
                hours = int(analysis.timestamp_seconds // 3600)
                minutes = int((analysis.timestamp_seconds % 3600) // 60)
                seconds = int(analysis.timestamp_seconds % 60)

                filename = f"{hours:02d}_{minutes:02d}_{seconds:02d}_{analysis.expression}_{int(analysis.confidence * 100)}.jpg"
                filepath = output_dir / filename

                cv2.imwrite(str(filepath), analysis.frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                progress.advance(task)

        console.print()

        table = Table(title="📁 Thumbnails Salvas", box=box.ROUNDED, border_style="green")
        table.add_column("Timestamp", style="cyan")
        table.add_column("Expressão", style="magenta")
        table.add_column("Confiança", justify="right", style="yellow")
        table.add_column("Rosto", justify="right", style="blue")

        for analysis in sorted(results, key=lambda x: x.confidence, reverse=True)[:15]:
            emoji = self.EXPRESSION_EMOJI.get(analysis.expression, '•')
            table.add_row(
                self._format_timestamp(analysis.timestamp_seconds),
                f"{emoji} {analysis.expression}",
                f"{analysis.confidence:.0%}",
                f"{analysis.face_ratio:.0%}",
            )

        if len(results) > 15:
            table.add_row("...", f"+ {len(results) - 15} mais", "", "", style="dim")

        console.print(table)
        console.print()
        console.print(Panel.fit(
            f"[bold green]✓ {len(results)} thumbnails salvas em:[/bold green]\n"
            f"[cyan]{output_dir.absolute()}[/cyan]",
            border_style="green"
        ))


def main():
    parser = argparse.ArgumentParser(
        description="Encontra os melhores momentos de um vídeo para thumbnail.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python thumbnail_finder.py meu_video.mp4
  python thumbnail_finder.py video.mp4 --output ./thumbs
  python thumbnail_finder.py video.mp4 --min-face-ratio 0.3 --fps 2
        """
    )

    parser.add_argument("video", type=Path, help="Caminho do vídeo MP4")
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Diretório de saída (padrão: ./thumbnails_<nome_video>)"
    )
    parser.add_argument(
        "--min-face-ratio",
        type=float,
        default=0.15,
        help="Proporção mínima do rosto na tela, 0-1 (padrão: 0.15)"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.4,
        help="Confiança mínima na expressão, 0-1 (padrão: 0.4)"
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=100.0,
        help="Nitidez mínima do frame (padrão: 100)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Frames por segundo para analisar (padrão: 1)"
    )
    parser.add_argument(
        "--min-results",
        type=int,
        default=5,
        help="Mínimo de resultados desejados - relaxa critérios se necessário (padrão: 5)"
    )
    parser.add_argument(
        "--eyes-open",
        action="store_true",
        help="Filtra frames onde os olhos parecem fechados"
    )

    args = parser.parse_args()

    if not args.video.exists():
        console.print(f"[bold red]Erro:[/bold red] Vídeo não encontrado: {args.video}")
        sys.exit(1)

    output_dir = args.output
    if output_dir is None:
        output_dir = Path(f"./thumbnails_{args.video.stem}")

    finder = ThumbnailFinder(
        min_face_ratio=args.min_face_ratio,
        min_confidence=args.min_confidence,
        min_sharpness=args.min_sharpness,
        sample_fps=args.fps,
        min_results=args.min_results,
    )
    finder.require_open_eyes = args.eyes_open

    try:
        all_results = finder.analyze_video(args.video)

        if not all_results:
            console.print()
            console.print(Panel(
                "[yellow]Nenhum frame com rosto detectado no vídeo.[/yellow]\n\n"
                "Possíveis causas:\n"
                "  • O vídeo não contém rostos frontais\n"
                "  • A iluminação ou qualidade dificulta a detecção\n"
                "  • Tente com [dim]--fps 2[/dim] para analisar mais frames",
                title="[bold yellow]Sem rostos detectados",
                border_style="yellow"
            ))
            sys.exit(0)

        # Auto-ajusta critérios para garantir resultados
        results, adjust_info = finder.filter_with_auto_adjust(all_results, min_results=finder.min_results)

        if adjust_info.get("adjusted"):
            console.print()
            orig = adjust_info.get("original_criteria", {})
            final = adjust_info.get("final_criteria", {})
            console.print(Panel(
                f"[yellow]Critérios relaxados automaticamente para garantir resultados.[/yellow]\n\n"
                f"Original → Ajustado:\n"
                f"  Rosto:     {orig.get('face_ratio', 0):.0%} → {final.get('face_ratio', 0):.0%}\n"
                f"  Confiança: {orig.get('confidence', 0):.0%} → {final.get('confidence', 0):.0%}\n"
                f"  Nitidez:   {orig.get('sharpness', 0):.0f} → {final.get('sharpness', 0):.0f}\n\n"
                f"[dim]Encontrados {len(all_results)} frames, {len(results)} selecionados.[/dim]",
                title="[bold yellow]⚡ Auto-ajuste",
                border_style="yellow"
            ))

        finder.save_results(results, output_dir)

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrompido pelo usuário.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]Erro:[/bold red] {e}")
        raise


if __name__ == "__main__":
    main()
