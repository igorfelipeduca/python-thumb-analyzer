# Thumbnail Finder

Encontra automaticamente os melhores frames de um vídeo para usar como thumbnail. Analisa rostos, expressões faciais e qualidade de imagem.

## Instalação

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

## Uso

```bash
python thumbnail_finder.py video.mp4
```

As thumbnails são salvas em `./thumbnails_<nome_do_video>/`.

### Opções

| Flag | Padrão | Descrição |
|------|--------|-----------|
| `--output`, `-o` | `./thumbnails_<video>` | Diretório de saída |
| `--min-face-ratio` | `0.15` | Proporção mínima do rosto na tela (0-1) |
| `--min-confidence` | `0.4` | Confiança mínima na expressão (0-1) |
| `--min-sharpness` | `100` | Nitidez mínima do frame |
| `--fps` | `1` | Frames por segundo para analisar |
| `--min-results` | `5` | Mínimo de resultados (relaxa critérios se necessário) |
| `--eyes-open` | `false` | Filtra frames com olhos fechados |

### Exemplos

```bash
# Básico
python thumbnail_finder.py video.mp4

# Exigir olhos abertos
python thumbnail_finder.py video.mp4 --eyes-open

# Mais resultados, menos exigente
python thumbnail_finder.py video.mp4 --min-results 20 --min-face-ratio 0.1

# Analisar mais frames (2 por segundo)
python thumbnail_finder.py video.mp4 --fps 2
```

## Como funciona

1. **Amostragem**: Extrai frames do vídeo na taxa especificada (padrão: 1 fps)
2. **Nitidez**: Calcula variância do Laplaciano para filtrar frames borrados
3. **Detecção de rosto**: Usa Haar Cascade do OpenCV para encontrar rostos
4. **Olhos abertos** (opcional): Verifica se os olhos estão visíveis
5. **Expressão**: Usa FER para detectar expressões (feliz, surpreso, neutro, etc.)
6. **Auto-ajuste**: Se não encontrar resultados suficientes, relaxa os critérios automaticamente
7. **Ranking**: Ordena por score combinado (rosto 30% + confiança 50% + nitidez 20%)

## Dependências

- OpenCV (detecção de rosto/olhos, processamento de vídeo)
- FER (reconhecimento de expressões faciais)
- Rich (interface de terminal)
