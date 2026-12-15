# Deep Live Cam para iOS (experimental)

Port nativo (Swift + SwiftUI) del pipeline de escritorio. Usa los mismos modelos ONNX con ONNX Runtime (API de C, `onnxruntime.xcframework` del paquete NuGet oficial) y el execution provider de Core ML (Neural Engine/GPU, con CPU de respaldo):

| Paso | Escritorio (Python) | iOS (Swift) |
|---|---|---|
| Detección | insightface `det_10g` (SCRFD) | `FaceSwapEngine.detect` (mismo modelo y decodificación) |
| Alineado | `estimate_norm` / `norm_crop2` | `ArcFace.alignment` / `ArcFace.crop` |
| Identidad | `w600k_r50` + `emap` | igual (`emap.bin` sacado del modelo) |
| Swap | `inswapper_128` | igual |
| Pegado | `_fast_paste_back` (máscara suave) | `pasteBack` (máscara suave) |

Modos: **Cámara** (en vivo, delantera o trasera) y **Foto** (procesar y guardar).

Todavía no tiene: el enhancer (GPEN/GFPGAN), la máscara de boca, el mapeo de varias caras, el procesado de video ni el filtro NSFW.

## Conseguir el IPA

1. En GitHub: **Actions → iOS unsigned IPA → Run workflow** (también corre en cada push que toque `ios/`).
2. Bajá el artifact `DeepLiveCam-unsigned-ipa` y firmalo con tu herramienta (Sideloadly, AltStore, ESign, etc.).

El IPA pesa unos 700 MB porque trae los modelos adentro. Requiere iOS 17 o más.

## Compilar en local (Mac)

```bash
python3 -m pip install onnx numpy
python3 scripts/fetch_models.py Models
# Bajá microsoft.ml.onnxruntime 1.23.0 de NuGet y descomprimí
# runtimes/ios/native/onnxruntime.xcframework.zip en vendor/
brew install xcodegen && xcodegen generate
open DeepLiveCam.xcodeproj
```

## Licencias

El código es GPL-3.0, como el resto del repo. Los pesos de `inswapper_128` y `buffalo_l` (InsightFace) son solo para uso no comercial y de investigación. Usalo solo con caras de personas que te dieron su consentimiento.
