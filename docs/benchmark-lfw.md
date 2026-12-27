# Benchmark facial — LFW

> **Aviso metodológico:** todos os resultados abaixo usam a base pública LFW
> (retratos estáticos, sem teste real de vivacidade e sem câmera/população da
> escola). A amostra de desconhecidos tem apenas `N = 85` identidades únicas
> (`1/85 ≈ 1,18%`), portanto **não é estatisticamente suficiente para validar
> `FAR = 1%` nem `0,1%`**, e **não comprova >96% em ambiente escolar**.
> `REQUIRE_ANTI_SPOOFING=false` foi usado somente para comparar embeddings em
> retratos estáticos; as latências com MiniFASNet foram medidas à parte apenas
> como custo de CPU.

## 1. Comparação antes vs. depois (mesmo recorte de 20 identidades / 225 conhecidas / 85 desconhecidas)

| Pipeline | Modo / Agregação | Acertos (ponta a ponta) | Rank-1 (válidos) | CAR (válidos) | Nome errado | Falsos aceites (desc.) | Folga (`min_imp − max_gen`) | `EER` (válidos) | Latência `p50 / p95` (sem FasNet) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dlib + FasNet (legado removido) | Euclidiana `0.50` | 126/225 (56,0%) | — | — | — | 1/85 (1,2%) | — | — | 234,7 / 267,6 ms *(com FasNet)* |
| `deepface-sface` (legado removido) | Euclidiana `1.00` | 78/225 (34,7%) | — | — | — | 16/100 (16%) | — | — | 189,7 / 224,9 ms |
| `SFace-YuNet` (baseline anterior) | estrito, `max`, L2 `1.00` | 163/225 (72,4%) | 166/166 (100%) | 163/166 (98,2%) | 0 | 0/85 | +0,004 (L2) | — | 7,1 / 8,0 ms |
| **`SFace-YuNet` (v2)** | estrito, `max`, cos `0.50` | 161/225 (71,6%) | 164/164 (100%) | 161/164 (98,2%) | 0 | 0/85 | +0,0218 | 0,00% | **6,1 / 8,5 ms** |
| **`SFace-YuNet` (v2)** | `bg=true`, **`prototype`**, cos `0.50` | **186/225 (82,7%)** | **188/188 (100%)** | **186/188 (98,9%)** | 0 | 0/85 | **+0,1342** | 0,00% | **6,5 / 7,7 ms** |
| **`AuraFace-v1-YuNet` (v2)** | estrito, `max`, cos `0.40` | 108/225 (48,0%) | 164/164 (100%) | 108/164 (65,9%)* | 0 | 0/85 | +0,0399 | 0,00% | 117,2 / 119,1 ms |
| **`AuraFace-v1-YuNet` (v2)** | `bg=true`, `prototype`, cos `0.40` | 154/225 (68,4%) | 188/188 (100%) | 154/188 (81,9%)* | 0 | 0/85 | +0,0794 | 0,00% | 117,5 / 119,7 ms |
| **`AuraFace-v1-YuNet` (v2)** | `bg=true`, `topk_mean`, cos `0.40` | 103/225 (45,8%) | 188/188 (100%) | 103/188 (54,8%)* | 0 | 0/85 | +0,0572 | 0,00% | 117,4 / 121,7 ms |

*\*No `AuraFace-v1`, o limiar provisório `0.40` estava restritivo demais: em `prototype`, `known_genuine_distance_max = 0,5971` e `unknown_impostor_distance_min = 0,6764`, sugerindo `0.55` como ponto exploratório para futuras medições (sem validação independente).*

### Motivos das rejeições pré-matching (v2, ROI central de clipping)

- Modo estrito (`allow_background_faces=false`): `61` por múltiplos rostos no fundo do LFW, `5` por nitidez `< 35`, `4` por tamanho `< 80 px`, `2` por pose (`yaw`), `1` por clipping/contraluz (caiu de `7` após restringir clipping à região central do rosto `gray[18:98, 22:90]`).
- Modo dominante (`allow_background_faces=true`): rejeições por múltiplos rostos caíram de `61` para `34` (mantendo rejeição para 2 rostos próximos/ambíguos).

### Alinhamento `AuraFace-v1` verificado

A transformação afim por 5 landmarks do YuNet (`[[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]`) teve diferença média absoluta de **`0.000`** pixel em relação a `cv2.FaceRecognizerSF.alignCrop`. A verificação de canais confirmou `BGR→RGB` (`swap_rb=True`) estritamente superior a `BGR`.

## 2. Escala ampliada — `SFace-YuNet` no LFW completo (336 identidades / 4.064 consultas conhecidas / 85 desconhecidas)

| Agregação (`bg=true`, cos `0.50`, margem `0.02`) | Válidas | Rank-1 (válidas) | CAR ponta a ponta | CAR (válidas) | Nome errado | Falsos aceites (desc.) | `EER` (válidas) | `impostor min / p5` | Holdout (cal→teste) | Latência `p50 / p95` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `max` | 3.508 / 4.064 | 99,77% (8 erros) | 85,26% | 98,77% | 2 | 0/85 | 0,30% | 0,540 / 0,559 | 85,7% e2e, 1 FA/43 (2,3%) | 12,7 / 21,5 ms |
| **`prototype`** | 3.508 / 4.064 | **99,91% (3 erros)** | **85,63%** | **99,20%** | **1** | **0/85** | **0,17%** | **0,554 / 0,572** | 85,9% e2e, 2 FA/43 (4,7%)* | 15,0 / 26,3 ms |

*\*O limiar zero-FA da metade de calibração (`0,5612`) foi permissivo demais na metade de teste; por isso o padrão operacional permanece conservador em `0.50` (`0/85` falsos aceites em todo o split; em `0.55`, `prototype` atingiu `3.496/3.508 = 99,66%` com `0/85`, enquanto `max` aceitou `2/85`). Ainda há sobreposição de outliers (`max_genuine = 0,9599` em `prototype` contra `min_impostor = 0,5536`), reforçando que rejeição por qualidade e consenso entre quadros continuam indispensáveis.*

## 3. Latência em CPU com MiniFASNet direto na bbox do YuNet (ONNX Runtime)

Medido em 60 imagens LFW (`REQUIRE_ANTI_SPOOFING=true`, `ORT_INTRA_OP_THREADS=4`, CPU 12 cores), apenas para custo computacional (não mede eficácia anti-spoof):

| Pipeline | Latência `p50` | Latência `p95` | Comparação com fluxo legado anterior (`234,7 / 267,6 ms`) |
| --- | ---: | ---: | ---: |
| **`SFace + YuNet + MiniFASNet` (ONNX)** | **15,2 ms** | **17,4 ms** | **~15,4× mais rápido** |
| **`AuraFace-v1 + YuNet + MiniFASNet` (ONNX)** | **112,0 ms** | **132,4 ms** | **~2,1× mais rápido** |

*Decisão de padrão:* `SFace-YuNet` com `MATCH_AGGREGATION=prototype` e `MiniFASNet` direto via ONNX Runtime permanece como padrão por ser **7,4× mais rápido** que `AuraFace-v1` com anti-spoof ligado e já apresentar `99,91%` Rank-1 / `0,17%` `EER` condicional em **336 identidades** no LFW. `AuraFace-v1` permanece disponível via `FACE_MODEL=AuraFace` para comparação futura em conjunto real.

## 4. Como reproduzir

```bash
REQUIRE_ANTI_SPOOFING=false FACE_MODEL=SFace MATCH_AGGREGATION=prototype \
  .venv/bin/python scripts/evaluate.py data/lfw-evaluation \
  --max-known-identities 0 --max-unknown-images 0 --allow-background-faces \
  --output data/benchmark-sface-full-prototype.json

REQUIRE_ANTI_SPOOFING=false FACE_MODEL=AuraFace MATCH_AGGREGATION=prototype \
  .venv/bin/python scripts/evaluate.py data/lfw-evaluation \
  --allow-background-faces \
  --output data/benchmark-auraface-prototype-v2.json
```

Para validar uso real em escola, ainda é obrigatório um conjunto autorizado de
adultos voluntários, câmera final, sessões distintas, medição de vivacidade e
amostra grande de desconhecidos. Nenhuma imagem de menor deve ser usada nesse
teste local.

## 5. Robustez a iluminação adversa e câmeras variadas (stress-test LFW)

Medido no motor de produção (`SFace-YuNet-2026may`, 40 identidades conhecidas /
321 consultas / 85 desconhecidas, `REQUIRE_ANTI_SPOOFING=false` para isolar o
embedding; `raw` vs. `ADAPTIVE_ILLUMINATION=auto` + `ENABLE_FLIP_TTA=true`):

| Cenário simulado | Legado (`off`, sem flip) ponta a ponta | Adaptativo + Flip TTA ponta a ponta | Ganho | `wr / FA` | `g_p95` (antes → depois) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clean` (luz ideal) | 78,5% (255/321) | **78,5%** (255/321) | 0 regressão | `0 / 0` | `0,3671 → 0,3630` |
| `low_light` (luz baixa) | 61,1% (202/321) | **83,8%** (277/321) | **+22,7 pp** | `0 / 0` | `0,4094 → 0,4291` |
| `very_low_light` (muito escuro) | 0,6% (2/321) | **77,9%** (286/321) | **+77,3 pp** | `0 / 0` | `0,3204* → 0,5996` |
| `overexposed` (luz estourada) | 31,5% (103/321) | **44,9%** (146/321) | **+13,4 pp** | `0 / 0` | `0,4219 → 0,4032` |
| `backlit` (contraluz) | 25,2% (83/321) | **84,7%** (292/321) | **+59,5 pp** | `0 / 0` | `0,4457 → 0,5183` |
| `side_shadow` (sombra lateral) | 76,0% (247/321) | **77,9%** (256/321) | **+1,9 pp** | `0 / 0` | `0,3565 → 0,3947` |
| `blur_cheap_cam` (blur/JPEG 42) | 74,8% (242/321) | **74,5%** (242/321) | `-0,3 pp` | `0 / 0` | **`0,3946 → 0,3680`** |

*\*No legado em `very_low_light`, apenas 2/321 imagens passaram no filtro de qualidade.*

- **Compatibilidade retroativa:** templates cadastrados em modo `raw` atingiram
  os mesmos números com consulta adaptativa + flip (`clean`: 78,5%,
  `low_light`: 83,8%, `very_low_light`: 77,6%, `overexposed`: 44,9%, `wr=0`,
  `FA=0`).
- **MiniFASNet desacoplado de CLAHE:** em 80 retratos reais LFW, CLAHE reduziu
  a aprovação do MiniFASNet (`96,2% → 95,0%` em `clean`; `50,0%` com gamma puro
  vs. `33,8%` com CLAHE em `low_light`). Por isso o anti-spoof **nunca** recebe
  CLAHE/bilateral — apenas a imagem bruta (luz ideal) ou gamma puro LAB (luz
  muito baixa/estourada). **Importante:** o efeito desse fallback de gamma em
  ataques reais de tela/papel ainda precisa ser testado com a câmera final.
- **Fusão multi-quadro (`MULTI_FRAME_FUSION=hybrid`):** em rajadas de 5 quadros
  com variação de luz/blur (`n=207`), a média L2-normalizada reduziu `gen_p95`
  de `0,3550` para `0,3373` mantendo `wr=0`, `FA=0` e `imp_min=0,6012`.
- **Latência real em CPU com `MiniFASNet` + Adaptativo + Flip TTA (`threads=4`):**
  **`17,7 ms` (p50) / `19,8 ms` (p95)** em 60 imagens LFW.
