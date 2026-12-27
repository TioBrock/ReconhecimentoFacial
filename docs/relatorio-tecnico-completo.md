# Relatório Técnico Completo — Sistema Local de Reconhecimento Facial para Registro de Presença

**Versão do documento:** 1.0  
**Data de referência:** 22/12/2026  
**Estado do projeto:** Protótipo técnico funcional em ambiente local (CPU). **Não aprovado para implantação escolar automática em produção** sem validação independente em campo, revisão jurídica/LGPD e endurecimento de infraestrutura.  
**Público-alvo:** Engenheiros de software, especialistas em visão computacional, gestores técnicos, auditores de privacidade/licenças e **agentes de IA / sistemas automatizados** que precisem consumir ou evoluir a arquitetura com precisão.

> [!IMPORTANT]
> **Escopo e nota sobre o front-end:**  
> As interfaces web (`app/web/index.html` e `app/web/admin.html`) existem **exclusivamente como demonstração visual de referência** para ilustrar um possível fluxo de quiosque e administração. Elas **não** definem o produto final e devem ser desconsideradas na avaliação central da solução. O núcleo real de engenharia e valor está no **back-end**: **API FastAPI**, **motor neural local (YuNet + SFace / AuraFace-v1 opcional + MiniFASNet ONNX)**, **pipeline adaptativo de iluminação**, **matemática de matching open-set e fusão temporal**, **persistência cifrada**, **governança de consentimento LGPD** e **suíte científica de benchmark e calibração**.

---

## 1. Visão geral e ficha técnica (resumo estruturado para humanos e máquinas)

O sistema realiza **identificação biométrica facial aberta (open-set 1:N)** com inferência local (CPU), recebendo uma rajada de 3 a 5 quadros JPEG/PNG em memória via HTTP, validando detecção, enquadramento, qualidade, iluminação adaptativa e anti-spoofing, gerando vetores numéricos normalizados (*embeddings*), comparando contra protótipos cifrados no banco configurado (PostgreSQL em produção/nuvem ou SQLite local) e registrando no máximo **uma presença por pessoa por data** apenas quando há reconhecimento consistente.

```yaml
system:
  name: "Face Attendance"
  api_version: "0.2.0"
  execution_mode: "inferência local em CPU; persistência PostgreSQL em nuvem ou SQLite local"
  runtime:
    os: "Fedora 44"
    python: "3.14.11"
    web_framework: "FastAPI 0.135.1 + Uvicorn 0.41.0"
    orm_db: "SQLAlchemy 2.0.48 + PostgreSQL/psycopg 3 (nuvem) ou SQLite (fallback local; PRAGMA foreign_keys=ON)"
    inference_runtime: "ONNX Runtime 1.32.0 (CPUExecutionProvider, ORT_ENABLE_ALL)"
    vision_lib: "OpenCV contrib headless 5.1.0.95"
    crypto: "cryptography 46.0.5 (Fernet)"
    config: "pydantic-settings 2.13.1"
  default_pipeline:
    detector_and_landmarks: "YuNet (face_detection_yunet_2026may.onnx, MIT)"
    embedding_model: "SFace (face_recognition_sface_2021dec.onnx, Apache-2.0, 128-dim)"
    optional_embedding_model: "AuraFace-v1 (glintr100.onnx, Apache-2.0, 512-dim)"
    anti_spoofing: "MiniFASNetV2 (scale 2.7) + MiniFASNetV1SE (scale 4.0) ONNX"
    engine_id: "opencv-sface-yunet"
    model_version: "SFace-YuNet-2026may"
    adaptive_illumination: "auto (LAB L-channel; raw em luz ideal)"
    flip_tta: true
    enrollment_min_templates: 5
    match_aggregation: "prototype"
    multi_frame_fusion: "hybrid"
    similarity_metric: "cosine_distance (1 - dot(q, p))"
  privacy_invariants:
    raw_images_persisted: false
    embeddings_encrypted_at_rest: true
    minor_biometrics_default_enabled: false
    minor_consent_required: true
    manual_operator_override_endpoint: false
    external_image_egress: false
  automated_tests:
    pytest_passed: 31
```

---

## 2. Organização do repositório

```text
.
├── app/
│   ├── __init__.py
│   ├── main.py                  # Bootstrap FastAPI, lifespan, migrações, CORS, /health, rotas HTML demo
│   ├── config.py                # Settings Tipados (pydantic-settings) carregados de .env
│   ├── api/
│   │   ├── people.py            # CRUD, consentimento LGPD/revogação, cadastro atômico 5 fotos
│   │   └── recognition.py       # /recognize (rajada + fusão híbrida), /attendance, /attendance/export
│   ├── engine/
│   │   ├── face_engine.py       # FaceEngine: YuNet, alinhamento, qualidade, MiniFASNet ONNX, SFace/AuraFace, Flip TTA
│   │   └── illumination.py      # Normalização adaptativa LAB (gamma puro para detecção/anti-spoof; denoise+gamma+CLAHE no rosto)
│   ├── matching/
│   │   └── matcher.py           # Cosseno vetorizado NumPy, cache LRU de decifragem, prototype/max/topk_mean, classify, consensus
│   ├── storage/
│   │   ├── database.py          # Engine SQLAlchemy para PostgreSQL (psycopg) ou SQLite (fallback)
│   │   ├── models.py            # Person, FaceTemplate, PendingFaceTemplate, Attendance, RecognitionEvent
│   │   ├── migrations.py        # Migrações idempotentes SQLite/PostgreSQL (multi-escola, model_version e LGPD)
│   │   └── crypto.py            # Cifragem/decifragem Fernet de embeddings float32
│   └── web/                     # Apenas interface de demonstração (não central na arquitetura)
│       ├── index.html           # Demo de quiosque
│       └── admin.html           # Demo administrativa
├── scripts/
│   ├── init_secret.py           # Geração segura de API_KEY e EMBEDDING_ENCRYPTION_KEY em .env
│   ├── download_models.py       # Download com verificação SHA-256 (--model sface|auraface)
│   ├── download_lfw.py          # Split determinístico LFW com identidades disjuntas (semente fixa)
│   ├── evaluate.py              # Avaliação científica open-set (TAR@FAR, EER, holdout, rejeições)
│   ├── evaluate_adverse.py      # Stress-test sintético (luz baixa, muito baixa, estourada, contraluz, sombra, blur)
│   ├── calibrate_camera.py      # CLI standalone para auto-calibração por câmera/escola real
│   └── benchmark.py             # Medição de latência do engine configurado
├── tests/
│   ├── conftest.py
│   ├── test_api.py              # Fluxo HTTP, troca atômica, fusão híbrida, menores/consentimento, revogação, CSV, cascata
│   ├── test_crypto.py           # Cifragem/decifragem Fernet
│   ├── test_fasnet.py           # Agregação, decisão e fail-closed do MiniFASNet ONNX
│   ├── test_illumination.py     # Preservação de luz ideal e correção de escuro/estourado
│   ├── test_matcher.py          # Cosseno, cache, agregações, margem, filtro por versão de engine
│   └── test_migrations.py       # Migrações idempotentes preservando dados
├── docs/                        # Documentação operacional, benchmark, licenças, LGPD e este relatório
├── .env.example                 # Contrato documentado das variáveis de ambiente
├── requirements.txt             # Dependências fixadas de runtime (sem compilação C++)
├── requirements-dev.txt         # Dependências de desenvolvimento e testes
└── requirements-eval.txt        # Dependências adicionais de avaliação local
```

> **Diretórios ignorados pelo Git:** `data/` (banco SQLite de fallback `attendance.db`, pesos ONNX em `data/weights/`, splits LFW e relatórios JSON), `.env` (segredos locais).

---

## 3. Arquitetura de software e fluxo de dados

### 3.1 Visão modular

```mermaid
flowchart LR
    Client["Cliente / Integrador HTTP (ou Demo Web)"] -->|"X-API-Key + JPEG/PNG em memória"| API["FastAPI (app/api/)"]
    API --> Engine["FaceEngine (app/engine/face_engine.py)"]
    Engine --> Illum["Illumination (app/engine/illumination.py)"]
    Engine --> Models["Pesos Locais ONNX (WEIGHTS_DIR, padrão data/weights/)"]
    API --> Matcher["Matcher NumPy + Cache LRU (app/matching/matcher.py)"]
    Matcher --> Crypto["Fernet Crypto (app/storage/crypto.py)"]
    API --> DB[("PostgreSQL/SQLite + SQLAlchemy (app/storage/models.py)")]
    Matcher --> DB
```

### 3.2 Concorrência e segurança de estado
- **Serialização de inferência:** `FaceEngine._model_lock` (`threading.Lock`) serializa o uso de `self._yunet` (pois `setInputSize` muta estado interno do detector) e das sessões ONNX compartilhadas, enquanto as rotas FastAPI delegam inferência pesada via `starlette.concurrency.run_in_threadpool` para não bloquear o *event loop* HTTP.
- **Processamento estritamente em memória:** bytes recebidos via `UploadFile.read(max_image_bytes + 1)` são decodificados com `cv2.imdecode(np.frombuffer(...))`. Nenhuma chamada a `cv2.imwrite`, `open(..., "wb")` ou cache de imagem ocorre durante requisições.
- **Cache em memória de vetores decifrados:** `app/matching/matcher.py` mantém `@lru_cache(maxsize=20000)` indexado por `(template_id, ciphertext)`. O cache é limpo (`invalidate_embedding_cache()`) em toda finalização de cadastro, revogação de consentimento ou exclusão de pessoa. Em repouso (PostgreSQL em nuvem ou SQLite local), todos os vetores permanecem cifrados com Fernet.

---

## 4. Fundamento teórico e pipeline do motor neural (`app/engine/`)

O motor executa um pipeline de visão computacional em **9 estágios determinísticos** para cada imagem enviada.

```mermaid
flowchart TD
    A["Bytes JPEG/PNG em memória (<= 8 MiB)"] --> B["Decode OpenCV + Resize max side <= 1280 px"]
    B --> C["YuNet Detector + 5 Landmarks"]
    C -->|"0 rostos e ADAPTIVE=auto"| C2["Resgate: Gamma Puro LAB (L < 70 ou L > 190)"]
    C2 --> C
    C --> D["Regras de contagem (cadastro: 1 estrito; recognize: BG opcional)"]
    D --> E["Filtro geométrico (bbox >= MIN_FACE_SIZE, Roll <= 25°, Yaw <= 0.55)"]
    E --> F["Alinhamento canônico 112x112 (5 landmarks)"]
    F --> G["Iluminação adaptativa no rosto alinhado (LAB L-channel)"]
    G --> H["Qualidade (brilho, clipping ROI central, nitidez Laplaciano >= 35)"]
    H --> I{"Anti-spoof ativo?"}
    I -- Sim --> J["MiniFASNetV2 (2.7x) + V1SE (4.0x) na bbox YuNet (sem CLAHE)"]
    J -->|"label != 1 ou score < min"| X["Fail-closed: ANTI_SPOOF (422)"]
    J -->|Aprovado| K["Embedding SFace 128-d (ou AuraFace 512-d) + L2 Norm"]
    I -- Não --> K
    K --> L{"ENABLE_FLIP_TTA?"}
    L -- Sim --> M["Embedding da imagem espelhada + soma + L2 Norm"]
    L -- Não --> N["Saída: FaceAnalysis (embedding, quality, anti_spoof_passed, illumination_mode)"]
    M --> N
```

### 4.1 Por que CNNs pré-treinadas com aprendizado métrico (e não treino do zero)
Redes Neurais Convolucionais (CNNs) modernas de reconhecimento facial funcionam por **metric learning** (aprendizado de espaço métrico): elas não aprendem uma lista fixa de alunos, mas mapeiam qualquer rosto em um ponto sobre uma hiperesfera unitária ($\|x\|_2 = 1$). Rostos da mesma identidade ficam próximos em ângulo; identidades distintas ficam afastadas.

Treinar uma CNN assim do zero exige milhões de imagens rotuladas de centenas de milhares de pessoas e infraestrutura de GPUs. O uso de CNNs pré-treinadas com pesos de licença permissiva permite **cadastro instantâneo (*few-shot*, 5 fotos)** sem retreino da rede.

### 4.2 Detecção facial e landmarks — **YuNet**
- **Arquivo:** `face_detection_yunet_2026may.onnx` (~230 KB, OpenCV Zoo, licença **MIT**).
- **Configuração:** `score_threshold=0.7`, `nms_threshold=0.3`, `top_k=5000`, `setInputSize((W, H))` dinâmico.
- **Saída por rosto:** bounding box $(x, y, w, h)$, confiança $s \in [0, 1]$ e **5 landmarks**:
  - `face[4:6]`: olho direito do sujeito (esquerda da imagem)
  - `face[6:8]`: olho esquerdo do sujeito (direita da imagem)
  - `face[8:10]`: ponta do nariz
  - `face[10:12]`: canto direito da boca
  - `face[12:14]`: canto esquerdo da boca
- **Detector único:** o fluxo legado com Dlib foi removido; o YuNet é o **detector único** de todo o sistema e sua bbox alimenta diretamente o MiniFASNet ONNX (~150–230 ms economizados por imagem e sem risco de divergência de bounding box).

### 4.3 Regra de múltiplos rostos e modo `ALLOW_BACKGROUND_FACES`
- **No cadastro (`/people/{id}/faces`):** sempre **estrito** (`allow_background_faces=False`) — exige exatamente 1 rosto no quadro.
- **No reconhecimento (`/recognize`):**
  - Se `ALLOW_BACKGROUND_FACES=false`: exige exatamente 1 rosto no quadro.
  - Se `ALLOW_BACKGROUND_FACES=true`: aceita até 8 rostos detectados, ordena por área da bounding box $A_i = w_i \cdot h_i$ e aceita o maior rosto $A_0$ **somente se** o segundo maior satisfizer:
    $$A_1 < \frac{A_0}{2{,}5}$$
    Caso contrário, rejeita com `"Há mais de um rosto próximo ou ambíguo"`. Assim, transeuntes distantes ao fundo são ignorados, enquanto duas pessoas próximas na fila continuam barradas.

### 4.4 Estimativa geométrica de pose (Roll e Yaw) e tamanho mínimo
Usando os 5 landmarks $p_0, \dots, p_4$:
- **Tamanho mínimo:** $\min(w, h) \ge \text{MIN\_FACE\_SIZE}$ (padrão `80` px).
- **Vetor interocular:** $\Delta = p_1 - p_0$, distância $d_{ee} = \max(\|\Delta\|_2, 1{,}0)$.
- **Roll (inclinação lateral):**
  $$\text{roll} = \left|\operatorname{atan2}(\Delta_y, \Delta_x) \cdot \frac{180}{\pi}\right| \le 25^\circ$$
- **Yaw aproximado (rotação horizontal):**
  $$\text{yaw} = \frac{\left|p_{2,x} - \frac{p_{0,x} + p_{1,x}}{2}\right|}{d_{ee}} \le 0{,}55$$

### 4.5 Alinhamento canônico ($112 \times 112$)
- **SFace:** utiliza `cv2.FaceRecognizerSF.alignCrop(image, face)`.
- **AuraFace-v1:** aplica transformação afim de similaridade via `cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)` + `cv2.warpAffine(..., (112, 112), INTER_LINEAR)` para o template canônico ArcFace:
  $$\text{target} = \begin{bmatrix} 38.2946 & 51.6963 \\ 73.5318 & 51.5014 \\ 56.0252 & 71.7366 \\ 41.5493 & 92.3655 \\ 70.7299 & 92.2041 \end{bmatrix}$$
  Validado numericamente com **diferença média absoluta de `0.000` pixel** frente ao `alignCrop` do OpenCV e ordenação de canais **`BGR → RGB`** confirmada empiricamente como superior a `BGR`.

### 4.6 Normalização adaptativa de iluminação (`app/engine/illumination.py`)
A teoria e o benchmark empírico mostraram que aplicar CLAHE globalmente piora imagens já bem iluminadas (*domain shift*) e degrada o anti-spoofing (criando bordas artificiais e amplificando ruído). Portanto, o sistema usa **roteamento adaptativo no canal de luminância `L` do espaço CIE-LAB**, mantendo a crominância (`a`, `b`) preservada:

1. **Luz ideal ($80 \le \bar{L}_{\text{inner}} \le 175$):** retorna o recorte **`raw` intacto** (zero regressão e zero custo extra).
2. **Escuro ou contraluz ($\bar{L}_{\text{inner}} < 80$):**
   - Filtro bilateral leve (`cv2.bilateralFilter(L, d=5, sigmaColor=24, sigmaSpace=24)`) para reduzir ruído de sensor preservando bordas;
   - Correção gamma adaptativa por LUT com expoente calculado para trazer a média ao alvo `124.0`:
     $$\gamma = \operatorname{clip}\!\left(\frac{\ln(124/255)}{\ln(\max(\bar{L}_{\text{inner}}, 8)/255)},\; 0.42,\; 0.98\right), \quad L' = 255 \cdot \left(\frac{L}{255}\right)^\gamma$$
   - CLAHE suave (`clipLimit=1.5`, `tileGridSize=(8, 8)`) para restaurar micro-contraste facial.
3. **Luz estourada ($\bar{L}_{\text{inner}} > 175$):**
   - Compressão gamma adaptativa pura (alvo `136.0`, $\gamma \in [1.02, 1.90]$) sem CLAHE.
4. **Resgate de detecção (YuNet):** se o YuNet não detectar nenhum rosto no quadro bruto e $\bar{L} < 70$ ou $\bar{L} > 190$, executa uma segunda tentativa usando **gamma adaptativo puro** (`adaptive_gamma_lab`) na imagem inteira.
5. **Corte extremo pré-correção:** se $\bar{L}_{\text{inner,raw}} < 12$ ou $> 246$, rejeita por iluminação irrecuperável antes de amplificar ruído puro.

### 4.7 Métricas de qualidade da captura
Calculadas sobre o rosto alinhado em tons de cinza (`gray`) e na ROI central `inner = gray[18:98, 22:90]` (evita que cabelo escuro ou parede clara nas bordas dispare falso rejeite de contraluz):
- **Brilho médio:** $35 \le \text{mean}(\text{gray}) \le 220$.
- **Clipping (estouro/sombra morta):** fração de pixels com valor $< 5$ ou $> 250$ na ROI central $\le 0.15$ (`raw`) ou $\le 0.18$ (quando corrigido).
- **Nitidez (variância do Laplaciano):** $\operatorname{Var}(\nabla^2 \text{gray}) \ge 35$.
- **Score escalar de qualidade (usado como peso na fusão temporal e feedback de captura):**
  $$q = \min\!\left(1.0,\; \max\!\left(0.0,\; \min\!\left(\frac{\text{sharpness}}{150.0},\; s_{\text{detector}}\right)\right)\right)$$
  *(Nota técnica: `q` mede qualidade da imagem/detecção, **não** probabilidade de identidade correta.)*

### 4.8 Anti-spoofing (PAD) — **MiniFASNetV2 + MiniFASNetV1SE (ONNX)**
- **Modelos:** `2.7_80x80_MiniFASNetV2.onnx` (crop com fator de escala `2.7`) e `4_0_0_80x80_MiniFASNetV1SE.onnx` (crop com fator de escala `4.0`), ambos redimensionados para `80×80` em BGR escala `[0, 255]`.
- **Contexto ao redor do rosto:** os fatores `2.7` e `4.0` capturam bordas de tela, papel, molduras, padrões *moiré* e reflexos especulares.
- **Fusão das duas redes:**
  $$P = P_{\text{V2}} + P_{\text{V1SE}}, \quad \text{label} = \arg\max_c P_c, \quad \text{score} = \frac{P_{\text{label}}}{2}$$
  Aprovado somente se $\text{label} = 1$ (classe *real*) **e** $\text{score} \ge \text{ANTI\_SPOOF\_MIN\_SCORE}$ (padrão `0.50`).
- **Desacoplamento de CLAHE (decisão baseada em experimento):** o MiniFASNet **nunca** recebe imagem com CLAHE ou filtro bilateral. Quando a iluminação é ideal, recebe a imagem bruta; quando extrema (`illum_mode != "raw"`), recebe apenas **gamma puro LAB**.
- **Política *fail-closed*:** qualquer exceção na sessão ONNX (`RuntimeError`) retorna HTTP `503`; qualquer reprovação de vivacidade retorna prefixo `ANTI_SPOOF:` e **aborta imediatamente** o `/recognize` com HTTP `422` (`reason_code: "anti_spoof_failed"`), mesmo que outros quadros da rajada tenham passado.
- **Testes de regressão:** `tests/test_fasnet.py` cobre a agregação dos dois modelos ONNX, o recorte 80×80 e a política fail-closed sem depender de bibliotecas externas de reconhecimento facial.

### 4.9 Extração de embeddings e **Horizontal-Flip TTA**
- **SFace (padrão):** CNN leve via `cv2.FaceRecognizerSF.feature(aligned)` → vetor `float32` de **128 dimensões**.
- **AuraFace-v1 (opcional):** backbone IResNet-100 (`glintr100.onnx`) via ONNX Runtime, entrada `[1, 3, 112, 112]` RGB normalizada por $(p - 127.5)/127.5$ → vetor `float32` de **512 dimensões**.
- **Normalização L2:** $\hat{e} = e / \|e\|_2$ (com validação de finitude e norma $> 10^{-12}$).
- **Horizontal-Flip Test-Time Augmentation (`ENABLE_FLIP_TTA=true`):**
  $$e_{\text{TTA}} = \frac{\hat{e}(\text{aligned}) + \hat{e}(\text{flip}_h(\text{aligned}))}{\|\hat{e}(\text{aligned}) + \hat{e}(\text{flip}_h(\text{aligned}))\|_2}$$
  Estabiliza a representação contra pequenas assimetrias de pose/sombra com baixo custo em CPU no SFace (~2,5 ms adicionais).

---

## 5. Matemática de matching open-set e fusão temporal (`app/matching/matcher.py` e `recognition.py`)

### 5.1 Métrica: distância de cosseno vetorizada
Como todos os embeddings são L2-normalizados ($\|\hat{q}\|_2 = \|\hat{t}\|_2 = 1$), a distância de cosseno é calculada por multiplicação matriz-vetor em NumPy:
$$d(\hat{q}, \hat{t}) = 1 - \operatorname{clip}(\hat{t}^\top \hat{q},\; -1,\; 1) \in [0, 2]$$
- Quanto **menor** a distância, maior a similaridade.
- *Atenção:* distância de cosseno **não** é porcentagem de certeza nem probabilidade calibrada.

### 5.2 Estratégias de agregação dos templates do cadastro (`MATCH_AGGREGATION`)
Para uma pessoa $p$ com $k$ templates $\{\hat{t}_1, \dots, \hat{t}_k\}$ **exatamente do mesmo `engine` e `model_version`**:
1. **`prototype` (padrão validado):**
   $$\bar{t}_p = \frac{\frac{1}{k}\sum_{i=1}^k \hat{t}_i}{\left\|\frac{1}{k}\sum_{i=1}^k \hat{t}_i\right\|_2}, \quad d_p(\hat{q}) = 1 - \bar{t}_p^\top \hat{q}$$
   Reduz ruído de cada captura individual e, no LFW de 336 identidades, reduziu o `EER` condicional de `0,30%` (`max`) para **`0,17%`** e cortou erros de nome errado pela metade.
2. **`max` (menor distância):** $d_p(\hat{q}) = \min_i d(\hat{q}, \hat{t}_i)$. Útil se poses forem muito extremas, mas eleva risco de colisão com impostores em *open-set*.
3. **`topk_mean`:** média das 2 menores distâncias.

### 5.3 Regra de decisão *open-set* (limiar + margem)
Ordenando as identidades por $d_{(1)} \le d_{(2)} \le \dots \le d_{(N)}$:
- Margem: $m = d_{(2)} - d_{(1)}$ (se $N = 1$, $m = \text{None}$).
- Limiar por faixa etária e engine (`threshold_for(person)`):
  - `SFace`: adulto `0.50`, adolescente `0.48`, criança `0.45`; margem `0.02`.
  - `AuraFace`: adulto `0.55`, adolescente `0.52`, criança `0.48`; margem `0.02` *(valores exploratórios)*.
- Decisão:
  $$\text{recognized} \iff d_{(1)} \le \tau_{\text{age,engine}} \;\land\; \bigl(m \text{ is None} \;\lor\; m \ge m_{\min,\text{engine}}\bigr)$$
  Caso contrário, **`unknown`** — nenhuma presença é gravada e **não há decisão manual de operador**. Em casos de gêmeos idênticos ou sósias muito próximos, a margem $m$ força rejeição conservadora em vez de "chutar" uma identidade.

### 5.4 Fusão multi-quadro na requisição `/recognize` (`MULTI_FRAME_FUSION`)
Recebe de 3 a 5 quadros por requisição. Quadros que falharem qualidade/detecção são descartados individualmente (desde que reste pelo menos `MIN_VALID_FRAMES = 3`). Falha de anti-spoof aborta imediatamente toda a requisição.

Para os $V$ quadros válidos com embeddings $\hat{q}_1, \dots, \hat{q}_V$ e qualidades $w_i = \max(0.1, q_i)$:
- **`hybrid` (padrão):**
  1. Calcula o embedding fundido ponderado pela qualidade:
     $$\hat{q}_{\text{fused}} = \frac{\sum_{i=1}^V w_i \hat{q}_i}{\left\|\sum_{i=1}^V w_i \hat{q}_i\right\|_2}$$
  2. Classifica $\hat{q}_{\text{fused}}$ via limiar + margem.
  3. Verifica **consenso Rank-1**: conta em quantos quadros individuais a identidade vencedora também foi o 1º colocado. Exige $\text{rank1\_agreed} \ge \lfloor V/2 \rfloor + 1$.
  4. **Segurança:** impede que uma rajada misturada (ex.: 2 quadros da pessoa A e 2 da pessoa B enquanto trocam de lugar na câmera) gere reconhecimento indevido.
- **`weighted_embedding`:** decide apenas por $\hat{q}_{\text{fused}}$ (sem exigir maioria Rank-1).
- **`vote`:** maioria simples dos votos já classificados quadro a quadro (`consensus()`).

### 5.5 Consistência intra-identidade e atomicidade no cadastro
No `POST /people/{id}/faces`:
- As fotos ficam em *staging* na tabela `pending_face_templates` enquanto o cadastro não completa `ENROLLMENT_MIN_TEMPLATES = 5` fotos aprovadas.
- Cada nova foto é comparada por **distância de cosseno** contra todas as fotos já em *staging*; se qualquer par ultrapassar `ENROLLMENT_MAX_INTRA_DISTANCE_SFACE = 0.55` (`0.60` no AuraFace), a foto é rejeitada com `"As fotos parecem pertencer a pessoas diferentes; refaça a sequência"`.
- Apenas com `finalize=true` e `>= 5` fotos em *staging* os templates antigos (`FaceTemplate`) são substituídos na **mesma transação SQL**, e `person.active` vira `True`. Se o usuário cancelar ou houver erro no meio, o cadastro anterior válido permanece **100% intacto**.

---

## 6. Especificação da API HTTP (`app/main.py`, `app/api/`)

Todas as rotas administrativas e de reconhecimento exigem header **`X-API-Key`** igual a `API_KEY` (exceto `/health`). Não existe endpoint de confirmação manual de reconhecimento incerto.

| Método e rota | Auth | Função principal | Códigos de status relevantes |
| --- | :---: | --- | --- |
| `GET /health` | Não | Estado do banco, modelos, engine, versão, anti-spoof, agregação, fusão, TTA, iluminação, política de menores e limiares públicos (sem segredos) | `200` |
| `POST /people` | Sim | Cria pessoa/estudante (`name`, `external_id`, `age_group`: `child\|teen\|adult`, `class_name`, `active`) | `201`, `401`, `403` (menor desabilitado), `409` (`external_id` duplicado) |
| `GET /people` | Sim | Lista cadastros com contagem de templates totais, no motor atual e metadados LGPD de consentimento | `200`, `401` |
| `PATCH /people/{id}` | Sim | Atualiza `name`, `class_name`, `external_id`, `age_group`, `active`, `non_biometric_fallback` | `200`, `401`, `403`, `404`, `409`, `422` |
| `POST /people/{id}/consent` | Sim | Registra protocolo do termo assinado (`guardian_name`, `guardian_relation`, `guardian_verification_method`, `consent_document_ref`, `consent_version`); bloqueia `titular_adulto` para menores | `200`, `401`, `404`, `422` |
| `POST /people/{id}/consent/revoke` | Sim | Marca `consent_revoked_at`, desativa pessoa, ativa `non_biometric_fallback=true`, **apaga imediatamente** `FaceTemplate` e `PendingFaceTemplate` e invalida cache | `200`, `401`, `404` |
| `POST /people/{id}/faces` | Sim | Recebe 1–5 JPEG/PNG ($\le 8$ MiB). Queries: `begin=true` (limpa staging), `finalize=true` (exige $\ge 5$ fotos consistentes e promove atomicamente). Para menores, exige `ALLOW_NON_ADULT_BIOMETRICS=true` **e** consentimento válido | `200`, `401`, `403`, `404`, `422`, `503` |
| `POST /people/{id}/faces/cancel` | Sim | Descarta staging pendente preservando templates antigos ativos | `204`, `401`, `404` |
| `DELETE /people/{id}` | Sim | Remove pessoa, templates, pendentes e presenças em cascata; desvincula `RecognitionEvent.person_id` (`NULL`) e invalida cache | `204`, `401`, `404` |
| `POST /recognize` | Sim | Recebe 3–5 JPEG/PNG ($\le 8$ MiB) + query opcional `device_id`. Grava presença **só se `recognized`** (única por pessoa/data). Limita eventos `unknown` a 1 a cada 30 s por dispositivo | `200`, `401`, `409` (sem cadastros no engine atual), `422` (quadros insuficientes ou `anti_spoof_failed`), `503` |
| `GET /attendance` | Sim | Lista presenças por `day` (`YYYY-MM-DD`) e filtro opcional `class_name` | `200`, `401` |
| `GET /attendance/export` | Sim | Exporta CSV UTF-8 das presenças com proteção contra *formula injection* (`=`, `+`, `-`, `@`, `\t`, `\r` prefixados com `'`) | `200`, `401` |

**Exemplo de resposta `POST /recognize` (sem imagens nem vetores):**
```json
{
  "recognition_id": 42,
  "result": "recognized",
  "person": { "id": 7, "name": "Exemplo", "class_name": "5º A" },
  "distance": 0.2143,
  "margin": 0.3618,
  "latency_ms": 96,
  "attendance_recorded": true,
  "already_recorded_today": false,
  "frames_agreed": 5,
  "frames_total": 5,
  "frames_valid": 5,
  "fusion_mode": "hybrid",
  "illumination_modes": ["raw"],
  "reason_code": "recognized",
  "rejection_reasons": {}
}
```

**CORS:** restrito via regex a `https?://(localhost|127.0.0.1)(:\d+)?`, sem `allow_origins=["null"]`, com métodos `GET, POST, PATCH, DELETE, OPTIONS` e headers `X-API-Key, Content-Type`.

---

## 7. Modelo de dados, cifragem e migrações (`app/storage/`)

```mermaid
erDiagram
    people ||--o{ face_templates : "possui (ON DELETE CASCADE)"
    people ||--o{ pending_face_templates : "staging atomico (CASCADE)"
    people ||--o{ attendance : "registra (UNIQUE person_id, date)"
    people ||--o{ events : "referencia opcional (SET NULL)"

    people {
        int id PK
        string external_id UK
        string name
        string age_group "child | teen | adult"
        string class_name
        bool active
        datetime consent_granted_at
        datetime consent_revoked_at
        string consent_version
        string consent_document_ref
        string guardian_name
        string guardian_relation
        string guardian_verification_method
        bool non_biometric_fallback
        datetime created_at
    }
    face_templates {
        int id PK
        int person_id FK
        string engine
        string model_version "VARCHAR(64)"
        blob embedding "Fernet(float32 bytes)"
        float quality
        datetime created_at
    }
    pending_face_templates {
        int id PK
        int person_id FK
        string engine
        string model_version "VARCHAR(64)"
        blob embedding "Fernet(float32 bytes)"
        float quality
        datetime created_at
    }
    attendance {
        int id PK
        int person_id FK
        date date "UQ(person_id, date)"
        datetime recorded_at
        float distance
        string method
        string device_id
    }
    events {
        int id PK
        string result
        int person_id FK
        float distance
        float margin
        int latency_ms
        datetime created_at
        datetime confirmed_at
    }
```

- **Cifragem em repouso (`crypto.py`):** cada embedding é serializado como `np.asarray(vector, dtype=np.float32).tobytes()` (512 bytes para SFace 128-dim; 2048 bytes para AuraFace 512-dim) e cifrado com **Fernet** (AES-128-CBC + HMAC-SHA256 com timestamp). Perder `EMBEDDING_ENCRYPTION_KEY` torna todos os vetores irrecuperáveis.
- **Integridade referencial:** constraints/FKs nativas no PostgreSQL; no fallback SQLite, `PRAGMA foreign_keys=ON` aplicado em toda conexão via listener de evento SQLAlchemy.
- **Migrações idempotentes (`migrations.py`):** executadas no `lifespan` do FastAPI — ampliam `face_templates.model_version` de `VARCHAR(32)` para `VARCHAR(64)` (recriação segura com cópia de dados) e adicionam as 8 colunas de metadados LGPD em `people` via `ALTER TABLE` caso ausentes.

---

## 8. Configuração por variáveis de ambiente (`.env.example`)

| Variável | Padrão (`app/config.py`) | Descrição |
| --- | --- | --- |
| `FACE_MODEL` | `SFace` | Motor de embedding: `SFace` (padrão) ou `AuraFace` (opcional) |
| `REQUIRE_ANTI_SPOOFING` | `true` | Exige MiniFASNet ONNX em toda captura |
| `ANTI_SPOOF_MIN_SCORE` | `0.50` | Score mínimo da classe *real* no MiniFASNet |
| `ALLOW_NON_ADULT_BIOMETRICS` | `false` | Trava global para cadastro de `child`/`teen` |
| `ALLOW_BACKGROUND_FACES` | `false` *(no `.env` local: `true`)* | Ignora rostos distantes ao fundo no `/recognize` |
| `ADAPTIVE_ILLUMINATION` | `auto` | Normalização adaptativa LAB (`auto` ou `off`) |
| `ENABLE_FLIP_TTA` | `true` | Embedding médio com espelhamento horizontal |
| `MULTI_FRAME_FUSION` | `hybrid` | Fusão multi-quadro (`hybrid`, `weighted_embedding`, `vote`) |
| `MATCH_AGGREGATION` | `prototype` | Agregação de templates (`prototype`, `max`, `topk_mean`) |
| `THRESHOLD_SFACE_ADULT` / `TEEN` / `CHILD` | `0.50` / `0.48` / `0.45` | Distância cosseno máxima SFace (provisórios) |
| `MATCH_MARGIN_SFACE` | `0.02` | Margem mínima entre 1º e 2º candidatos (SFace) |
| `THRESHOLD_AURAFACE_ADULT` / `TEEN` / `CHILD` | `0.55` / `0.52` / `0.48` | Distância cosseno máxima AuraFace (exploratórios) |
| `MATCH_MARGIN_AURAFACE` | `0.02` | Margem mínima (AuraFace) |
| `ENROLLMENT_MIN_TEMPLATES` | `5` | Mínimo obrigatório de fotos consistentes no cadastro |
| `ENROLLMENT_MAX_INTRA_DISTANCE_SFACE` / `AURAFACE` | `0.55` / `0.60` | Distância cosseno máxima permitida entre pares do mesmo cadastro |
| `MIN_VALID_FRAMES` | `3` | Quadros válidos mínimos para decisão em `/recognize` |
| `MIN_FACE_SIZE` | `80` | Menor lado mínimo da bounding box (px) |
| `MAX_FACE_YAW_RATIO` / `MAX_FACE_ROLL_DEGREES` | `0.55` / `25.0` | Limites geométricos de pose |
| `ORT_INTRA_OP_THREADS` | `4` | Threads CPU do ONNX Runtime |

---

## 9. Resultados experimentais medidos (LFW) e limites honestos

> [!WARNING]
> Todos os números abaixo foram medidos na base pública **LFW** (retratos estáticos, sem teste real de vivacidade e com apenas `N = 85` identidades desconhecidas). **Eles não comprovam >96% em ambiente escolar real** e servem apenas para comparação técnica entre arquiteturas e calibração exploratória.

### 9.1 Evolução histórica (20 identidades / 225 conhecidas / 85 desconhecidas)

| Pipeline | Acertos (ponta a ponta) | Rank-1 (válidos) | CAR (válidos) | Nome errado | Falsos aceites | Folga (`min_imp − max_gen`) | Latência `p50 / p95` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dlib + FasNet (legado removido) | 126/225 (56,0%) | — | — | — | 1/85 | — | 234,7 / 267,6 ms *(c/ FasNet)* |
| `deepface-sface` (legado removido) | 78/225 (34,7%) | — | — | — | 16/100 | — | 189,7 / 224,9 ms |
| `SFace-YuNet` v1 (estrito, `max`, L2 `1.00`) | 163/225 (72,4%) | 100% | 98,2% | 0 | 0/85 | +0,004 (L2) | 7,1 / 8,0 ms *(s/ FasNet)* |
| `SFace-YuNet` v2 (`bg=true`, `prototype`, cos `0.50`) | **186/225 (82,7%)** | **100%** (188/188) | **98,9%** (186/188) | 0 | 0/85 | **+0,1342** | **6,5 / 7,7 ms** *(s/ FasNet)* |
| `AuraFace-v1` v2 (`bg=true`, `prototype`, cos `0.40`*) | 154/225 (68,4%) | 100% (188/188) | 81,9%* | 0 | 0/85 | +0,0794 | 117,5 / 119,7 ms *(s/ FasNet)* |

*\*Limiar `0.40` estava restritivo demais para AuraFace; posteriormente ajustado para `0.55` exploratório.*

### 9.2 Escala ampliada — LFW completo (336 identidades / 4.064 conhecidas / 85 desconhecidas)

| Agregação (`SFace-YuNet`, `bg=true`, cos `0.50`) | Válidas | Rank-1 (válidos) | CAR ponta a ponta | CAR (válidos) | Nome errado | Falsos aceites | `EER` (válidos) | Latência `p50 / p95` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `max` | 3.508 / 4.064 | 99,77% (8 erros) | 85,26% | 98,77% | 2 | 0/85 | 0,30% | 12,7 / 21,5 ms |
| **`prototype`** | 3.508 / 4.064 | **99,91% (3 erros)** | **85,63%** | **99,20%** | **1** | **0/85** | **0,17%** | 15,0 / 26,3 ms |

### 9.3 Comparativo justo: 3 vs. 5 fotos de cadastro (173 identidades, 2.825 consultas idênticas)

| Templates (`k`) | Rank-1 (válidos) | CAR `@0.50` (válidos) | Nome errado | Falsos aceites | Genuíno `p50 / p95 / p99` | Impostor `min / p5` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `3` fotos | 2.822/2.825 (99,89%) | 2.805/2.825 (99,29%) | 1 | 0/72 | 0,2268 / 0,3738 / 0,4781 | 0,5540 / 0,6012 |
| **`5` fotos** | 2.821/2.825 (99,86%) | **2.813/2.825 (99,58%)** | 1 | 0/72 | **0,2064 / 0,3489 / 0,4515** | 0,5581 / 0,5780 |

### 9.4 Stress-test de cenários adversos (40 identidades / 321 consultas / 85 desconhecidas)

| Cenário simulado | Legado (`off`, sem flip) | **Adaptativo + Flip TTA** | Ganho ponta a ponta | `wr / FA` | Taxa real 1 rosto* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clean` (luz ideal) | 78,5% (255/321) | **78,5%** (255/321) | 0 regressão | `0 / 0` | **94,7%** |
| `low_light` (luz baixa) | 61,1% (202/321) | **83,8%** (277/321) | **+22,7 pp** | `0 / 0` | **95,7%** |
| `very_low_light` (muito escuro) | 0,6% (2/321) | **77,9%** (286/321) | **+77,3 pp** | `0 / 0` | **85,0%** |
| `overexposed` (luz estourada) | 31,5% (103/321) | **44,9%** (146/321) | **+13,4 pp** | `0 / 0` | **51,8%** |
| `backlit` (contraluz) | 25,2% (83/321) | **84,7%** (292/321) | **+59,5 pp** | `0 / 0` | **90,4%** |
| `side_shadow` (sombra lateral) | 76,0% (247/321) | **77,9%** (256/321) | **+1,9 pp** | `0 / 0` | **90,6%** |
| `blur_cheap_cam` (blur/JPEG 42) | 74,8% (242/321) | **74,5%** (242/321) | `-0,3 pp` | `0 / 0` | **88,8%** |

*\*Descontadas apenas as fotos do LFW com duas pessoas próximas lado a lado.*

- **Comparativo `SFace` vs. `AuraFace-v1` (mesmo modo adaptativo, limiar `0.55` no AuraFace):** `AuraFace-v1` teve desempenho **inferior** em luz difícil (`low_light`: `89,5%` com `FA=1` vs. `97,1%` `FA=0` do SFace; `very_low_light`: `74,8%` vs. `87,4%`; `backlit`: `87,7%` vs. `93,2%`) e custo **~4–5× maior** em CPU.
- **Latência final em CPU com TUDO ligado (`SFace + YuNet + MiniFASNet + Adaptativo + Flip TTA`, `ORT_INTRA_OP_THREADS=4`, 60 imagens):** **`17,7 ms (p50) / 19,8 ms (p95)`** (~13,3× mais rápido que o fluxo legado anterior).
- **Fusão multi-quadro (`hybrid`, rajada de 5 quadros com jitter de luz/blur, `n=207`):** reduziu `gen_p95` de `0,3550` para **`0,3373`**, mantendo `wr=0`, `FA=0` e `imp_min=0,6012`.
- **Limitações físicas e biométricas conhecidas:**
  - **Gêmeos idênticos:** modelos faciais 2D **não** distinguem gêmeos monozigóticos com confiabilidade; o sistema protege contra erro via `MATCH_MARGIN`, exigindo alternativa não biométrica.
  - **Crianças e adolescentes:** o crescimento craniofacial reduz a similaridade ao longo do tempo, exigindo recadastro periódico (ex.: semestral ou anual).
  - **Saturação física do sensor:** pixels queimados em branco (`255`) ou ruído extremo não podem ser recuperados por software — luz frontal difusa e evitar janelas atrás do sujeito são determinantes.

---

## 10. Ferramentas de avaliação e calibração (`scripts/`)

- `scripts/init_secret.py`: gera segredos fortes (`API_KEY` e chave Fernet) no `.env`.
- `scripts/download_models.py [--model sface|auraface]`: provisiona pesos verificando SHA-256 exato (sem download em runtime HTTP).
- `scripts/download_lfw.py`: baixa e verifica LFW, criando split determinístico com identidades disjuntas em `data/lfw-evaluation/`.
- `scripts/evaluate.py`: relatório open-set completo (`Rank-1`, `CAR`, `TAR@FAR=1%/0,1%`, `EER` condicional e ponta a ponta, *holdout* calibração→teste, rejeições por motivo).
- `scripts/evaluate_adverse.py`: stress-test sintético controlado de 7 condições adversas.
- `scripts/calibrate_camera.py`: CLI standalone **sem front-end** para calibrar limiar e diagnosticar luz/blur/fila/anti-spoof com um conjunto real autorizado em cada unidade escolar.

---

## 11. Licenças open source e conformidade jurídica (LGPD / ECA)

### 11.1 Auditoria resumida de software e pesos
- **Pacotes Python (`requirements.txt`):** todos permissivos (`MIT`, `BSD-3-Clause`, `Apache-2.0`, `Boost Software License`), com wheels pré-compilados no Python 3.14. Nenhum pacote `GPL`/`AGPL`; DeepFace, Dlib e CMake não são dependências de runtime.
- **Pesos permitidos:** `YuNet` (`MIT`), `SFace` (`Apache-2.0`), `AuraFace-v1 glintr100.onnx` (`Apache-2.0`), `MiniFASNetV2/V1SE` (código `Apache-2.0`; direitos específicos dos arquivos de pesos e proveniência dos dados de treino devem passar por revisão jurídica antes de comercialização/implantação — detalhes e hashes SHA-256 em [modelos.md](modelos.md)).
- **Bloqueados por licença não comercial:** `InsightFace` (`buffalo_l`, `antelopev2`, `scrfd_10g_bnkps.onnx`), `AdaFace`, `EdgeFace` oficial (`CC BY-NC-SA 4.0`), `FaceNet512` (VGGFace2/CASIA) e `InspireFace`.

### 11.2 Governança LGPD / ECA / ANPD (detalhes e modelos em [juridico-lgpd-escolas.md](juridico-lgpd-escolas.md))
- Dado biométrico é **dado pessoal sensível** (LGPD, art. 5º, II).
- Para crianças (`< 12 anos`) e adolescentes (`12–17 anos`), aplica-se o **art. 14 da LGPD**, o **ECA**, o **Enunciado CD/ANPD nº 1/2023** e o **ECA Digital (Lei nº 15.211/2025, vigente desde 17/03/2026)**.
- Precedente crítico: **ANPD × SEED/PR (Nota Técnica nº 4/2026 e PAS de dez/2026)** reforça que biometria escolar em massa sem alternativa menos invasiva é considerada tratamento excessivo.
- O software já implementa:
  - processamento de imagem apenas em memória e cifragem Fernet em repouso;
  - bloqueio de menores por padrão (`ALLOW_NON_ADULT_BIOMETRICS=false` no `.env.example`);
  - exigência dupla para menores (flag global **e** consentimento específico do responsável legal via `POST /people/{id}/consent`);
  - revogação imediata com exclusão biométrica preservando `non_biometric_fallback=true` (`POST /people/{id}/consent/revoke`).
- *Nota:* ainda dependem da instituição parecer jurídico, DPO, ROPA, RIPD, política de retenção/incidentes, DPA (Controlador × Operador) e alternativa oficial sem biometria.

---

## 12. Qualidade verificada e pendências para produção

### 12.1 Testes automatizados atuais (`36 passed`, `2 skipped` sem `TEST_POSTGRES_URL`)
- `tests/test_crypto.py`: cifragem/decifragem Fernet.
- `tests/test_matcher.py`: distância de cosseno, cache LRU, agregações (`max`, `prototype`, `topk_mean`), margem, filtro estrito por `engine`/`model_version`.
- `tests/test_fasnet.py`: agregação dos scores MiniFASNet ONNX, recorte 80×80, rejeição de spoof e fail-closed em erro de inferência.
- `tests/test_illumination.py`: preservação de luz ideal (`raw`) e normalização de escuro/estourado.
- `tests/test_migrations.py`: idempotência das migrações SQLite/PostgreSQL (`model_version`, colunas LGPD e isolamento por escola) preservando registros.
- `tests/test_api.py`: menores bloqueados, exigência de consentimento do responsável, rejeição de `titular_adulto` para menores, revogação com limpeza biométrica, troca atômica de 5 fotos, inconsistência intra-identidade, fusão `hybrid` contra rajada mista, anti-spoof *fail-closed*, presença única/dia, CSV escapado contra *formula injection* e exclusão em cascata.

### 12.2 Pendências obrigatórias antes de uso escolar real
1. **Validação de campo independente** (câmera e iluminação finais, adultos voluntários em sessões distintas, ataques reais de tela/papel contra `MiniFASNet`, `N ≥ 1.000` desconhecidos para estimar `FAR ≈ 0,1%`).
2. **Ambiente físico:** iluminação frontal difusa, câmera na altura dos olhos, sem contraluz e demarcação de fila única.
3. **Hardening de produção:** autenticação institucional com papéis (RBAC) substituindo a `API_KEY` única, TLS/HTTPS, rotação e backup cifrado da chave Fernet, logs estruturados de auditoria e rotina automatizada de retenção/descarte.
4. **Integração escolar (SIS):** contrato/documentação oficial da API de destino, mapeamento de matrícula/turma/data, conector idempotente com retentativa/reconciliação e homologação.
5. **Conformidade formal:** parecer jurídico, DPO, RIPD, termos assinados (modelos prontos em [juridico-lgpd-escolas.md](juridico-lgpd-escolas.md)), revisão de proveniência dos pesos e fluxo operacional **sem biometria**.
6. **Nota sobre `.env` local de desenvolvimento:** para testes locais o usuário pode alternar `ALLOW_NON_ADULT_BIOMETRICS=true`; em implantação ou commit de referência, manter `false` até concluir os itens 1–5.

---

## 13. Nota sobre o front-end de demonstração

Os arquivos `app/web/index.html` e `app/web/admin.html` são **protótipos descartáveis de demonstração** construídos sem frameworks nem CDNs externas, servidos diretamente pelo FastAPI em `/` e `/admin`. Eles servem unicamente para demonstrar como um cliente HTTP consome `/recognize`, `/people`, `/people/{id}/consent`, `/people/{id}/faces`, `/attendance` e `/health` (com captura de câmera em memória, prévia espelhada, grade, aviso de luz, tela cheia e confirmação pós-cadastro). Em um projeto real integrado a uma escola ou produto maior, o front-end pode ser integralmente substituído (web, totem, app desktop ou mobile) **sem alterar o núcleo do back-end**.

---

## 14. Documentos relacionados

- [benchmark-lfw.md](benchmark-lfw.md) — tabelas completas dos experimentos LFW e stress-test adverso.
- [modelos.md](modelos.md) — auditoria de hashes SHA-256, licenças e proveniência dos pesos.
- [juridico-lgpd-escolas.md](juridico-lgpd-escolas.md) — análise legislativa LGPD/ECA/ANPD e 5 modelos de termos.
- [operacao.md](operacao.md) — guia prático de instalação, execução, calibração e rotas.
- [relatorio-integracao-escolar.md](relatorio-integracao-escolar.md) — visão executiva de integração escolar.
