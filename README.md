# Presença por Reconhecimento Facial (Local / ONNX)

API em **FastAPI + PostgreSQL + ONNX Runtime** para cadastro biométrico facial,
reconhecimento automático *open-set* (1:N) em rajada de quadros e registro diário
de presença. O suporte a PostgreSQL (driver `psycopg` 3) é usado em nuvem; SQLite
continua disponível como fallback local e nos testes. A inferência roda em CPU,
as imagens nunca são enviadas para a nuvem (apenas embeddings cifrados são
persistidos no banco configurado) e a stack usa licenças open source permissivas
(`MIT` / `Apache-2.0` / `BSD`).

> [!IMPORTANT]
> **Status atual:** protótipo técnico funcional em ambiente local. **Não está
> aprovado para implantação escolar automática em produção** sem validação
> independente na câmera/iluminação finais, amostra ampla de desconhecidos,
> revisão jurídica/LGPD e alternativa oficial **sem biometria**.
>
> **Nota sobre a interface web:** as páginas `/` (quiosque) e `/admin`
> (administração) existem como **demonstração visual de referência** para testar
> e ilustrar o uso da API. O núcleo do projeto é o **back-end** (API, motor
> neural local, pré-processamento adaptativo, anti-spoofing, matching e
> governança de consentimento).

---

## Principais recursos

- **Pipeline neural unificado (OpenCV + ONNX Runtime):**
  - **YuNet** (`MIT`): detector facial único e 5 landmarks para alinhamento e pose (`roll`/`yaw`).
  - **SFace** (`Apache-2.0`, padrão, 128-dim) e **AuraFace-v1** (`Apache-2.0`, opcional, 512-dim).
  - **MiniFASNetV2 + MiniFASNetV1SE ONNX**: anti-spoofing (*fail-closed*) usando diretamente a bounding box do YuNet.
- **Robustez a câmeras e iluminação variadas (`app/engine/illumination.py`):**
  - Em luz ideal, a imagem segue **intacta** (`raw`).
  - Em baixa luz / contraluz, aplica filtro bilateral leve + gamma adaptativo LAB + CLAHE suave (`clipLimit=1.5`) **apenas no recorte alinhado de reconhecimento** (o MiniFASNet **nunca** recebe CLAHE).
  - Em luz estourada, aplica compressão gamma adaptativa.
  - **Horizontal-Flip TTA** e **fusão híbrida multi-quadro** ponderada pela qualidade com exigência de maioria Rank-1.
- **Cadastro atômico de 5 fotos obrigatórias:** staging via `pending_face_templates`, checagem de consistência intra-identidade por distância de cosseno e preservação dos templates antigos em caso de erro ou cancelamento.
- **Matching *open-set* vetorizado:** distância de cosseno em NumPy, cache LRU em memória (invalidado a cada alteração), agregação `prototype` por padrão, limiar e margem mínima (`unknown` não grava presença; não existe confirmação manual de operador).
- **Privacidade e conformidade LGPD/ECA:**
  - Imagens processadas **apenas em memória** e descartadas após a leitura.
  - Vetores (*embeddings*) cifrados com **Fernet** no banco (PostgreSQL em produção ou SQLite local).
  - Cadastro biométrico de menores **bloqueado por padrão** (`ALLOW_NON_ADULT_BIOMETRICS=false`); quando habilitado, exige consentimento específico e válido do responsável legal (`POST /people/{id}/consent`).
  - Revogação imediata (`POST /people/{id}/consent/revoke`) que apaga os vetores biométricos mantendo o cadastro para alternativa sem biometria.

---

## Como baixar e executar

**Ambiente testado:** Linux (Fedora 44), Python `3.14.11`, CPU.

### 1. Clonar o repositório

```bash
git clone https://github.com/TioBrock/ReconhecimentoFacial.git
cd ReconhecimentoFacial
```

### 2. Criar ambiente virtual e instalar dependências

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` contém apenas o runtime e usa wheels pré-compilados (sem
compilação C++). Para rodar testes localmente, instale também
`requirements-dev.txt`.

### 3. Configurar segredos e banco (`.env`)

Para PostgreSQL em nuvem (recomendado em produção), informe a `DATABASE_URL`
do provedor com TLS:

```bash
.venv/bin/python scripts/init_secret.py \
  --database-url 'postgresql+psycopg://usuario:senha@host:5432/banco?sslmode=require'
```

Sem `--database-url`, o script cria `.env` com SQLite local em
`data/attendance.db` (útil para desenvolvimento e testes). O script gera
`API_KEY` e `EMBEDDING_ENCRYPTION_KEY` (chave Fernet). **Faça backup protegido
da chave Fernet**: perdê-la torna os embeddings cifrados ilegíveis, inclusive
após migrar para a nuvem.

Para migrar os dados já existentes no SQLite local para o PostgreSQL:

```bash
.venv/bin/python scripts/migrate_sqlite_to_postgres.py \
  --sqlite-path data/attendance.db \
  --database-url 'postgresql+psycopg://usuario:senha@host:5432/banco?sslmode=require'
```

O script cria/migra o schema no destino, preserva IDs, presenças, credenciais e
embeddings cifrados, e ajusta as sequences do PostgreSQL. Use `--replace`
somente quando quiser limpar as tabelas do destino antes de copiar. O serviço
que usar o PostgreSQL deve ter exatamente a mesma `EMBEDDING_ENCRYPTION_KEY`.

### 4. Baixar e verificar os pesos dos modelos (SHA-256)

```bash
# Padrão (SFace + YuNet + MiniFASNet)
.venv/bin/python scripts/download_models.py

# Opcional: baixar também AuraFace-v1 (somente glintr100.onnx, Apache-2.0)
.venv/bin/python scripts/download_models.py --model auraface
```

Os pesos ficam em `WEIGHTS_DIR` (padrão `data/weights/`, ignorado pelo Git).
Nenhum peso é baixado durante requisições HTTP. Em deploy na nuvem, execute
`scripts/download_models.py` no build/start ou monte um disco persistente com
esses arquivos antes de iniciar a API.

### 5. Iniciar a API

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Documentação interativa (OpenAPI/Swagger):** `http://127.0.0.1:8000/docs`
- **Health check e parâmetros ativos:** `http://127.0.0.1:8000/health`
- **Demo de quiosque:** `http://127.0.0.1:8000/`
- **Demo administrativa:** `http://127.0.0.1:8000/admin`

> A câmera no navegador exige `localhost` ou `HTTPS`.

---

## Principais rotas da API

Todas as rotas (exceto `/health`) exigem o header `X-API-Key`. A chave mestra
definida em `API_KEY` mantém acesso administrativo local e pode operar em nome
de uma escola via `X-School-Id` (padrão `DEFAULT_SCHOOL_ID`). Para integração
multi-escola, crie credenciais escopadas por escola:

```bash
.venv/bin/python scripts/create_credential.py \
  --school-id <uuid-da-escola> --scopes read,enroll,recognize
```

Uma credencial escopada só acessa a própria escola: se `X-School-Id` for
enviado e divergir, a API responde `403`. Escopos disponíveis: `read`
(consultas), `enroll` (cadastro/consentimento) e `recognize` (reconhecimento).
A chave crua é exibida uma única vez; o banco guarda apenas SHA-256.

Para operação atrás do Íris, defina `ENABLE_ADMIN_UI=false` e, se desejado,
`ENABLE_DOCS=false`; a administração deve ocorrer pelo Íris.

| Rota | Função |
| --- | --- |
| `GET /health` | Estado do banco, modelos, engine, anti-spoof e parâmetros públicos |
| `POST /people` | Cria cadastro (`adult`, `teen` ou `child`; menores bloqueados por padrão) |
| `GET /people` | Lista cadastros, templates no motor atual e status de consentimento LGPD |
| `PATCH /people/{id}` | Atualiza nome, turma, matrícula, status ativo ou fallback não biométrico |
| `POST /people/{id}/consent` | Registra protocolo do termo de consentimento assinado |
| `POST /people/{id}/consent/revoke` | Revoga consentimento e apaga vetores biométricos imediatamente |
| `POST /people/{id}/faces` | Envia 1–5 JPEG/PNG (`begin=true` inicia staging; `finalize=true` exige 5 fotos) |
| `POST /people/{id}/faces/cancel` | Cancela staging preservando templates anteriores válidos |
| `DELETE /people/{id}` | Remove pessoa, templates, pendentes e presenças (desvincula eventos) |
| `POST /recognize` | Recebe 3–5 quadros JPEG/PNG; grava presença única/dia só se `recognized` |
| `GET /attendance` | Consulta presenças por `day=YYYY-MM-DD` e `class_name` |
| `GET /attendance/export` | Exporta CSV protegido contra *formula injection* |
| `POST /credentials` | Cria credencial escopada por escola (somente chave mestra) |
| `GET /credentials` | Lista credenciais sem expor a chave crua (somente chave mestra) |
| `DELETE /credentials/{id}` | Revoga credencial imediatamente (somente chave mestra) |

---

## Configuração (`.env.example`)

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./data/attendance.db` no fallback | URL do banco; em nuvem use `postgresql+psycopg://...?...sslmode=require` (aceita `postgres://` e `postgresql://`) |
| `DATABASE_POOL_PRE_PING` | `true` | Valida conexões ociosas antes do uso no PostgreSQL |
| `DATABASE_POOL_RECYCLE_SECONDS` | `1800` | Recicla conexões antigas do pool |
| `DATABASE_CONNECT_TIMEOUT_SECONDS` | `10` | Timeout de conexão ao PostgreSQL (segundos) |
| `API_KEY` | gerado por `scripts/init_secret.py` | Chave mestra administrativa (roteamento opcional por `X-School-Id`) |
| `DEFAULT_SCHOOL_ID` | `default` | Escola usada pela chave mestra quando `X-School-Id` não é enviado |
| `ENABLE_ADMIN_UI` | `true` | Serve `/` e `/admin`; definir `false` na nuvem |
| `ENABLE_DOCS` | `true` | Serve `/docs`, `/redoc` e `/openapi.json`; definir `false` se não desejar expor o schema |
| `WEIGHTS_DIR` | `data/weights` | Diretório dos pesos ONNX (YuNet, SFace/AuraFace e MiniFASNet) |
| `FACE_MODEL` | `SFace` | `SFace` (padrão) ou `AuraFace` (opcional) |
| `REQUIRE_ANTI_SPOOFING` | `true` | Exige MiniFASNet ONNX em toda captura |
| `ALLOW_NON_ADULT_BIOMETRICS` | `false` | Bloqueia cadastro de menores por padrão |
| `ALLOW_BACKGROUND_FACES` | `false` | Ignora rostos distantes no `/recognize` quando `true` |
| `ADAPTIVE_ILLUMINATION` | `auto` | Normalização adaptativa LAB (`auto` ou `off`) |
| `ENABLE_FLIP_TTA` | `true` | Embedding médio com espelhamento horizontal |
| `MULTI_FRAME_FUSION` | `hybrid` | Fusão multi-quadro (`hybrid`, `weighted_embedding`, `vote`) |
| `MATCH_AGGREGATION` | `prototype` | Agregação (`prototype`, `max`, `topk_mean`) |
| `ENROLLMENT_MIN_TEMPLATES` | `5` | Fotos consistentes obrigatórias no cadastro |
| `MIN_VALID_FRAMES` | `3` | Quadros válidos mínimos em `/recognize` |
| `THRESHOLD_SFACE_ADULT` | `0.50` | Distância cosseno máxima SFace (provisório) |
| `MATCH_MARGIN_SFACE` | `0.02` | Margem mínima entre 1º e 2º candidatos |
| `ORT_INTRA_OP_THREADS` | `4` | Threads CPU do ONNX Runtime |

---

## Testes, avaliação e auto-calibração

### Suite de testes automatizados

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/pytest -q
```

Cobre cifragem Fernet, matching vetorizado/cache, agregação e fail-closed do
MiniFASNet ONNX, iluminação adaptativa, migrações idempotentes (SQLite e
PostgreSQL), normalização de `DATABASE_URL`, cópia SQLite → PostgreSQL e fluxo
completo da API (menores/consentimento, revogação, troca atômica de 5 fotos,
fusão híbrida, anti-spoof *fail-closed*, CSV escapado e exclusão em cascata).
Testes de integração PostgreSQL são executados quando `TEST_POSTGRES_URL` aponta
para um banco descartável (veja [docs/operacao.md](docs/operacao.md)).

### Benchmark público LFW (somente comparação de modelos)

```bash
.venv/bin/python -m pip install -r requirements-eval.txt
.venv/bin/python scripts/download_lfw.py
REQUIRE_ANTI_SPOOFING=false .venv/bin/python scripts/evaluate.py data/lfw-evaluation \
  --max-known-identities 0 --max-unknown-images 0 --allow-background-faces \
  --output data/benchmark-sface-full-prototype.json
```

**Resumo medido no LFW** (`REQUIRE_ANTI_SPOOFING=false`, retratos estáticos):
- `SFace-YuNet` completo (**336 identidades / 4.064 conhecidas / 85 desconhecidas**, `prototype`, `bg=true`, cos `0.50`): **99,91% Rank-1** (válidos), **99,20% aceites corretos** (válidos), **85,63% ponta a ponta**, `1` nome errado e `0/85` desconhecidos aceitos.
- Stress-test adverso (40 identidades / 321 consultas, adaptativo + Flip TTA vs. legado): `low_light` `61,1% → 83,8%`, `very_low_light` `0,6% → 77,9%`, `backlit` `25,2% → 84,7%`, `overexposed` `31,5% → 44,9%`, sem regressão em luz ideal (`clean`: `78,5%`, `wr=0`, `FA=0`).
- Latência real em CPU **com MiniFASNet + Adaptativo + Flip TTA** (`threads=4`): **`17,7 ms` (p50) / `19,8 ms` (p95)**.

Esses números **não** comprovam >96% em escola real: o LFW tem apenas `N=85`
desconhecidos e não mede câmera final, movimento, crescimento facial ou ataques
reais de apresentação.

### Auto-calibração por câmera/escola (CLI standalone)

```bash
.venv/bin/python scripts/calibrate_camera.py data/meu-teste-camera \
  --models SFace,AuraFace --output data/camera-calibration-report.json
```

Use somente fotos autorizadas de adultos voluntários. O script processa tudo em
memória e gera métricas agregadas, sugestão conservadora de limiar e dicas de
ajuste físico (iluminação, blur, distância e fila).

---

## Documentação completa

- [Relatório técnico completo (humanos e máquinas)](docs/relatorio-tecnico-completo.md)
- [Guia de operação local e rotas](docs/operacao.md)
- [Benchmarks LFW e stress-test adverso](docs/benchmark-lfw.md)
- [Auditoria de modelos, hashes SHA-256 e licenças](docs/modelos.md)
- [Guia jurídico, LGPD, ECA e modelos de termos](docs/juridico-lgpd-escolas.md)
- [Relatório executivo de integração escolar](docs/relatorio-integracao-escolar.md)
- [Guia de manutenção](AGENTS.md)
