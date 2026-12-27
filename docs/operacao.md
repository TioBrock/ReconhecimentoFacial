# Operação local e em nuvem

## Preparar e iniciar

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/init_secret.py
# Em produção/nuvem, informe o PostgreSQL:
# .venv/bin/python scripts/init_secret.py \
#   --database-url 'postgresql+psycopg://usuario:senha@host:5432/banco?sslmode=require'
.venv/bin/python scripts/download_models.py
.venv/bin/uvicorn app.main:app --reload
```

Para baixar os pesos do `AuraFace-v1` (somente `glintr100.onnx`, Apache-2.0)
para comparação local:

```bash
.venv/bin/python scripts/download_models.py --model auraface
```

- **Quiosque de entrada:** `http://127.0.0.1:8000/`
- **Painel administrativo:** `http://127.0.0.1:8000/admin`
- **Documentação OpenAPI:** `http://127.0.0.1:8000/docs`
- **Saúde e parâmetros ativos:** `GET /health`

A câmera requer `localhost` ou `HTTPS`. Nunca compartilhe a `API_KEY` nem a
chave Fernet; embeddings cifrados dependem da chave Fernet para serem lidos.

## Banco de dados PostgreSQL em nuvem

O banco é selecionado pela variável `DATABASE_URL`. Formatos aceitos:

```bash
# PostgreSQL gerenciado (recomendado em produção/nuvem; use TLS)
DATABASE_URL=postgresql+psycopg://usuario:senha@host:5432/banco?sslmode=require
# Fallback local para desenvolvimento/testes:
DATABASE_URL=sqlite:///./data/attendance.db
```

- `postgres://` e `postgresql://` são normalizados automaticamente para o
  driver `psycopg` 3 (`postgresql+psycopg://`).
- O schema é criado/migrado de forma idempotente no startup da API, incluindo
  as tabelas de multi-escola, consentimento, credenciais e presenças.
- O engine usa `pool_pre_ping`, reciclagem de conexões e timeout de conexão
  configuráveis (`DATABASE_POOL_PRE_PING`, `DATABASE_POOL_RECYCLE_SECONDS`,
  `DATABASE_CONNECT_TIMEOUT_SECONDS`).
- Em PostgreSQL, a integridade referencial é garantida pelas constraints/FKs
  do próprio banco; em SQLite local o listener aplica `PRAGMA foreign_keys=ON`.

### Migrar o SQLite local para PostgreSQL

Com o banco PostgreSQL criado e acessível, rode o script de cópia (ele não
remove nem altera o arquivo SQLite de origem):

```bash
.venv/bin/python scripts/migrate_sqlite_to_postgres.py \
  --sqlite-path data/attendance.db \
  --database-url 'postgresql+psycopg://usuario:senha@host:5432/banco?sslmode=require'
```

- O script cria/migra o schema no destino, copia os registros preservando IDs,
  credenciais (somente hashes), presenças, eventos e embeddings cifrados e
  redefine as sequences do PostgreSQL.
- Se o destino já tiver dados, a migração recusa por segurança; use
  `--replace` apenas de forma consciente para limpar as tabelas antes de copiar.
- **Mantenha a mesma `EMBEDDING_ENCRYPTION_KEY`** no serviço que usará o
  PostgreSQL. A chave Fernet não é copiada para o banco e deve ficar em cofre
  de segredos/variável de ambiente.
- Faça backup protegido do banco e da chave antes da troca; valide `/health` e
  uma consulta autenticada após apontar o serviço para o novo `DATABASE_URL`.

Testes unitários usam SQLite em memória e não leem o `DATABASE_URL` do `.env`.
Para validar migrações e cópia contra um PostgreSQL descartável:

```bash
TEST_POSTGRES_URL='postgresql+psycopg://usuario:senha@localhost:5432/banco_teste' \
  .venv/bin/python -m pytest tests/test_postgres_integration.py -q
```

## Cadastro e recaptura de teste (somente adultos voluntários)

Use a aba **Cadastro / Recaptura** em `/admin`. Selecione um cadastro existente
para atualizar os templates ao trocar de motor/versão ou informe um novo nome.
A sequência captura 5 fotos com contagem regressiva (`frente`, `← esquerda`,
`direita →`, `leve sorriso`, `frente com variação de luz/óculos`).

A substituição é **atômica** via tabela `pending_face_templates`: enquanto as
5 novas fotos não forem aprovadas (incluindo checagem de consistência
intra-identidade por distância de cosseno), os templates anteriores permanecem
ativos. Em caso de cancelamento ou falha, nenhum cadastro válido é perdido.

## Rotas principais (administrativas exigem `X-API-Key`)

- `GET /health` — status, engine, versão, anti-spoof e parâmetros públicos
- `POST /credentials` — cria credencial escopada por escola (somente chave
  mestra); `GET /credentials` lista e `DELETE /credentials/{id}` revoga
- Para integração multi-escola, prefira credenciais por escola criadas com
  `scripts/create_credential.py --school-id <uuid> --scopes ...`; nunca
  reutilize a chave mestra no backend do Íris
- `POST /people` — cria pessoa (menores bloqueados por padrão)
- `GET /people` — lista pessoas e contagem de templates no motor atual
- `PATCH /people/{id}` — atualiza nome, turma, matrícula ou status ativo
- `POST /people/{id}/faces` — 1–5 JPEG/PNG até 8 MiB (`begin=true` inicia
  staging atômico; `finalize=true` substitui após 3 fotos aprovadas)
- `POST /people/{id}/faces/cancel` — limpa staging pendente preservando o
  cadastro anterior válido
- `POST /people/{id}/consent` — registra protocolo do termo de consentimento
  assinado (responsável legal para `child`/`teen`, ou titular adulto)
- `POST /people/{id}/consent/revoke` — revoga consentimento, apaga vetores
  biométricos e preserva o cadastro para alternativa sem biometria
- `DELETE /people/{id}` — remove pessoa, templates, pendentes e presenças, e
  desvincula eventos antigos
- `POST /recognize` — 3–5 quadros JPEG/PNG; ignora até quadros ruins abaixo do
  limite (`MIN_VALID_FRAMES`), mas **falha imediatamente** se anti-spoof
  reprovar qualquer quadro com rosto válido
- `GET /attendance?day=YYYY-MM-DD&class_name=...` — consulta presenças
- `GET /attendance/export?day=YYYY-MM-DD&class_name=...` — exporta CSV com
  escape contra formula injection

## Configuração atual (`.env.example`)

| Variável | Uso | Valor padrão |
| --- | --- | --- |
| `DATABASE_URL` | URL do banco (`postgresql+psycopg://...?...sslmode=require` em nuvem; SQLite no fallback local) | `sqlite:///./data/attendance.db` |
| `DATABASE_POOL_PRE_PING` | Valida conexões ociosas antes do uso no PostgreSQL | `true` |
| `DATABASE_POOL_RECYCLE_SECONDS` | Tempo máximo de vida de conexões no pool | `1800` |
| `DATABASE_CONNECT_TIMEOUT_SECONDS` | Timeout de conexão ao PostgreSQL (segundos) | `10` |
| `WEIGHTS_DIR` | Diretório dos pesos ONNX (YuNet, SFace/AuraFace e MiniFASNet) | `./data/weights` |
| `FACE_MODEL` | Embedding (`SFace` ou `AuraFace`) | `SFace` |
| `REQUIRE_ANTI_SPOOFING` | Exige MiniFASNet ONNX na bbox do YuNet | `true` |
| `ANTI_SPOOF_MIN_SCORE` | Score mínimo real do MiniFASNet | `0.50` provisório |
| `MATCH_AGGREGATION` | Agregação (`prototype`, `max`, `topk_mean`) | `prototype` |
| `THRESHOLD_SFACE_ADULT` | Distância cosseno máxima SFace (adulto) | `0.50` provisório |
| `MATCH_MARGIN_SFACE` | Margem mínima entre dois cadastros (SFace) | `0.02` provisório |
| `THRESHOLD_AURAFACE_ADULT` | Distância cosseno máxima AuraFace (adulto) | `0.55` exploratório |
| `MATCH_MARGIN_AURAFACE` | Margem mínima AuraFace | `0.02` exploratório |
| `ENROLLMENT_MAX_INTRA_DISTANCE_SFACE` | Consistência cosseno no cadastro (SFace) | `0.55` |
| `ENROLLMENT_MAX_INTRA_DISTANCE_AURAFACE` | Consistência cosseno no cadastro (AuraFace) | `0.60` |
| `MIN_VALID_FRAMES` | Mínimo de quadros válidos em `/recognize` | `3` |
| `ENROLLMENT_MIN_TEMPLATES` | Quantidade obrigatória de fotos no cadastro | `5` |
| `MIN_FACE_SIZE` | Menor lado mínimo da bbox (px) | `80` |
| `ALLOW_BACKGROUND_FACES` | Permite rosto dominante ignorando fundo distante | `false` (estrito) |
| `ADAPTIVE_ILLUMINATION` | Normalização adaptativa LAB (`auto` ou `off`) | `auto` |
| `ENABLE_FLIP_TTA` | Test-Time Augmentation com espelho horizontal | `true` |
| `MULTI_FRAME_FUSION` | Fusão multi-quadro (`hybrid`, `weighted_embedding`, `vote`) | `hybrid` |
| `ORT_INTRA_OP_THREADS` | Threads ONNX Runtime em CPU | `4` |
| `ALLOW_NON_ADULT_BIOMETRICS` | Cadastro biométrico de menores | `false` |

> Se já existir um `.env` local criado antes desta atualização, revise
> especialmente `MATCH_AGGREGATION=prototype`, `ORT_INTRA_OP_THREADS=4` e
> `WEIGHTS_DIR=./data/weights`. As variáveis legadas `DEEPFACE_HOME`,
> `DETECTOR_BACKEND`, `THRESHOLD_ADULT/TEEN/CHILD` e `MATCH_MARGIN` foram
> removidas; os pesos devem estar em `WEIGHTS_DIR` (ou execute
> `scripts/download_models.py` novamente). Em deploy na nuvem, provisione os
> pesos no build/start ou em disco persistente antes de iniciar a API.

## Avaliação do motor

```bash
.venv/bin/python -m pip install -r requirements-eval.txt
.venv/bin/python scripts/download_lfw.py
REQUIRE_ANTI_SPOOFING=false .venv/bin/python scripts/evaluate.py data/lfw-evaluation \
  --max-known-identities 0 --max-unknown-images 0 --allow-background-faces \
  --output data/benchmark-sface-full-prototype.json
```

Para auto-calibração por câmera/unidade escolar (CLI standalone, sem front-end,
somente adultos voluntários autorizados):

```bash
.venv/bin/python scripts/calibrate_camera.py data/meu-teste-camera \
  --models SFace,AuraFace --output data/camera-calibration-report.json
```

O script mantém `MiniFASNet` ligado por padrão, processa imagens apenas em
memória, compara `SFace` e `AuraFace`, sugere um limiar conservador e aponta
ajustes físicos de luz/distância/blur. Veja os números medidos e limites em
[benchmark-lfw.md](benchmark-lfw.md) e a auditoria de licenças em
[modelos.md](modelos.md).

## Proteção de dados e uso escolar

- Imagens de entrada existem apenas em memória; embeddings são cifrados com
  Fernet no banco configurado (PostgreSQL em nuvem com TLS ou SQLite local com
  `PRAGMA foreign_keys=ON`).
- A LGPD (art. 14) exige observar o melhor interesse de crianças e
  adolescentes; a ANPD já apontou tratamento excessivo em frequência escolar
  biométrica sem necessidade comprovada e alternativa menos invasiva. Consulte
  a [LGPD](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm)
  e o [balanço oficial da ANPD](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/outros-documentos-e-publicacoes-institucionais/balanco-anpd-6-anos.pdf/@@display-file/file#page=40).
- Além disso, crescimento facial em crianças/adolescentes exige recadastro
  periódico (ex.: semestral ou anual) para manter baixa rejeição.
