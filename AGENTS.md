# Guia de implementação

Referência para manutenção. O projeto está em fase local e não está aprovado
para marcar presença escolar: o benchmark local não atingiu a meta de 96%, não
mede a câmera final e não inclui um conjunto autorizado da população real.

## Ambiente e inicialização

- Fedora 44, CPython 3.14.11, CPU.
- FastAPI, SQLAlchemy e PostgreSQL (nuvem/produção) com SQLite como fallback local/testes.
- Driver PostgreSQL `psycopg` 3 (`psycopg[binary]`).
- OpenCV SFace + YuNet para embedding, detecção e alinhamento facial.
- MiniFASNetV2/V1SE via ONNX Runtime para anti-spoof (sem DeepFace/Dlib/CMake).
- OpenCV contrib headless 5.1.0.95 e ONNX Runtime 1.32.0.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/init_secret.py
.venv/bin/python scripts/download_models.py
.venv/bin/uvicorn app.main:app --reload
```

`data/`, `.env`, embeddings, pesos e relatórios são locais e ignorados pelo
Git. Nunca copie segredos para logs, documentação ou respostas. Faça backup
protegido da chave Fernet; perdê-la torna os embeddings cifrados ilegíveis.
Em produção, `DATABASE_URL` aponta para PostgreSQL gerenciado com TLS; o motor
cria/migra o schema no startup. Para migrar dados do SQLite legado use
`scripts/migrate_sqlite_to_postgres.py` mantendo a mesma chave Fernet no destino.

## Regras de privacidade e reconhecimento

1. Imagens de entrada existem apenas em memória. Não gravar imagens em disco,
   logs, cache, eventos ou mensagens de erro.
2. O banco guarda embeddings cifrados e metadados mínimos.
3. Cadastro biométrico de menores é bloqueado por padrão
   (`ALLOW_NON_ADULT_BIOMETRICS=false`). Quando habilitado após aprovação
   jurídica/LGPD, exige consentimento específico e válido do responsável legal
   registrado via `POST /people/{id}/consent`. Veja
   [docs/juridico-lgpd-escolas.md](docs/juridico-lgpd-escolas.md).
4. Captura precisa conter exatamente um rosto no cadastro, com tamanho, brilho e
   nitidez adequados. No reconhecimento, `ALLOW_BACKGROUND_FACES=true` permite
   ignorar rostos distantes ao fundo mantendo rejeição de dois rostos próximos.
5. Com `REQUIRE_ANTI_SPOOFING=true`, falha de FasNet reprova a captura; não
   desligar silenciosamente o anti-spoof.
6. A distância facial não é porcentagem de certeza nem uma taxa de precisão.
7. Só `recognized` grava presença. `unknown` não grava e a interface pede nova
   leitura; não há decisão de operador.
8. A constraint SQL garante no máximo uma presença por pessoa e data.
9. Imagens não são enviadas a serviço externo. A inferência é local.
10. Exclusão de pessoa remove templates e presenças e desvincula eventos
    antigos.
11. Eventos desconhecidos repetidos são limitados por dispositivo para não
    inflar o banco com o loop contínuo.

## Organização

- `app/api/`: rotas e validação HTTP.
- `app/engine/`: detecção, qualidade, anti-spoof e embedding.
- `app/matching/`: distância, limiares e consenso entre quadros.
- `app/storage/`: SQLAlchemy, engine PostgreSQL/SQLite, migrações e cifragem Fernet.
- `app/web/`: captura no navegador e feedback de estado.
- `scripts/`: download de pesos, preparação LFW, avaliação, credenciais e migração SQLite → PostgreSQL.
- `docs/`: operação, modelos, UX e medições.
- `data/`: SQLite de fallback local, pesos e conjuntos de avaliação; nunca versionar.
- `DATABASE_URL`: PostgreSQL em nuvem (variável de ambiente/segredo; nunca versionar o valor real).

## API

Rotas administrativas exigem `X-API-Key` igual a `API_KEY` no `.env`.

- `GET /health`
- `POST /people` — cria pessoa; menores bloqueados por padrão
- `GET /people` — inclui quantidade de templates no motor atual
- `POST /people/{id}/faces` — 1–5 JPEG/PNG até 8 MiB; atualização gradual
  usa `begin=true` e finaliza com `finalize=true` após três fotos aprovadas
- `POST /people/{id}/faces/cancel` — cancela atualização e desativa cadastro
- `DELETE /people/{id}` — remove pessoa, templates e presenças
- `POST /recognize` — envia 3–5 quadros JPEG/PNG e registra presença apenas
  após reconhecimento consistente
- `GET /attendance?day=YYYY-MM-DD&class_name=...`

A interface está em `/`, a documentação HTTP em `/docs`. A câmera exige
localhost ou HTTPS. O ciclo contínuo espera uma resposta antes de começar o
próximo. Durante cadastro, a leitura de reconhecimento pausa sem travar o
navegador.

## Engine e regras de matching

O padrão é `FACE_MODEL=SFace`, engine `opencv-sface-yunet`, versão
`SFace-YuNet-2026may`. YuNet fornece detecção e landmarks; SFace alinha a face,
gera embedding normalizado e compara por distância de cosseno. Com anti-spoof
ligado, a captura também passa pelo MiniFASNet ONNX diretamente na bbox do
YuNet. Um lock serializa inferência porque detector e sessões de modelo são
compartilhados entre threads.

Cada quadro é classificado contra o template mais próximo da mesma versão do
engine. Para reconhecer, a identidade precisa passar o limiar e a margem; a
maioria dos quadros deve concordar. Caso falhe qualquer regra, o resultado é
`unknown` e não gera presença. Distâncias não são uma escala de probabilidade.

Valores provisórios no `.env.example`:

| Engine | Adulto | Adolescente | Criança |
| --- | ---: | ---: | ---: |
| `SFace` | 0.50 (`THRESHOLD_SFACE_ADULT`) | 0.48 (`THRESHOLD_SFACE_TEEN`) | 0.45 (`THRESHOLD_SFACE_CHILD`) |
| `AuraFace` | 0.55 (`THRESHOLD_AURAFACE_ADULT`) | 0.52 (`THRESHOLD_AURAFACE_TEEN`) | 0.48 (`THRESHOLD_AURAFACE_CHILD`) |

Margens iniciais: `MATCH_MARGIN_SFACE=0.02` e `MATCH_MARGIN_AURAFACE=0.02`.
Esses limites ainda não foram calibrados por idade, população, câmera nem
condições escolares. Não afirmar precisão superior a 96%. No LFW (20
identidades, `bg=true`, `prototype`, cosseno `0.50`), `SFace-YuNet` obteve
186/225 (82,7%) ponta a ponta, 100% Rank-1 nos quadros válidos e 0/85
desconhecidas aceitas, com FasNet desligado para a comparação estática. Veja
[docs/benchmark-lfw.md](docs/benchmark-lfw.md).

Ao mudar engine ou versão, não comparar embeddings antigos. A UI permite
selecionar pessoas existentes e recapturar três fotos; a alteração substitui
apenas os templates do engine atual. Não duplicar cadastro para migrar modelo.

## Dados de avaliação

LFW e conjuntos próprios ficam em `data/`, separados do banco operacional. O
download LFW valida hash e reserva identidades inteiras para desconhecidos.
Para avaliação local:

```bash
.venv/bin/python -m pip install -r requirements-eval.txt
.venv/bin/python scripts/download_lfw.py
REQUIRE_ANTI_SPOOFING=false .venv/bin/python scripts/evaluate.py data/lfw-evaluation
```

O avaliador usa por padrão 20 identidades conhecidas, três templates por
pessoa, até 100 desconhecidas e uma imagem por identidade desconhecida. A
semente padrão é 42. O relatório inclui falsas aceitações, aceites errados,
rejeições e latências; mantê-lo fora do Git. FasNet fica desligado somente para
comparar embeddings em retratos públicos, não para uso da API.

Use apenas imagens autorizadas de adultos em conjuntos próprios. Métricas do
mesmo split usado para escolher um limiar são exploratórias, não validação
independente. Avaliação de campo exige sessões diferentes, câmera final,
amostra adequada, teste anti-spoof e alternativa sem biometria.

## Modelos, licenças e mudança de dependências

Hashes/origens e notas de licença estão em [docs/modelos.md](docs/modelos.md).
Não baixar pesos dentro de requisições. Provisionar com
`scripts/download_models.py` em `WEIGHTS_DIR` (padrão `data/weights/`) e
verificar `/health`. Revisar licença de cada arquivo de peso antes de
distribuição ou produção. Confirmar APIs no pacote instalado e atualizar pinos
em `requirements.txt`/`requirements-dev.txt` ao mudar dependências.
