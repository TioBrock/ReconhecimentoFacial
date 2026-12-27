# Relatório geral do sistema

**Atualizado:** 22/12/2026  
**Estado geral:** protótipo local evoluído (engine OpenCV/ONNX com YuNet único, quiosque e painel administrativo separados); ainda **não** aprovado para implantação escolar real.

## 1. Resumo executivo

O projeto concluiu a reestruturação técnica para eliminar o gargalo de dupla
detecção do fluxo legado, melhorar o matching open-set (`prototype` com
similaridade de cosseno vetorizada e cache em memória), tornar o cadastro
atômico com checagem intra-identidade e separar completamente a experiência de
entrada (`/`) da administração (`/admin`).

No benchmark público LFW **ampliado (336 identidades conhecidas, 4.064
consultas, 85 identidades desconhecidas)** com `SFace-YuNet-2026may`,
`allow_background_faces=true` e `MATCH_AGGREGATION=prototype`:
- **Rank-1 (quadros válidos):** **99,91%** (apenas 3 erros em 3.508 válidas).
- **Aceites corretos (quadros válidos, limiar `0.50`):** **99,20%** (`3.480/3.508`), `1` nome errado, `0/85` desconhecidos aceitos.
- **Aceites corretos (ponta a ponta, incluindo rejeições de fundo/blur/tamanho):** **85,63%** (`3.480/4.064`).
- **`EER` condicional (válidos):** **0,17%**.
- **Latência CPU com `MiniFASNet` direto na bbox do YuNet (ONNX Runtime):** **15,2 ms (p50) / 17,4 ms (p95)** — cerca de **15,4× mais rápido** que o fluxo legado anterior (`234,7 / 267,6 ms`).

Esses resultados **não** equivalem à validação escolar acima de 96%: LFW contém
retratos estáticos, tem apenas `N = 85` identidades desconhecidas e não testa
vivacidade, câmera final nem população real.

## 2. Principais melhorias implementadas nesta revisão

1. **Engine ONNX unificada (`app/engine/face_engine.py`):**
   - YuNet único para detecção, alinhamento, checagem de pose (`yaw`/`roll`) e
     envio da bbox ao MiniFASNet ONNX (`2.7_80x80_MiniFASNetV2.onnx` e
     `4_0_0_80x80_MiniFASNetV1SE.onnx`), com agregação e fail-closed cobertos
     por `tests/test_fasnet.py`.
   - Suporte opcional a `AuraFace-v1` (`glintr100.onnx`, Apache-2.0) com
     alinhamento afim 5 pontos verificado (diferença média absoluta `0.000` vs.
     `cv2.FaceRecognizerSF.alignCrop`). `SFace` permanece padrão por ser ~7,4×
     mais rápido com anti-spoof em CPU (`15,2 ms` vs. `112,0 ms`).
   - `SessionOptions` compartilhada (`ORT_ENABLE_ALL`, `ORT_INTRA_OP_THREADS=4`)
     reduzindo pela metade o custo combinado do `AuraFace + MiniFASNet`.
   - Checagem de clipping/contraluz movida para a região central do rosto e
     executada antes do MiniFASNet/embedding para economizar CPU.
2. **Matching e API (`app/matching/matcher.py`, `app/api/`, `app/storage/`):**
   - Distância de cosseno vetorizada em NumPy, cache LRU em memória invalidado
     a cada alteração e persistência cifrada com Fernet no banco configurado (PostgreSQL em nuvem ou SQLite local com `PRAGMA foreign_keys=ON`).
   - `MATCH_AGGREGATION=prototype` adotado como padrão (reduziu `EER` de `0,30%`
     para `0,17%` e erros de nome errado pela metade no LFW de 336 identidades).
   - Cadastro/recaptura atômico via `pending_face_templates`, consistência
     intra-identidade por distância de cosseno específica por engine,
     `PATCH /people/{id}` e `GET /attendance/export` (CSV escapado contra
     formula injection).
   - `/recognize` tolera quadros individuais ruins abaixo de `MIN_VALID_FRAMES`,
     mas falha imediatamente se anti-spoof reprovar qualquer quadro com rosto.
   - Migrações idempotentes (SQLite e PostgreSQL) ampliam `face_templates.model_version` para
     `VARCHAR(64)` e aplicam o isolamento multi-escola.
3. **UI e UX (`app/web/index.html`, `app/web/admin.html`):**
   - `/` virou quiosque dedicado de alto contraste (HD `1280×720`, pré-checagem
     local contra spam, cooldown de 8 s, recuperação automática de HTTP `409`,
     som opcional via Web Audio API, aviso de alternativa sem biometria e chave
     apenas em memória).
   - `/admin` oferece abas de **Presenças** (filtros, paginação e CSV),
     **Pessoas** (busca, edição, ativação, recaptura e exclusão), **Cadastro /
     Recaptura guiado** (contagem regressiva `3…2…1…`, setas coerentes com
     vídeo espelhado, miniaturas em memória e cancelamento seguro) e
     **Diagnóstico** (`/health` sem segredos + aviso LGPD/licenças).
4. **Licenças open source e testes:**
   - Todos os pacotes de runtime em `requirements.txt` possuem licenças
     permissivas (`MIT`, `BSD-3-Clause`, `Apache-2.0`, `Boost`) e usam wheels
     pré-compilados; DeepFace, Dlib e CMake não fazem parte das dependências.
     Nenhum peso
     `InsightFace`, `AdaFace`, `EdgeFace`, `FaceNet512` ou `InspireFace` é
     usado. Veja [modelos.md](modelos.md).
   - Suite `pytest` cobre matching, cosseno, migrações SQLite/PostgreSQL, cópia SQLite→PostgreSQL, lógica fail-closed
     do MiniFASNet e fluxo de API (menores bloqueados, troca atômica, falha
     intra-identidade, anti-spoof fail-closed, CSV escapado e exclusão em
     cascata).

## 3. O que ainda falta antes de uso real em escola

1. **Validação de campo independente:** testar com adultos voluntários
   autorizados, câmera final, sessões distintas, iluminação real, ataques de
   apresentação (anti-spoof) e amostra estatisticamente adequada de
   desconhecidos (`N ≥ 1.000` para estimar `FAR ≈ 0,1%`).
2. **Revisão jurídica, licenças e LGPD:** validar a cadeia de proveniência dos
   dados de treino dos pesos pré-treinados (`docs/modelos.md`), cumprir art. 14
   da LGPD e oferecer fluxo oficial de presença **sem biometria**.
3. **Política operacional e idade:** definir recadastro periódico para
   adolescentes/crianças devido ao crescimento facial e decidir formalmente se
   `ALLOW_BACKGROUND_FACES=true` será adotado (atualizando a regra 4 do
   `AGENTS.md`).
4. **Produção e integração SIS:** autenticação institucional com perfis (RBAC),
   HTTPS, rotação/backup cifrado da chave Fernet, retenção/auditoria e conector
   idempotente com a API escolar após homologação.
