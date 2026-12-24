# Guia jurídico, LGPD e conformidade escolar

> [!CAUTION]
> **Aviso importante:** este documento é um **mapeamento técnico-regulatório**
> de apoio à equipe do projeto. Ele **não substitui parecer jurídico formal**
> da procuradoria/advocacia da escola ou da mantenedora, nem a aprovação do
> Encarregado pelo Tratamento de Dados Pessoais (**DPO**). Não ative
> `ALLOW_NON_ADULT_BIOMETRICS=true` em ambiente escolar real sem aprovação
> jurídica por escrito e sem concluir o checklist abaixo.

**Atualizado:** 22/12/2026

---

## 1. Marco legal aplicável no Brasil

| Norma / Precedente | Ponto-chave para este projeto | Impacto prático |
| --- | --- | --- |
| **LGPD — Lei nº 13.709/2018, art. 5º, II** | Dado biométrico vinculado a pessoa natural é **dado pessoal sensível**. | Regras muito mais rígidas que dados cadastrais comuns (ex.: nome/turma). |
| **LGPD, art. 6º** | Princípios: **finalidade**, **adequação**, **necessidade** (minimização), **transparência**, **segurança**, **prevenção**, **não discriminação** e **responsabilização**. | Coletar apenas embeddings cifrados em memória/banco local (nunca fotos brutas) e provar por que é necessário. |
| **LGPD, art. 8º** | Consentimento deve ser livre, informado, inequívoco, por escrito ou outro meio que demonstre a manifestação, **em cláusula destacada**, para finalidade determinada e **revogável a qualquer momento**. | Proibido embutir autorização biométrica dentro do contrato geral de matrícula ou usar consentimento genérico. |
| **LGPD, art. 11** | Hipóteses legais para dados sensíveis (ex.: consentimento específico e destacado, ou hipóteses restritas sem consentimento). | Exige base legal clara, documentada e auditável antes da coleta. |
| **LGPD, art. 14** | Dados de **crianças e adolescentes** devem ser tratados sempre em seu **melhor interesse**. Para crianças (`< 12 anos`), exige **consentimento específico e em destaque** de pelo menos um dos pais ou responsável legal (§ 1º) e esforços razoáveis para verificar quem consentiu (§ 5º). | O sistema registra referência do termo, nome do responsável, vínculo e método de verificação antes de aceitar fotos biométricas de menores. |
| **ECA — Lei nº 8.069/1990, art. 2º e art. 17** | **Criança:** até 12 anos incompletos (`0–11`). **Adolescente:** `12–17` anos. Preservação da imagem, identidade, autonomia e dignidade. | Classificação etária (`child`, `teen`, `adult`) alinhada ao ECA; respeito à autonomia progressiva do adolescente (assentimento). |
| **Enunciado CD/ANPD nº 1/2023** | Tratamento de menores pode usar bases do art. 7º ou art. 11, **desde que prevaleça o melhor interesse**, avaliado no caso concreto. | Mesmo que a escola alegue outra base legal, precisa documentar o teste de melhor interesse e proporcionalidade. |
| **ECA Digital — Lei nº 15.211/2025** *(vigente desde 17/03/2026)* | Reforça proteção de crianças e adolescentes em ambientes digitais; **ANPD** cobra cautela redobrada com biometria facial, vedando armazenamento permanente de imagens brutas e exigindo minimização e alternativas acessíveis. | Alinhado à arquitetura atual (imagens descartadas em memória), mas exige avaliação jurídica contínua e jurisprudência atualizada (ex.: STF ADI 7999 no debate sobre aferição etária). |
| **Precedente ANPD — SEED/PR (Nota Técnica nº 4/2026 e PAS em dez/2026)** | A ANPD suspendeu preventivamente (ago/2026) e instaurou Processo Administrativo Sancionador (dez/2026) contra rede estadual por uso massivo de biometria facial para frequência escolar, apontando **tratamento excessivo diante de alternativas menos invasivas** e falhas de governança/segurança. | **Ponto de maior risco do projeto:** a escola **não pode** tornar a biometria obrigatória nem substituir alternativas menos invasivas sem demonstrar necessidade, proporcionalidade e **opção oficial não biométrica** (ex.: chamada, QR/crachá, PIN, secretaria) sem prejuízo ao estudante. |
| **LGPD, arts. 15, 16 e 18** | Término do tratamento, eliminação após fim da finalidade/vínculo e direitos do titular (acesso, correção, **revogação** e **eliminação**). | Botão/rota de **revogação imediata** apaga templates biométricos e preserva o cadastro para presença não biométrica. |
| **LGPD, arts. 37, 38, 41, 46 e 48** | **ROPA** (registro das operações), **RIPD** (relatório de impacto), **DPO** (encarregado), segurança técnica/administrativa e **comunicação de incidentes** à ANPD e aos titulares em prazo razoável. | Exigidos na governança da escola antes do piloto. |
| **LGPD, art. 52 (Res. CD/ANPD nº 4/2023)** | Sanções administrativas: advertência, bloqueio/eliminação de dados, suspensão do banco e multa de até **2% do faturamento** (limitada a **R$ 50 milhões por infração**), além de responsabilidade civil/dano moral coletivo em ações do Ministério Público. | Justifica bloquear o cadastro de menores por padrão até que toda a documentação esteja assinada. |

---

## 2. Regras por faixa etária (ECA + LGPD)

| Grupo no sistema | Idade (ECA) | Quem assina | Cuidados extras no sistema |
| --- | --- | --- | --- |
| `child` | **0 a 11 anos** (`< 12`) | **Pelo menos 1 dos pais ou responsável legal** (consentimento específico e em destaque — art. 14, § 1º). | Verificação da identidade/vínculo do responsável (§ 5º); recadastro periódico recomendado (crescimento facial altera o vetor); alternativa não biométrica obrigatória. |
| `teen` | **12 a 17 anos** | **Responsável legal** (prática recomendada para biometria/dado sensível) **+** **termo de ciência e assentimento do próprio adolescente** em linguagem simples. | Embora a doutrina discuta autonomia progressiva do adolescente, para **biometria facial em escola** recomenda-se exigir autorização do responsável legal para máxima segurança jurídica. |
| `adult` | **18 anos ou mais** | **Próprio titular** (estudante maior de idade, servidor ou voluntário). | Consentimento específico/destacado (ou base legal aplicável) + opção não biométrica + revogação facilitada. |

> [!WARNING]
> **Gêmeos idênticos, erro de leitura e não discriminação:** o sistema não é
> confiável para distinguir gêmeos monozigóticos e pode rejeitar leituras em
> luz ruim ou mudança facial. Nenhum estudante pode sofrer **penalidade,
> falta indevida, constrangimento ou exposição** por falha do reconhecimento
> facial. O fluxo alternativo (sem biometria) deve ser igualitário e imediato.

---

## 3. O que precisa ser elaborado e assinado **antes** de ligar em uma escola

### A. Pela escola / mantenedora (Controladora)
1. **Aprovação formal da direção + parecer jurídico** confirmando: finalidade única (registro de presença), teste de **necessidade e proporcionalidade** (por que a alternativa comum não basta sozinha), e **caráter opcional/alternativo** (sem sanção para quem recusar biometria).
2. **Designação formal do DPO / Encarregado de Dados** (LGPD, art. 41) com nome e canal de contato divulgados publicamente no site/mural da escola.
3. **ROPA — Registro das Operações de Tratamento** (art. 37) descrevendo finalidade, categorias de dados, base legal, fluxo local, prazo de retenção e descarte.
4. **RIPD — Relatório de Impacto à Proteção de Dados Pessoais** (art. 38) — **altamente recomendado/indispensável** por envolver dados biométricos sensíveis de crianças e adolescentes (alto risco). Deve cobrir:
   - tipos de dados coletados (embedding cifrado, metadados mínimos; fotos brutas descartadas em memória);
   - metodologia de coleta, segurança (Fernet, controle de acesso, HTTPS, backup cifrado, log sem imagem);
   - riscos (falso positivo, falso negativo, viés, vazamento de chave/banco, constrangimento, uso fora da finalidade) e mitigações.
5. **Política de Retenção e Descarte** (ex.: eliminação automática dos templates biométricos ao fim do ano letivo/transferência/conclusão do curso ou em até X dias após revogação).
6. **Plano de Resposta a Incidentes de Segurança** (art. 48) com responsáveis, contenção, revogação/rotação da chave Fernet e fluxo de notificação à ANPD e aos responsáveis.
7. **Política de Recadastro Periódico e Alternativa Não Biométrica** (chamada, crachá/QR, PIN ou secretaria — inclusive para gêmeos idênticos e casos de recusa).
8. **Registro de Aviso de Privacidade visível no quiosque/entrada** (cartaz/display informando o que acontece, que é opcional, quem controla e contato do DPO).
9. **Auditoria de licenças e proveniência dos pesos de IA** ([modelos.md](modelos.md)) antes de uso comercial/distribuição em larga escala.

### B. Pelos pais / responsáveis legais (para `child` e `teen`)
1. **Termo de Consentimento Específico e em Destaque** — **separado** do contrato de matrícula, assinado por pelo menos um dos pais/responsável legal.
2. **Verificação razoável do responsável** (art. 14, § 5º):
   - assinatura presencial conferida na secretaria, **ou**
   - assinatura digital qualificada/avançada (ex.: Gov.br prata/ouro, ICP-Brasil), **ou**
   - portal autenticado dos responsáveis com vínculo de matrícula previamente validado.
3. **No sistema:** guardar **apenas os metadados mínimos** do termo (`nome do responsável`, `vínculo`, `método de verificação`, `número/protocolo do documento`, `versão do termo` e `data/hora`). **Não** salvar foto do RG/CPF nem do rosto dentro do banco biométrico.

### C. Pelo adolescente (`12–17 anos`)
1. **Termo de Ciência e Assentimento do Adolescente** em linguagem clara e acessível (além da assinatura do responsável legal).

### D. Por adultos (`18+`, estudantes maiores, professores, voluntários)
1. **Termo de Consentimento Específico e em Destaque** (individual, opcional e revogável).

### E. Entre a empresa/desenvolvedora e a escola (se o software for fornecido a terceiros)
1. **Contrato de Prestação de Serviços + Aditivo de Proteção de Dados (DPA — Controlador × Operador)** definindo:
   - a **escola** como **Controladora** e o fornecedor (se acessar/hospedar/suportar dados) como **Operador** (LGPD, art. 39);
   - proibição expressa de usar dados/rostos dos alunos para treinar modelos, publicidade ou qualquer outra finalidade;
   - obrigação de segurança, confidencialidade, auxílio em incidentes/requisições de titulares e **eliminação integral dos dados ao término do contrato**;
   - regras sobre suboperadores e vedação de transferência internacional sem base legal;
   - **aviso claro sobre limites de assertividade** (não prometer >96% nem distinção de gêmeos idênticos sem validação independente na escola).

### F. O que **não** precisa armazenar no software
- Fotos originais ou recortes dos rostos dos estudantes (o sistema já processa apenas em memória).
- Cópias de RG/CPF/certidão dentro do banco de dados (mantenha o documento assinado no arquivo físico/GED seguro da secretaria e grave no software **apenas o número de protocolo/referência**).

---

## 4. Modelos prontos para revisão jurídica (adaptar e validar com advogado/DPO)

### Modelo 1 — Termo de Consentimento Específico e em Destaque (Pais / Responsável Legal — Crianças e Adolescentes)

```text
TERMO DE CONSENTIMENTO ESPECÍFICO E EM DESTAQUE
TRATAMENTO DE DADOS BIOMÉTRICOS FACIAIS PARA REGISTRO DE FREQUÊNCIA ESCOLAR

(DOCUMENTO AUTÔNOMO E OPCIONAL — NÃO INTEGRA NEM CONDICIONA A MATRÍCULA)

1. IDENTIFICAÇÃO DA CONTROLADORA
Instituição de Ensino: [NOME COMPLETO DA ESCOLA / MANTENEDORA]
CNPJ: [CNPJ]
Encarregado de Dados (DPO): [NOME] | Contato: [E-MAIL / TELEFONE]

2. DADOS DO(A) ESTUDANTE E DO(A) RESPONSÁVEL
Nome do(a) estudante: [NOME] | Matrícula: [MATRÍCULA] | Turma: [TURMA]
Faixa etária: ( ) Criança (< 12 anos)   ( ) Adolescente (12 a 17 anos)
Nome do(a) responsável legal: [NOME] | Vínculo: ( ) Pai  ( ) Mãe  ( ) Tutor(a)/Responsável Legal

3. FINALIDADE ÚNICA E FORMA DE FUNCIONAMENTO
Autorizo, de forma livre, específica e informada, o tratamento do dado biométrico facial
do(a) estudante EXCLUSIVAMENTE para registro automático de presença escolar na entrada.
- As imagens capturadas pela câmera são processadas APENAS EM MEMÓRIA e descartadas
  imediatamente após a leitura (nenhuma foto de rosto é armazenada).
- São armazenados apenas vetores matemáticos cifrados (embeddings), vinculados à matrícula
  e à data de presença, exclusivamente em servidor local da escola (sem envio à nuvem ou
  a terceiros externos para reconhecimento).
- Não haverá compartilhamento comercial, publicidade, monitoramento comportamental ou
  treinamento de inteligência artificial com os dados do(a) estudante.

4. CARÁTER OPCIONAL E ALTERNATIVA SEM BIOMETRIA
A adesão ao reconhecimento facial é TOTALMENTE OPCIONAL. A recusa ou ausência de
autorização NÃO causa nenhum prejuízo acadêmico, disciplinar ou de acesso. Caso não
autorize (ou em caso de falha de leitura / gêmeos idênticos), a presença será registrada
por alternativa sem biometria: [CHAMADA / CRACHÁ / QR CODE / SECRETARIA].

5. PRAZO DE RETENÇÃO E ELIMINAÇÃO
Os vetores biométricos cifrados serão mantidos apenas enquanto durar o vínculo do(a)
estudante e esta autorização, sendo eliminados ao término do ano letivo (ou mediante
renovação anual), transferência, desligamento ou revogação.

6. DIREITOS E REVOGAÇÃO A QUALQUER MOMENTO
O(a) responsável pode solicitar acesso, correção, informações e REVOGAR este consentimento
a qualquer momento, sem ônus, pelo canal do DPO ou diretamente na secretaria, com exclusão
imediata dos vetores biométricos do sistema.

7. MANIFESTAÇÃO DESTACADA
[ ] SIM, AUTORIZO especificamente o uso de biometria facial nos termos acima.
[ ] NÃO AUTORIZO o uso de biometria facial (manter registro sem biometria).

Local e data: _________________________, ____/____/20____.

Assinatura do(a) responsável legal: _______________________________________
Método de verificação (uso interno da secretaria):
( ) Presencial  ( ) Gov.br  ( ) ICP-Brasil  ( ) Portal autenticado
Protocolo / Referência interna: ___________________  Versão do termo: v1.0
```

### Modelo 2 — Termo de Ciência e Assentimento do Adolescente (12 a 17 anos)

```text
TERMO DE CIÊNCIA E ASSENTIMENTO (ADOLESCENTE — 12 A 17 ANOS)

Oi, [NOME]. A escola oferece um jeito opcional de marcar sua presença usando a câmera
na entrada. Antes de decidir, saiba:
1. A câmera NÃO salva fotos suas; ela só transforma o contorno do seu rosto em códigos
   numéricos protegidos dentro do computador da escola, só para registrar sua presença.
2. Você NÃO é obrigado(a) a usar. Se não quiser, ou se preferir mudar de ideia depois,
   pode marcar presença normalmente por [CHAMADA / CRACHÁ / SECRETARIA], sem problema nenhum.
3. Mesmo que seu responsável autorize, queremos saber sua ciência e você pode pedir para
   parar de usar a qualquer momento na secretaria.

[ ] Estou ciente e concordo em testar/usar o registro facial opcional.
[ ] Prefiro NÃO usar reconhecimento facial (usar alternativa sem biometria).

Local e data: _________________________, ____/____/20____.
Assinatura do(a) adolescente: _______________________________________
```

### Modelo 3 — Termo de Consentimento para Adulto (18+, estudante maior / servidor / voluntário)

```text
TERMO DE CONSENTIMENTO ESPECÍFICO E EM DESTAQUE — TITULAR ADULTO (18+)

Eu, [NOME], matrícula/identificação [ID], autorizo [ESCOLA/MANTENEDORA] (CNPJ [CNPJ],
DPO: [CONTATO]) a tratar meus dados biométricos faciais (vetores matemáticos cifrados,
sem armazenamento de fotos) exclusivamente para registro de presença / validação local,
em ambiente 100% local. Declaro ciência de que a adesão é opcional, que posso usar o
registro sem biometria e que posso revogar este consentimento e solicitar a exclusão
imediata dos meus vetores a qualquer momento.

[ ] SIM, AUTORIZO.    [ ] NÃO AUTORIZO.
Data: ____/____/20____   Assinatura: ___________________________   Protocolo: ________
```

### Modelo 4 — Pedido de Revogação e Exclusão Biométrica

```text
SOLICITAÇÃO DE REVOGAÇÃO DE CONSENTIMENTO E EXCLUSÃO DE BIOMETRIA FACIAL

Solicitante: [NOME] | Vínculo: ( ) Titular ( ) Pai/Mãe/Responsável Legal
Estudante: [NOME] | Matrícula: [MATRÍCULA] | Turma: [TURMA]

Nos termos do art. 8º, § 5º e art. 18 da LGPD, REVOGO o consentimento para uso de
reconhecimento facial e solicito a eliminação imediata dos vetores biométricos do(a)
estudante, mantendo o registro de frequência pela alternativa sem biometria.

Data: ____/____/20____   Assinatura: ___________________________
(Uso interno: executar "Revogar biometria" em /admin e registrar protocolo ________.)
```

### Modelo 5 — Texto curto para cartaz / aviso visível no quiosque

```text
AVISO DE PRIVACIDADE — REGISTRO FACIAL OPCIONAL
Esta câmera processa imagens apenas em memória (não grava fotos nem vídeos) para
registrar presença automaticamente em computador local.
O uso é opcional: se preferir alternativa sem biometria, procure a secretaria.
Controlador: [ESCOLA] | DPO/Contato: [E-MAIL / TELEFONE]
```

---

## 5. O que o software já cumpre vs. o que depende da escola

| Requisito | Status técnico no sistema | Ação restante (escola / jurídico) |
| --- | --- | --- |
| Não salvar fotos/vídeos | **Implementado** (imagens apenas em memória) | Garantir que não haja gravação paralela de DVR/captura de tela |
| Cifragem de embeddings | **Implementado** (Fernet no PostgreSQL/SQLite) | Backup cifrado seguro e rotação da chave |
| Bloqueio de menores por padrão | **Implementado** (`ALLOW_NON_ADULT_BIOMETRICS=false`) | Só alterar para `true` após parecer jurídico, RIPD e termos assinados |
| Trava de consentimento registrado | **Implementado** (menores exigem consentimento válido registrado antes das 5 fotos) | Arquivar o documento assinado na secretaria e informar protocolo no `/admin` |
| Revogação com exclusão biométrica | **Implementado** (`POST /people/{id}/consent/revoke` e botão em `/admin`) | Garantir SLA de atendimento na secretaria/DPO |
| Exclusão total de pessoa | **Implementado** (`DELETE /people/{id}` remove templates, pendentes, presenças e desvincula eventos) | Definir política de retenção ao fim do ano letivo |
| Alternativa sem biometria | **Sinalizado na UI** (aviso no quiosque e flag `non_biometric_fallback`) | Operacionalizar fluxo real (chamada/crachá/QR/secretaria) |
| Autenticação por papéis (RBAC), HTTPS e logs auditáveis | **Pendente para produção** (hoje usa `API_KEY` local única) | Implementar antes de abrir em rede escolar |
| Parecer jurídico, DPO, ROPA, RIPD e DPA | **Documentação base pronta neste arquivo** | Preencher, assinar e aprovar formalmente |
| Proveniência dos pesos de IA | **Mapeada em [modelos.md](modelos.md)** | Validação jurídica antes de uso comercial/larga escala |

---

## 6. Referências oficiais

- [LGPD — Lei nº 13.709/2018 (Planalto)](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm)
- [ECA — Lei nº 8.069/1990 (Planalto)](https://www.planalto.gov.br/ccivil_03/leis/l8069.htm)
- [Enunciado CD/ANPD nº 1/2023 (Melhor interesse de crianças e adolescentes)](https://www.gov.br/anpd/pt-br/assuntos/noticias/anpd-divulga-enunciado-sobre-o-tratamento-de-dados-pessoais-de-criancas-e-adolescentes)
- [Balanço oficial da ANPD — 6 anos (caso de frequência escolar biométrica)](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/outros-documentos-e-publicacoes-institucionais/balanco-anpd-6-anos.pdf/@@display-file/file#page=40)
- [Auditoria de modelos e licenças](modelos.md)
