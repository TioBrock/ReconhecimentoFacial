# Interface e UX

## Referências

- [Carbon Design System: indicadores de estado](https://www.carbondesignsystem.com/building-blocks/core/patterns/status-indicators) recomenda rótulo e estado visual juntos.
- [Carbon: validação e progresso](https://www.carbondesignsystem.com/building-blocks/core/components/progress-indicator/guidelines) orienta progresso explícito e validação perto da ação.
- [U.S. Web Design System: modal](https://designsystem.digital.gov/components/modal/) recomenda evitar modais para mensagens que podem aparecer no contexto.
- [Face Attendance Kiosk, GitHub](https://github.com/Deviskalo/Facial-Attendance-System) serviu como referência de organização entre quiosque e administração; nenhum código ou ativo visual foi copiado.

## Arquitetura implementada (100% local, sem CDNs ou ativos externos)

### Quiosque de entrada — `/` (`app/web/index.html`)

- Tela cheia dedicada da câmera (`requestFullscreen` no container do vídeo) com
  **linha de grade** (terços, eixo central e linha dos olhos, com botão ligar/desligar),
  **indicador ao vivo de luz** (`Luz ideal`, `Luz baixa`, `Pouca luz`, `Contraluz`,
  `Luz forte`, `Luz estourada`), **setas direcionais** e **banner de instruções/resultado**
  flutuando dentro da mesma tela da câmera (mais atalho de teclado `F` e `Esc`).
- A `API_KEY` fica apenas em memória da aba (acessível pelo botão discreto
  **Acesso**, via `<dialog>` nativo) e nunca é salva em `localStorage`.
- Captura HD (`1280×720` ideal, fallback automático para `640×480`), prévia
  espelhada (`scaleX(-1)`) e contorno oval com estados por cor, ícone e texto:
  `Aguardando pessoa`, `Lendo rosto… (1/5 a 5/5)`, `Presença registrada`,
  `Ajustando leitura` (com dica acionável vinda de `rejection_reasons`),
  `Verificação de vivacidade falhou` e `Cadastros precisam de atualização`.
- Pré-checagem leve local (API nativa `FaceDetector` quando suportada pelo
  navegador, ou detecção simples de variação de quadro com heartbeat periódico)
  para evitar spam de `/recognize` diante de câmera vazia.
- **Cooldown de 8 s** após leitura `recognized` e recuperação automática em
  caso de HTTP `409` (não congela o loop).
- Toggle opcional de aviso sonoro via Web Audio API (desligado por padrão),
  suporte a `prefers-reduced-motion`, `aria-live="polite"` e aviso visível de
  alternativa **sem biometria** ("Precisa de ajuda? Procure a secretaria"). Não
  há botão de confirmação manual.

### Painel administrativo — `/admin` (`app/web/admin.html`)

- **Presenças:** filtro por data, turma e busca por nome; contagem total;
  paginação (25 por página, sem limite artificial de 12 itens) e exportação CSV
  protegida por `X-API-Key` com escape contra formula injection.
- **Pessoas:** lista completa com status de motor (`Atualizado (X)` vs.
  `Recapturar (X/3)`), busca por nome/matrícula/turma, edição inline (`PATCH`),
  ativação/desativação, atalho direto para recaptura e exclusão de qualquer
  cadastro com confirmação.
- **Cadastro / Recaptura guiado:** prévia ao vivo em câmera espelhada com setas
  coerentes com o espelho (`1. Frente`, `2. ← Esq.`, `3. Dir. →`, `4. Leve sorriso`,
  `5. Frente — variação de luz/óculos`), **tela cheia dedicada da câmera** com
  **linha de grade**, indicador de luz ao vivo, botão de captura/refazer e feedback
  **dentro da própria tela**, **contagem regressiva `3… 2… 1…`** (respeitando
  `prefers-reduced-motion`), atalho `Espaço`/`Enter` para capturar, miniaturas em
  memória apenas durante a sequência e troca atômica de templates.
- **Diagnóstico:** exibe `/health` (`engine`, `model_version`, `anti-spoof`,
  `matching_aggregation`, `threshold_adult`, `match_margin`, `min_valid_frames`,
  `min_face_size`, `allow_background_faces`) sem expor segredos, além do aviso
  sobre LGPD, recadastro periódico e auditoria de licenças.

## Limites

- O ciclo envia 5 quadros e exige ao menos `MIN_VALID_FRAMES` (padrão 3) válidos
  com maioria concordando; falha de anti-spoof reprova imediatamente.
- A qualidade exibida no cadastro mede nitidez/detecção da imagem, não uma
  porcentagem de certeza de identidade.
- O sucesso visual indica que a regra configurada aceitou a leitura; não
  representa garantia de precisão escolar acima de 96%.
