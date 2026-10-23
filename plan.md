# Plano de evolução da aplicação

**Todos os itens concluídos em 2026-09-27.** Validação: `make test` (175 testes),
`make lint` + `make format` limpos e `make flow-check` verde contra GNU Radio real
(sem hardware).

- [x] 1. Permitir chamadas nomeadas para aquisição de dados
  - `rfstream.ObservationCatalog` (índice `catalog.json`, `sync()`, `spectrum(name)`)
    e `RFClient.observe(name=, directory=, catalog=)`.
- [x] 2. Remove baseline utilizado esta inadequado.
  - [x] Pode aplicar arpls nos dados para remover todos os picos (com parametro `method`)
    → `remove_baseline(method="arpls", lam=...)`, envelope inferior (Baek 2015), sem máscara.
      Default `lam=1e5` calibrado (espectro normalizado pela mediana, ver docstring). É
      envelope, então `power_corrected` carrega pedestal de ~3σ do piso — bom para detectar
      linha, não para fluxo. Medido na aquisição real: baseline sob a linha 1.70× o piso com
      polynomial contra 0.35× com arpls; nenhum baseline resolve o pico de RFI.
  - [x] Pode aceitar um metodo cold que utiliza uma medida nomeada como padrão para fazer
    hor/cold calibration → `remove_baseline(method="cold", cold=..., hot=..., t_cold=..., t_hot=...)`;
    o nome é resolvido por `catalog.spectrum(name)` e o resultado sai em `temperature` (K).
- [x] 3. A observação deve aceitar um processor, `built-in` faz o que esta fazendo correntemente.
  → `RFClient.observe(processor=...)`: `"built-in"` = gravação crua atual; qualquer objeto com
    `process(blocks, *, observation_id, progress)` (o `Spectrometer` já satisfaz).
- [x] 4. gnuradio processor recebe como parametro um flow como python/gnuflow/minicorneta.py
  → `rfstream.processors.gnuradio.GNURadioProcessor(flow=..., output=...)`; não importa GNU Radio.
- [x] 5. Vamos trabalhar no flow para seu funcionamento em background, sem gui, com controle de
  execução a partir da aplicação principal, e salvamento de dados em hdf5 com timestamps e
  frequencias.
  → `python/gnuflow/minicorneta.py` headless (fonte `noise`/`file`/`feeder`, PFB 5 canais),
    HDF5 com `frequency`/`power`/`timestamps`(UTC)/`n_spectra`
    (`rfstream.hdf5.HDF5SpectrumWriter`); dreno determinístico por `wait_processed()`.
    O flow GRC original ficou em `python/gnuflow/minicorneta_grc_gui.py.orig`.

Pendências fora deste plano: campanha de hardware (fase 7 do roadmap) e passband/polarização
para que `temperature` seja fluxo absoluto.

## Acrescentado depois (2026-09-27)

- [x] 6. Deslocar a linha HI para a direita, fugindo da interferência de DC do RTL-SDR
  → o tuner passa a ficar 500 kHz **abaixo** da linha de repouso
    (`CENTER_FREQUENCY = HI_REST_FREQUENCY - LINE_OFFSET`, `LINE_OFFSET = 500e3`),
    no notebook e em `examples/gnuflow_live.py` (`--line-frequency/--line-offset`).
    Medido no produto real de 60 s (`observations/gnuflow_hi_001.h5`, 0 pacotes
    perdidos): o artefato de DC mede 56,7× o piso e varia 0,1% entre linhas (é
    coerente, a integração não o remove), enquanto a região da linha fica em
    0,96× — no piso. Baseline nenhum resolvia isso; a solução é a sintonia.
- [x] 7. Visualizar o produto do modo real: waterfall e espectro médio, o envelope
  como indicação de baseline, e o par calibrado.
  → notebook §10. `hv.config.image_rtol = 0.05` porque o eixo de tempo tem ~3% de
    jitter entre linhas (elas fecham a ~0,993 s, não no relógio redondo).
    A "calibração" é relativa: divide-se cada linha pela resposta suave (envelope
    `arpls` do espectro médio, que rejeita picos) e normaliza-se pelo piso, então
    o eixo fica em × o piso e os fatores viram comparáveis — o tom em +894 kHz
    passa de 289× para 345× e o artefato de DC de 57× para 47× (razão 5,1 → 7,3).
  → defeito corrigido na §9 junto com isto: a figura estava dentro do `else` e o
    Jupyter não exibe expressão final em bloco; precisa de `display()`.
- [x] 8. Baseline melhor, banda útil, RFI e eixos em MHz com a marca do HI.
  → a baseline da §10 deixou de ser o envelope `arpls` e passou a ser a **resposta
    instrumental** (`rfstream.analysis.bandpass.bandpass_response`): mediana móvel
    (janela 401 canais) do espectro com os picos interpolados fora. Medido na
    razão espectro/estimativa (sem os picos): `arpls` mediana 1,266 com IQR 0,429
    contra 0,999 com 0,021 da mediana móvel — envelope inferior é a forma errada
    para uma resposta instrumental, e nenhum `lam` conserta isso.
  → `remove_peaks` (novo módulo `rfstream.analysis.rfi`): canal é pico quando fica
    `threshold` vezes acima do nível local (mediana móvel), teste relativo e
    unilateral que a inclinação da banda não dispara; interpola entre passagens,
    então pico mais largo que meia janela não se esconde. No produto real flagou
    147 de 4096 canais (3,6%): artefato de DC, tom de +894 kHz e 137 canais em 17
    grupos estreitos (o mais forte 14,6× o piso).
  → `bandpass_window` + `bandpass_range`: banda útil = o intervalo em volta do pico
    da resposta que fica acima de 90% da **mediana** dela (e não do máximo: num
    estimado com ruído o máximo para o passeio de imediato). Resultado: 1418,992 a
    1420,909 MHz (1918 kHz, 80% dos canais), linha de repouso dentro.
  → calibração relativa restrita à banda útil: piso em 1,0000 (por linha
    0,985–1,013). Tabela bruto → calibrado: DC 55,5 → 53,9×; linha de repouso
    0,95 → 1,02×; tom 281,6 → 246,7× (razão tom/artefato 5,1 → 4,6). O 7,3 que eu
    tinha documentado antes vinha da inclinação errada do envelope `arpls` e foi
    corrigido no ROADMAP.
  → visualização: `unit="MHz"` em `hv_waterfall`/`hv_spectrum`/`hv_baseline`,
    `hv_frequency_marks(hi=..., band=...)` (linha `maroon` na frequência de
    repouso e banda sombreada) e `hv_bandpass` (espectro + resposta + picos + corte).

## New features
- [x] Limpar repositório, preparando para deploy no github
  → árvore versionada 136 MB → 2,4 MB; histórico ainda carrega os blobs grandes.
- [x] mover dados e notebooks não estruturais para pasta _ARCHIVE
  → `_ARCHIVE/` (gitignored, só o `README.md` versionado) com a duplicata do
    notebook uirapuru, os `Untitled-*`, o notebook com as saídas completas, os
    backups e as páginas do portfólio BINGO-PB.
- [x] Analise de qualidade de código
  → `make typecheck` (mypy, 10 erros corrigidos) e `make coverage` (92 % → 94 %);
    `make check` = lint + typecheck + test.
- Garantir documentação e anotação de tipos compativel com tipos primitivos
  → mypy limpo em 37 arquivos com `python_version = "3.10"`; falta a revisão de
    documentação (item abaixo).
- DOcumentar: README.md, docs/ com padrão de documentação correspondente a Installation, QuickStart, HowTos, API, Coding Structure
- Garantir integração com versão atual de BINGOSDHDF (UTILIZAR A VERSÃO EM DISCO EM 150.165.37.54:/share/lbarosi/SDHDF/ SE O REPOSITÓRIO AINDA NÃO TIVER ATUALIZADO PARA UM COMMIT DE HOJE.)
- [x] Configurar logger struturado
  → `rfstream.logs`: `configure_logging(level, fmt="json")`, `JsonFormatter`
    (um objeto por linha), campos por `extra`; log em `RFClient`, `Recorder`,
    catálogo e escritor HDF5.
- Configurar telemetria
- [x] Garantir mecanismo de crash recovery de uma sessão, e restart automatico se configurado
  → `rfstream.recovery`: `SessionJournal` (atômico), `RestartPolicy`/`retry`,
    `inspect_session` (complete/resume/restart/conflict); `Recorder(resume=True)`
    e `RFClient.observe(journal=, restart=)` continuam a MESMA gravação em vez
    de truncar.
- [x] Garantir boa prática para carregar configurações de caminho customizado, salvar em pasta customizada e nomes de arquivos carregando timestamps, além de práticas seguras para evitar obliteração de dados.
  → `rfstream.config.RuntimeConfig` (arquivo TOML/JSON + env + defaults),
    `destination()` com timestamp UTC e sufixo `-N` para nunca reaproveitar
    caminho; `HDF5SpectrumWriter(overwrite=...)` agora é opt-in.
- [x] É bastante comum que o RTLSDR perca a conexão com o dispositivo controlador, sendo necessário reiniciar a porta USB, este mecanismo será necessário na etapa de crash recovery.
  → `rfstream.usb`: descoberta por VID/PID em sysfs e reset unbind/bind;
    `python -m rfstream.usb --reset --escalate` (ou `make usb-reset ARGS=...`).
    O systemd já reinicia o daemon (`Restart=on-failure`, sem start limit).
- [x] Vamos preparar também um novo backend, também baseado em SDR, um USRP ettus,
controlado via biblioteca pyuhd, com conexão ethernet. Seu controlador deve ser
capaz de detectá-lo e configurá-lo, usando parametros de config e entregando o
consumo dos dados para o streamer. A utilização dos dois backends deve ser
identica, apenas com dispositivos e endereçamentos diferentes. Em um caso, o
controlador deve conectar em um raspberry, no outro caso não é necessária esta
etapa porque o dispositivo estará na mesma LAN.
  → `rfstream.infrastructure.backends.uhd`: `UHDStream` (pyuhd carregado sob
demanda, `complex64` → CU8) e `UHDBackend`; `RFClient("uhd://addr")` usa o mesmo
`configure/start/observe` do caminho RTL-SDR — a diferença é só o backend, porque
não há daemon quando o USRP já está na LAN. Parâmetros `[uhd]` no `RuntimeConfig`
(`args`, `antenna`, `subdev`, `clock_rate`), sobrescrevíveis por query string.
Testado com USRP falso; **falta validar em hardware**.

## Arquitetura (2026-10-23)

- [x] Domínio abstrato com backends implementados por infraestrutura (hexagonal
  fino, sem DDD completo): `rfstream.domain` (contrato `Backend`, modelo de
  observação, política de sessão, erros, defaults) ← `rfstream.infrastructure`
  (`backends/{fake,file,udp,remote,uhd}`, `storage/{recorder,hdf5}`) ← casos de
  uso (`client`, `catalog`, `campaign`, `recovery`). `client.py` 1100 → 799
  linhas. Regra verificada por `tests/test_architecture.py`; os módulos antigos
  continuam como shims de compatibilidade.

