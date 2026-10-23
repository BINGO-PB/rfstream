# AGENTS.md — Contexto, Arquitetura e Decisões de Projeto (rfstream / Minihorn)

> **Documento Canônico de Memória e Diretrizes para Assistentes de IA (Codex, Antigravity, Claude, etc.)**\
> *Última atualização: Outubro de 2026*

---

## 1. Visão Geral e Contexto do Projeto

*   **Projeto:** MiniCorneta (Minihorn) — Radiotelescópio educacional e de testes da colaboração **BINGO Telescope (BINGO-PB)**.
*   **Objetivo Científico:** Observação da linha de 21 cm do hidrogênio neutro interestelar (HI 21 cm, frequência de repouso: `1.420.405.751 Hz`).
*   **Repositório Ativo:** `https://github.com/BINGO-PB/rfstream`
*   **Repositório Anterior:** `barosil/Minihorn` (código antigo em transição/migração).
*   **Responsável Atual no Projeto:** Raphael Ramos (**Foco: Frontend e Integração do Sistema**).

---

## 2. Arquitetura do Sistema e Hardware

```
[ Antena MiniCorneta + RTL-SDR R820T ]
                   │
                   ▼ (USB nativo CU8 - 2.4 MS/s)
[ Appliance: Raspberry Pi 3B+ (uirapuru 192.168.10.2) ]
   └── rfstreamd (Daemon C puro, sem DSP, systemd service)
                   │
    ┌──────────────┴──────────────┐
    │ UDP 50000 (Data plane)      │ TCP 50001 (Control plane - JSON newline)
    │ Header RFST v1 (40B) + CU8  │ Comandos: start, stop, set(fc, fs, gain)
    ▼                             ▼
[ Workstation / Servidor de Aplicação ]
   └── rfstream (Python stack central)
         ├── RFClient (Máquina de estados: DISCONNECTED -> CONNECTED -> CONFIGURED -> STREAMING)
         ├── Spectrometer / IQIntegrator (FFT incremental + integração temporal)
         ├── GNURadioProcessor (Flow headless em Python 3.10 / PFB channelizer -> HDF5 com UTC)
         ├── Análise Científica (baseline ARPLS/cold, bandpass response, remove_peaks RFI, HISpectrum)
         └── Camada de Apresentação / Frontend (Panel + HoloViews + Bokeh)
```

### Contratos Principais
1.  **`StreamBlock`:** Amostras complexas `uint8` (CU8) em formato `(N, 2)` com índice temporal estrito e métrica de pacotes perdidos.
2.  **`RFClient`:** API idêntica para `RFClient("host")` e simulação sem hardware `RFClient.fake()`.
3.  **A Regra Fundamental das Camadas:**\
    > *HoloViews não conhece RFStream; RFStream não conhece HoloViews. Ambos se encontram exclusivamente através de `xarray`.*

---

## 3. Diretrizes e Exigências do Professor (Histórico das Issues)

Todas as implementações devem respeitar rigorosamente as exigências registradas pelo professor nas issues do repositório:

### 📌 Issue #19: Requisitos do Frontend (Dashboard Web)
*   **Formulário de Controle:** Ajuste de frequência central, ganho, tamanho de FFT e integração antes de iniciar, gravando/lendo de um arquivo central (`settings.toml`).
*   **Waterfall e Espectro ao Vivo:** Sinal de espectro dinâmico e gráfico de cascata (*Waterfall*) atualizando em tempo real.\
    *Especificação exata do professor:* *"Um waterfall tempo + frequências + intensidade fluindo com painéis laterais, mostrando a média/mediana móvel no tempo e na frequência, permitindo selecionar o intervalo em que as médias temporais são calculadas."*
*   **Streaming sem gargalo:** Não transmitir IQ cru por WebSockets. O frontend deve receber apenas os espectros integrados já disciplinados em taxas razoáveis (1 a 10 Hz).
*   **Mapa Celeste / Coordenadas Galácticas:** Mapa interativo mostrando para onde a antena aponta e a projeção do plano da Via Láctea (`Skyfield` / `Astropy`).
*   **Aba de Histórico:** Consulta ao catálogo de observações e inspeção de arquivos HDF5 gravados usando `xarray` e `holoviews`.

### 📌 Issue #25: Fim do "Controlador Deus" (Desacoplamento Estrito)
*   **Regra de Ouro:** A interface visual **NÃO PODE** acoplar domínio, infraestrutura e controle de hardware diretamente nos botões da UI.
*   O controle de observação e streaming deve ser delegado a um serviço/worker desacoplado em background. O frontend apenas emite comandos e escuta eventos/fluxos de dados (`Pipe` / `Queue`).

### 📌 Issue #24: Higiene do Repositório
*   Raiz limpa, sem arquivos temporários, duplicatas ou arquivos mortos (`_archive`).
*   Configuração padrão: `.gitignore`, `pyproject.toml`, `LICENSE`, `README.md`, `CONTRIBUTING.md`.
*   **Atenção Máxima:** Proibido commitar notebooks Jupyter com saídas binárias pesadas (`nbstripout` obrigatório; não subir arquivos de 70 MB).

---

## 4. Decisões de Implementação para o Frontend

1.  **Framework de UI:** **Panel + HoloViews + Bokeh** (Python-native científico).
    *   *Motivo:* Integração nativa com `xarray` e reaproveitamento direto das funções de visualização prontas em `rfstream.visualization.holoviews` (`hv_waterfall`, `hv_spectrum`, `hv_baseline`).
2.  **Design System:** Tema escuro (*Dark Mode* / estilo sala de controle astronômica), aproveitando a identidade visual desenvolvida anteriormente em `src/radioastro/interfaces/viewer/` (`template.html`, `design_system.py`).
3.  **Estrutura de Abas da Aplicação:**
    *   **Tab 1: Controle & Status:** Conexão com appliance/daemon, configuração de sintonia/ganho, monitor de perda de pacotes e botões Iniciar/Parar.
    *   **Tab 2: Live Monitor:** Waterfall ao vivo com espectro médio instantâneo e projeção lateral.
    *   **Tab 3: Calibração Assistida (Wizard):** Assistente passo a passo para a `CalibrationCampaign` (Warm-up -> Hot Load -> Cold Load -> Sky).
    *   **Tab 4: Catálogo & Histórico:** Inspeção dos produtos HDF5 gerados via `ObservationCatalog`.
    *   **Tab 5: Apontamento & Céu:** Projeção da Via Láctea e coordenadas de azimute/elevação da corneta.

---

## 5. Tarefas Atuais e Próximos Passos (Roadmap de Execução)

- [ ] **Fase 1: Faxina e Padronização do Repo**
  - Limpar outputs dos notebooks pesados em `rfstream/notebooks/` (`nbstripout`).
  - Remover rascunhos duplicados (`Untitled-*.ipynb`, `copy.ipynb`).
  - Mover arquivos descritivos gerais (`01..06_*.md`) para o repositório correto (`BINGO-PB/Projetos`).
  - Atualizar o `README.md` para refletir `rfstream v1.0.0` unificado.

- [ ] **Fase 2: Camada de Serviço para o Frontend (Backend Adapter)**
  - [x] Criar módulo gerenciador de observações assíncronas/threads (`ObservationService`) em cima do `RFClient`.
  - Conectar o pipeline de streaming ao vivo para alimentar a interface sem bloquear a thread principal.

- [ ] **Fase 3: Construção da Interface Panel Definitiva**
  - Portar e refatorar os componentes de `Minihorn/src/radioastro/interfaces/viewer/` para consumir a nova stack `rfstream`.
  - Integrar os plots de `holoviews.py` no Dashboard.

## 6. Estado da integração do serviço (20/10/2026)

* Branch de trabalho: `codex/frontend-integration`, **já mergeado** em `main` pelo
  PR #1 (23/10/2026). O código do serviço está na `main`; trabalho novo sai de
  `origin/main` (ver §7).
* `python/rfstream/service.py` exporta `ObservationService`, `ObservationSettings` e `ObservationEvent`.
* Um worker possui o `RFClient`; comandos entram por fila limitada e retornam `Future`. Eventos e snapshots `xarray` são consumidos pela UI em sua própria thread, sem espera bloqueante nos callbacks.
* Pipeline ao vivo: `read()` curto -> `cu8_to_complex` -> `IQIntegrator` -> `spectrogram_dataset`. Não usar `observe()` para o monitor contínuo: ele mantém o lock durante a observação inteira.
* Histórico limitado (300 linhas por padrão), dois snapshots em fila, publicação máxima configurável de 1–10 Hz e fake ritmado. Filas de exibição podem descartar atualizações antigas; não substituem gravação científica.
* Lacunas reiniciam a integração incompleta; blocos com perda interna são descartados. Falhas operacionais desconectam e exigem nova configuração. Clientes injetados precisam de leituras e operações de controle com tempo limitado.
* Validado com `RFClient.fake()` a 2,4 MS/s, FFT 4096 e linha sintética HI, além de TCP/UDP local simulado. Hardware e GNU Radio real ainda não validados nesta máquina.
* Interface Panel, `settings.toml`, gravação pelo serviço e integração do catálogo HDF5 continuam pendentes. O serviço não importa bibliotecas de UI. Contrato e exemplo em `docs/ARCHITECTURE.md`; testes em `tests/test_service.py`.

## 7. Fluxo de Git: o remoto é a base (23/10/2026)

A `main` do GitHub é a **única** base de trabalho. O repositório local nunca é
fonte de verdade por si só.

```bash
git fetch --prune                 # fetch.prune já está ligado no repo
git status -sb                    # tem de mostrar ## main...origin/main
git merge --ff-only origin/main   # pull.ff=only recusa merge silencioso
```

Regras:

* Antes de começar qualquer tarefa, alinhar com `origin/main`. Se houver commits
  locais e o remoto avançou, **rebase** sobre `origin/main`, nunca merge
  automático (por isso `pull.ff = only`).
* Trabalho novo sai de um branch a partir de `origin/main` e volta por PR; o
  merge é feito no GitHub.
* Force-push só em reescrita de histórico e **sempre** com bundle prévio:
  `git bundle create <arquivo> --all` (o `.git` encolher só depois de
  `git reflog expire --expire=now --all && git gc --prune=now`).
* `git fetch --all` de um branch antigo traz de volta blobs grandes que já
  tinham saído: conferir `git count-objects -vH` depois de qualquer fetch de
  branch alheio.
* Backup da história anterior à limpeza de 23/10/2026:
  `/share/lbarosi/backups/rfstream-pre-rewrite-20261023.bundle` (103 MB).
